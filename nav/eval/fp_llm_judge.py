"""Blind LLM judges of false-stop obviousness (1 = the goal is there ... 5 = obvious mistake; rubric nav/eval/fp_llm_rubric.md).

  python -m nav.eval.fp_llm_judge make      llm_judge/img/<id>.jpg (stopped object outlined in magenta, 640x480) + llm_judge/batch_<k>.tsv
                                            (id, goal); key with run/arm/kind in llm_judge_key.tsv, outside the raters' folder
  rate: one Claude Code subagent per rater model (opus, sonnet) reads the rubric and every batch's images, writes
        llm_judge/ratings_<rater>.tsv (the rubric's output columns). Haiku agreed poorly (kappa .47) and is not used.
  python -m nav.eval.fp_llm_judge analyze   agreement, baseline > verifier, false stops > real goals -> llm_judge/scores.tsv
Items: masks/index.tsv rows whose mask/box frame is stored and at most 3 steps from the decision frame (suspicious-object
search guesses dropped). Random ids and order (fixed seed); raters see only the image and the goal word."""
import collections, csv, itertools, os, random, re, sys
import numpy as np
from nav.eval import fp_masks, fp_severity as fs

OUT = fs.OUT + "llm_judge/"; KEY = fs.OUT + "llm_judge_key.tsv"
RATERS = ("opus", "sonnet")
GYM = (784, 788, 792, 793)   # VLFM verifier false stops in one gym scene (4 weight benches): counted once in a robustness test
OVERRIDE = {("hm3d_rec_raw1000", "341"): 2, ("hm3d_rec_zson1000", "341"): 2}   # dog bed for bed: our rating (borderline), not the rubric's human bed; applied after agreement


def erase_outline(img):
    """VLFM gate approach frames have the planner's green mask contour baked in: inpaint the green pixels (+ a 2 px halo)."""
    import cv2
    from PIL import Image
    a = np.asarray(img); g = (a[..., 1].astype(int) - np.maximum(a[..., 0], a[..., 2]) > 50).astype(np.uint8)
    return Image.fromarray(cv2.inpaint(a, cv2.dilate(g, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA))


def make():
    import cv2
    from PIL import Image
    keep, drop = [], []
    for r in fs.rows(fp_masks.OUT + "index.tsv"):
        o = r["frame_offset"]
        if r["source"] == "none" or o in ("", "?") or "suspicious" in r["note"] or abs(int(o)) > 3: drop.append(r); continue
        f = os.path.relpath(r["decision_frame"].replace("/workspace/", fs.ROOT + "/"), fs.ROOT)
        if int(o):
            m = re.match(r"(.*/rgb/)(\d+)\.jpg$", f); f = f"{m.group(1)}{int(m.group(2)) - int(o):06d}.jpg"   # the frame the mask belongs to
        if not os.path.exists(fs.ROOT + "/" + f): r["note"] = "mask frame not stored"; drop.append(r); continue
        keep.append((r, f))
    rng = random.Random(20261121); ids = rng.sample(range(10000, 100000), len(keep)); rng.shuffle(keep)
    os.makedirs(OUT + "img", exist_ok=True); key = []
    for (r, f), i in zip(keep, ids):
        src = Image.open(fs.ROOT + "/" + f).convert("RGB")
        img = np.array((erase_outline(src) if "/approach/" in f else src).resize((640, 480), Image.BICUBIC))
        if r["mask_path"]:
            mk = np.array(Image.open(r["mask_path"].replace("/workspace/nav/eval/../../", fs.ROOT + "/")).convert("L").resize((640, 480), Image.NEAREST)) > 127
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, (255, 0, 255), 3)
        else:
            sx, sy = 640 / src.size[0], 480 / src.size[1]; x0, y0, x1, y1 = [float(v) for v in r["box_xyxy"].split()]
            cv2.rectangle(img, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (255, 0, 255), 3)
        Image.fromarray(img).save(OUT + f"img/{i}.jpg", quality=92)
        key.append(dict(id=i, item_id=r["id"], run=r["run"], episode=r["episode"], kind=r["kind"], arm=r["arm"], goal=r["goal"], frame=f, offset=r["frame_offset"], source=r["source"]))
    with open(KEY, "w") as fh:
        w = csv.DictWriter(fh, list(key[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(key)
    for b in range(0, len(key), 30):
        with open(OUT + f"batch_{b // 30}.tsv", "w") as fh: fh.write("id\tgoal\n" + "".join(f"{k['id']}\t{k['goal']}\n" for k in key[b:b + 30]))
    print(len(key), "kept,", len(drop), "dropped:", collections.Counter((d["run"], d["kind"]) for d in drop))


def mw(x, y):
    import scipy.stats as st
    u = st.mannwhitneyu(x, y, alternative="greater"); return f"AUC {u.statistic / len(x) / len(y):.2f} p {u.pvalue:.4f}"


def analyze():
    import scipy.stats as st
    from sklearn.metrics import cohen_kappa_score
    K = {r["id"]: r for r in fs.rows(KEY)}
    R = {n: {r["id"]: int(r["rating"]) for r in fs.rows(OUT + f"ratings_{n}.tsv")} for n in RATERS}
    for n in RATERS: assert set(R[n]) == set(K), n
    for a, b in itertools.combinations(RATERS, 2):
        x, y = [R[a][i] for i in K], [R[b][i] for i in K]
        print(f"agree {a}-{b}: spearman {st.spearmanr(x, y)[0]:.2f}  quadratic kappa {cohen_kappa_score(x, y, weights='quadratic'):.2f}")
    for i, k in K.items():
        if (k["run"], k["episode"]) in OVERRIDE:
            for n in RATERS: R[n][i] = OVERRIDE[(k["run"], k["episode"])]
    out = [dict(k, **{n: R[n][i] for n in RATERS}, mean=np.mean([R[n][i] for n in RATERS])) for i, k in K.items()]
    with open(OUT + "scores.tsv", "w") as f:
        w = csv.DictWriter(f, list(out[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(out)
    v = lambda c, f: [float(o[c]) for o in out if f(o)]
    for c in RATERS + ("mean",):
        for pl, (raw, gate) in fs.PL.items():
            x, y = v(c, lambda o: o["run"] == raw and o["kind"] == "item"), v(c, lambda o: o["run"] == gate)
            rf = v(c, lambda o: o["run"] == raw and o["kind"] == "ref")
            print(f"{c:6s} {pl:7s} base {np.mean(x):.2f} (n{len(x)}) > ver {np.mean(y):.2f} (n{len(y)}): {mw(x, y)} | FS {np.mean(x + y):.2f} > real goal {np.mean(rf):.2f} (n{len(rf)}): {mw(x + y, rf)}")
    it = [o for o in out if o["kind"] == "item"]
    gym = [o for o in it if o["run"] == fs.PL["vlfm"][1] and int(o["episode"]) in GYM]
    for tag, drop in (("pooled", []), ("pooled, gym once", gym[1:]), ("pooled, gym dropped", gym)):
        d = [o for o in it if o not in drop]
        print(f"{tag:20s} base > ver: {mw([o['mean'] for o in d if o['arm'] == 'raw'], [o['mean'] for o in d if o['arm'] != 'raw'])}")


if __name__ == "__main__":
    {"make": make, "analyze": analyze}[sys.argv[1]]()
