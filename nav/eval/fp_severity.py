"""False-stop severity: how obviously wrong is the object a planner stopped at? Baseline vs +verifier false stops (ledger FS-perc).

Pipeline (outputs in outputs/fp_severity/):
  items.tsv             frozen item set: decision frames of the eye-labelled false stops + real-goal stops (kind ref)
  boxes.tsv             frozen by-eye / YOLO boxes, used by fp_masks when no planner mask exists
  python -m nav.eval.fp_masks index        stopped-object mask/box per item -> masks/index.tsv
  python -m nav.eval.fp_siglip             SigLIP relevancy of the object crop -> siglip/scores.tsv
  python -m nav.eval.fp_llm_judge make     blind images for the LLM judges (rubric nav/eval/fp_llm_rubric.md) -> llm_judge/
  python -m nav.eval.fp_llm_judge analyze  judge agreement + tests -> llm_judge/scores.tsv
  python -m nav.eval.fp_plot [lerf|lerf_t10|lerf_t50|rel_sem_sep] pooled figures -> figures/
  python -m nav.eval.fp_brier              Brier of the stop decision from the system's own confidence -> brier/
Automatic labels (no eye ledger): `python -m nav.eval.fp_severity auto APEX.tsv VLFM.tsv` (closer_attrib --per-episode of
both planners' raw=<baseline run> gate=<verifier run>) writes auto/items.tsv: every FS episode, plus the reference stops
that closer_attrib counts S; then run the pipeline with FP_OUT=outputs/fp_severity/auto/.
(sam3d env in the dev container.) This module locates episode records and the decision frame."""
import csv, glob, json, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
LEDGER = ROOT + "/outputs/apexnav_online/labels/ledger.tsv"
OUT = os.environ.get("FP_OUT", ROOT + "/outputs/fp_severity/")
A, V = ROOT + "/planners/ApexNav/videos/", ROOT + "/planners/VLFM/outputs/"
# run -> (episode root, planner, dataset, arm)
RUNS = {"hm3d_raw1000": (A + "hm3d_raw1000/baseline", "apexnav", "hm3d", "raw"),
        "hm3d_split1000": (A + "hm3d_split1000/gate", "apexnav", "hm3d", "gate"),
        "ovon_raw200": (A + "ovon_raw200/baseline", "apexnav", "ovon", "raw"),
        "ovon_split200": (A + "ovon_split200/gate", "apexnav", "ovon", "gate"),
        "hm3d_rec_raw1000": (V + "hm3d_rec_raw1000/baseline", "vlfm", "hm3d", "raw"),
        "hm3d_rec_zson1000": (V + "hm3d_rec_zson1000/gate", "vlfm", "hm3d", "gate")}
# planner -> (baseline run, verifier run) on the same 1000 HM3D episodes
PL = {"apexnav": ("hm3d_raw1000", "hm3d_split1000"), "vlfm": ("hm3d_rec_raw1000", "hm3d_rec_zson1000")}


def rows(path):
    return list(csv.DictReader(open(path), delimiter="\t"))


def record(run, ep):
    """(record dir, episode dir) of one episode; the record dir holds rgb/, meta.json."""
    d = f"{RUNS[run][0]}/epi{ep}"
    rec = sorted(glob.glob(d + "/records/*/*/rgb"))
    if not rec: raise FileNotFoundError(f"no frames: {run} ep{ep}")
    return os.path.dirname(rec[-1]) + "/", d


def accepted(d):
    """Last gate-accepted view (input.jpg, mask.png) of an episode, as in make_evidence.py mont."""
    acc = []
    for r in map(json.loads, open(d + "/verification/decisions.jsonl")):
        if r.get("state") != 1 or r.get("policy") == "same_as_accepted": continue
        fs = [(int(p.rsplit("_s", 1)[1]), p) for p in glob.glob(f"{d}/verification/epi*_*/c{r['cluster']['id']}_s*")]
        fs = [x for x in fs if x[0] <= r["step"]]
        if fs: acc.append((r["step"], max(fs)[1]))
    if not acc: raise FileNotFoundError(f"gate accepted nothing: {d}")
    return max(acc)[1]


def decision_frame(run, ep):
    """(image path, rgb step) of the frame the stop decision was made on. Frame index of steps.jsonl step S (verified by mask overlay):
    ApexNav rgb/NNNNNN.jpg = step N (detection masks/N_k.png are on rgb N); VLFM rgb/NNNNNN.jpg = step N+1 (frame i = step i+1's observation).
    raw: first step of the last stretch with final_state != EXPLORE (the planner's commit to the object it stopped at).
    gate: the last accept: its server evidence frame, or for an approach accept its last counted view (< 0 = a bank view)."""
    rec, d = record(run, ep)
    if RUNS[run][3] == "raw":
        fs = [json.loads(l)["final_state"] for l in open(rec + "steps.jsonl")]
        t = len(fs)
        while t > 0 and fs[t - 1] != 0: t -= 1
        n = t + (RUNS[run][1] == "apexnav")   # list index t = steps.jsonl step t + 1; ApexNav rgb = step, VLFM rgb = step - 1
    else:
        # a same_as_accepted accept reuses an earlier accept of the object: the frame is that accept's
        a = [r for r in map(json.loads, open(d + "/verification/decisions.jsonl")) if r.get("state") == 1 and r.get("policy") != "same_as_accepted"][-1]
        if a.get("approach") is None:
            n = a["evidence"]["step"]
        else:
            v = a["approach"]["views"][-1]
            ap = max(glob.glob(f"{d}/verification/approach/epi*_c{a['cluster']['id']}_s*"), key=lambda p: int(p.rsplit("_s", 1)[1]))
            if v >= 0:
                return glob.glob(f"{ap}/frames/f{v:03d}_a*.jpg")[0], None
            n = [e for e in map(json.loads, open(ap + "/approach.jsonl")) if e.get("event") == "seed" and e["step"] == v][-1]["bank_step"]
    f = f"{rec}rgb/{n:06d}.jpg"
    if not os.path.exists(f): raise FileNotFoundError(f"decision frame not stored: {f}")
    return f, n


def auto_items(apex, vlfm):
    """auto/items.tsv from closer_attrib per-episode TSVs: FS episodes whose decision frame is stored are items, eye items keep their id and frame."""
    import random
    base = ROOT + "/outputs/fp_severity/"
    eye = rows(base + "items.tsv")
    cause = {(PL[pl][r["arm"] == "gate"], r["episode"]): r["cause"] for pl, f in (("apexnav", apex), ("vlfm", vlfm)) for r in rows(f)}
    old = {(r["run"], r["episode"], r["kind"]): r for r in eye}
    out = [r for r in eye if r["kind"] == "ref" and cause[(r["run"], r["episode"])] == "S"]
    rng = random.Random(20261129); used = {int(r["id"]) for r in eye}
    for (run, ep), c in sorted(cause.items()):
        if c != "FS": continue
        r = old.get((run, ep, "item"))
        if r is None:
            try: src = decision_frame(run, int(ep))[0]
            except FileNotFoundError as e: print("left out:", run, ep, e); continue
            i = rng.choice([i for i in range(1000, 10000) if i not in used]); used.add(i)
            r = {"id": i, "goal": json.loads(open(record(run, ep)[1] + "/episodes.jsonl").readline())["target_label"], "kind": "item",
                 "planner": RUNS[run][1], "arm": RUNS[run][3], "run": run, "episode": ep, "src": src}
        out.append(r)
    os.makedirs(base + "auto", exist_ok=True)
    with open(base + "auto/items.tsv", "w") as f:
        w = csv.DictWriter(f, list(eye[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(out)
    print(len(out), "rows ->", base + "auto/items.tsv")


if __name__ == "__main__":
    import sys
    {"auto": auto_items}[sys.argv[1]](*sys.argv[2:])
