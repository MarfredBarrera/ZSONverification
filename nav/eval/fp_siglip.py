"""SigLIP relevancy of the object a planner stopped at: a crop of the decision frame around its mask/box (masks/index.tsv;
the nearest frame with a box, fp_masks.box_frame), padded by PAD of the box size on each side. Nothing is fitted to our runs.
Vocabulary = ScanNet200 without wall/floor/ceiling + goal synonyms (SYN); 5 prompt templates (T5), averaged.
  lerf        = 1 - LERF relevancy (Kerr et al. 2023): min over canonical phrases c of softmax(S * [cos(crop, goal), cos(crop, c)])[goal],
                best goal synonym, S = SigLIP logit scale (~112). 0 = clearly the goal ... 1 = not the goal.
  lerf_t10, lerf_t50 = the same with S = 10 (LERF's CLIP setting) and 50. Rank-identical to lerf (monotone in the same difference).
  rel_sem_sep = (best label logit - best goal-synonym logit) / (best - worst label logit). 0 = the goal is the top label ... 1 = the worst.
  above       = labels ranked above the goal on the crop.
  CUDA_VISIBLE_DEVICES=<idle gpu or empty for CPU> sam3d-env sam3d python -m nav.eval.fp_siglip   -> siglip/scores.tsv"""
import csv, os, re
import numpy as np
from nav.eval import fp_masks, fp_severity as fs

MODEL = "google/siglip-so400m-patch14-384"
OUT = fs.OUT + "siglip/"
PAD = 0.15
T5 = ["a photo of a {}.", "a photo of a {} in a room.", "an indoor photo with a {}.", "a {} in a house.", "a photo of the {}."]
SYN = {"couch": ["couch", "sofa"], "chair": ["chair", "office chair", "armchair", "sofa chair", "folded chair"], "bed": ["bed", "bunk bed"],
       "toilet": ["toilet"], "tv": ["tv", "television"], "potted plant": ["plant", "potted plant"]}
CAN = ["object", "things", "stuff", "texture"]   # LERF canonical phrases
COLS = ["kind", "planner", "arm", "run", "episode", "goal", "box_source", "frame_offset", "crop_xyxy", "box_frac", "lerf", "lerf_t10", "lerf_t50", "rel_sem_sep", "above"]


def vocabulary():
    """(labels, goal -> its synonyms in labels)."""
    s = open(OUT + "scannet200_constants.py").read()
    W = [x for x in eval("[" + re.search(r"CLASS_LABELS_200 = \((.*?)\)", s, re.S).group(1) + "]") if x not in ("wall", "floor", "ceiling")]
    syn = {g: [w for w in s if w in W] or [g] for g, s in SYN.items()}
    for g, s in syn.items():
        if g not in s: s.append(g)
    return W + [w for s in syn.values() for w in s if w not in W], syn


def text_emb(m, pr, words, templates):
    """Template-averaged, normalised text embeddings; per-(template, word) embeddings cached in OUT/text_cache.npz."""
    import torch
    f = OUT + "text_cache.npz"; C = dict(np.load(f)) if os.path.exists(f) else {}
    miss = [(t, w) for t in templates for w in words if f"{MODEL}|{t}|{w}" not in C]
    with torch.no_grad():
        for i in range(0, len(miss), 64):
            b = miss[i:i + 64]; x = pr(text=[t.format(w) for t, w in b], padding="max_length", return_tensors="pt").to(m.device)
            e = m.get_text_features(**x); e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
            C.update({f"{MODEL}|{t}|{w}": v for (t, w), v in zip(b, e)})
    if miss: np.savez(f, **C)
    e = np.mean([[C[f"{MODEL}|{t}|{w}"] for w in words] for t in templates], 0); return e / np.linalg.norm(e, axis=1, keepdims=True)


def crops():
    """[(index row, crop box, box fraction, crop image)] for every item with a box."""
    from PIL import Image
    out = []
    for m in fs.rows(fp_masks.OUT + "index.tsv"):
        if not m["box_xyxy"]: print("no box, not scored:", m["run"], m["episode"], m["kind"]); continue
        im = Image.open(fp_masks.box_frame(m)).convert("RGB").resize(Image.open(m["decision_frame"]).size)
        x0, y0, x1, y1 = map(int, m["box_xyxy"].split()); px, py = PAD * (x1 - x0), PAD * (y1 - y0)
        box = (max(0, round(x0 - px)), max(0, round(y0 - py)), min(im.width, round(x1 + px)), min(im.height, round(y1 + py)))
        out.append((m, box, (x1 - x0) * (y1 - y0) / (im.width * im.height), im.crop(box)))
    return out


def main():
    import torch
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(4)
    W, syn = vocabulary(); jobs = crops()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, pr = AutoModel.from_pretrained(MODEL).eval().to(dev), AutoProcessor.from_pretrained(MODEL)
    try:
        TX, TC = text_emb(m, pr, W, T5), text_emb(m, pr, CAN, T5); E = []
        with torch.no_grad():
            for i in range(0, len(jobs), 16):
                e = m.get_image_features(**pr(images=[j[3] for j in jobs[i:i + 16]], return_tensors="pt").to(dev)); E.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        S = float(m.logit_scale.exp())
    finally:
        del m; torch.cuda.empty_cache()
    with open(OUT + "scores.tsv", "w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(COLS)
        for (r, box, frac, _), e in zip(jobs, np.concatenate(E)):
            l = S * TX @ e; gi = [W.index(x) for x in syn[r["goal"]]]; g = max(gi, key=lambda q: l[q])
            lerf = lambda t: 1 - max(min(1 / (1 + np.exp(t * (TC @ e - TX[q] @ e)))) for q in gi)
            w.writerow([r["kind"], fs.RUNS[r["run"]][1], r["arm"], r["run"], r["episode"], r["goal"], r["source"], r["frame_offset"], " ".join(map(str, box)), frac,
                        lerf(S), lerf(10), lerf(50), (l.max() - l[g]) / (l.max() - l.min()), ", ".join(W[q] for q in np.argsort(-l) if l[q] > l[g])[:120]])
    print(len(jobs), "crops ->", OUT + "scores.tsv")


if __name__ == "__main__":
    main()
