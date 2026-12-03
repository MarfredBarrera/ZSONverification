"""SAM3 as CLOSER's shared candidate detector (their Grounded-SAM) on re-rendered episode frames.

  CUDA_VISIBLE_DEVICES=<gpu> sam3d-env core python -m nav.eval.closer_sam3 FRAMES_DIR OUT.jsonl [--min-score 0.5]

FRAMES_DIR holds epi<N>.npz from planners/VLFM/scripts/render_goal_frames.py (frames where a goal-category pixel is
visible: no other frame can hold a true candidate). Every SAM3 instance of the episode's target (score >= min_score) is
scored by CLOSER's semantic overlap p = |M ∩ G_c| / |M| (Eq. 6, G_c = pixels of every instance of the category).
One line per episode: {episode, n_frames, n_vis: frames with a goal pixel, true: [frames with a candidate of p >= 0.25 (eta+)], best: [max p per kept
frame]}. nav.eval.closer_attrib --rule closer reads it (--sam3).
"""
import argparse
import csv
import glob
import io
import json
import os

import numpy as np
from PIL import Image

TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "planners", "VLFM", "episodes_apexnav1000.tsv")
ETA_PLUS = 0.25
H, W = 480, 640


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--min-score", type=float, default=0.5, help="SAM3 instance score threshold (SAM3's default)")
    a = ap.parse_args()
    from perception.sam3 import SAM3Preprocessor
    sam = SAM3Preprocessor()
    target = {int(r["run_index"]): r["target"] for r in csv.DictReader(open(TSV), delimiter="\t")}
    done = {json.loads(l)["episode"] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, "a") as f:
        for path in sorted(glob.glob(os.path.join(a.frames, "epi*.npz"))):
            ep = int(os.path.basename(path)[3:-4])
            if ep in done:
                continue
            z = np.load(path, allow_pickle=True)
            true, best = [], []
            for i, jpg, packed in zip(z["idx"], z["jpg"], z["mask"]):
                g = np.unpackbits(packed)[:H * W].reshape(H, W).astype(bool)
                d = sam.detect(Image.open(io.BytesIO(jpg)).convert("RGB"), target[ep])
                p = [float((m & g).sum() / max(m.sum(), 1)) for m, s in zip(d["masks"], d["scores"]) if s >= a.min_score]
                best.append(round(max(p, default=0.0), 3))
                if best[-1] >= ETA_PLUS:
                    true.append(int(i))
            f.write(json.dumps(dict(episode=ep, n_frames=len(z["goal_px"]), n_vis=int((z["goal_px"] > 0).sum()), true=true,
                                    kept=z["idx"].tolist(), best=best)) + "\n")
            f.flush()
            print(ep, len(z["idx"]), len(true), flush=True)


if __name__ == "__main__":
    main()
