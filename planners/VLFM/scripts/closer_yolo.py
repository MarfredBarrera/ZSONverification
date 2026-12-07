"""VLFM's own detector (YOLOv7 at coco_threshold 0.8, MobileSAM masks from the boxes, as BaseObjectNavPolicy) on the
re-rendered episode frames: the detector ablation of nav/eval/closer_sam3.py (same frames, same output format).

  python scripts/closer_yolo.py FRAMES_DIR OUT.jsonl      (vlfm container, /workspace/VLFM, frames from render_goal_frames
                                                           or ApexNav's replay_episode goal_frames)
"""
import csv
import glob
import io
import json
import os
import sys

import numpy as np
from PIL import Image

from vlfm.vlm.sam import MobileSAM
from vlfm.vlm.yolov7 import YOLOv7

COCO_THRESHOLD = 0.8  # BaseObjectNavPolicy coco_threshold
ETA_PLUS = 0.25
H, W = 480, 640


def main():
    frames, out = sys.argv[1], sys.argv[2]
    yolo, sam = YOLOv7("data/yolov7-e6e.pt"), MobileSAM("data/mobile_sam.pt")
    target = {int(r["run_index"]): r["target"] for r in csv.DictReader(open("episodes_apexnav1000.tsv"), delimiter="\t")}
    done = {json.loads(l)["episode"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for path in sorted(glob.glob(os.path.join(frames, "epi*.npz"))):
            ep = int(os.path.basename(path)[3:-4])
            if ep in done:
                continue
            z = np.load(path, allow_pickle=True)
            true, best = [], []
            for i, jpg, packed in zip(z["idx"], z["jpg"], z["mask"]):
                g = np.unpackbits(packed)[:H * W].reshape(H, W).astype(bool)
                rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
                d = yolo.predict(rgb)
                d.filter_by_class([target[ep]])
                d.filter_by_conf(COCO_THRESHOLD)
                p = []
                for box in d.boxes.cpu().numpy():
                    m = sam.segment_bbox(rgb, (box * np.array([W, H, W, H])).tolist()).astype(bool)
                    p.append(float((m & g).sum() / max(m.sum(), 1)))
                best.append(round(max(p, default=0.0), 3))
                if best[-1] >= ETA_PLUS:
                    true.append(int(i))
            f.write(json.dumps(dict(episode=ep, n_frames=len(z["goal_px"]), true=true, kept=z["idx"].tolist(), best=best)) + "\n")
            f.flush()
            print(ep, len(z["idx"]), len(true), flush=True)


if __name__ == "__main__":
    main()
