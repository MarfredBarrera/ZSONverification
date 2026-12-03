"""Persistent model server for ``perception.Verifier``: one JSON request per stdin line.

SAM3 (role ``sam3``, ``core`` env) and JEV-27B-VL (role ``jev``, the qwen venv ``client.QWEN_ENV``) need
different PyTorch builds, so the client runs one server per role and keeps the models loaded between calls. Replies go to the
original stdout as one JSON line each; everything else the models print is redirected to stderr.

    request: {"op": "<method>", "args": {...}}
    reply:   {"ok": true, "result": ...} | {"ok": false, "error": "..."}
"""
import argparse
import json
import os
import sys
import traceback

from perception.images import decode, encode


def _iou(a, b):
    import numpy as np

    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


class SAM3Server:
    def __init__(self, args):
        from perception.sam3 import SAM3Preprocessor

        self.model = SAM3Preprocessor(checkpoint=args.sam3, threshold=0.0)

    def classify(self, image, prompts, mask=None, iou=0.3):
        """{prompt: best SAM3 score}. With ``mask`` (the object in a full frame), only
        detections overlapping it by ``iou`` count; 0 when none do."""
        import numpy as np

        frame = decode(image)
        found = self.model.detect_many(frame, prompts, spatial_queries=None if mask else set())
        if mask is not None:
            mask = np.asarray(decode(mask, "L")) > 127
        scores = {}
        for prompt, detection in found.items():
            s = detection["scores"]
            valid = np.isfinite(s) & (True if mask is None else detection["masks"].iou(mask) >= iou)
            scores[prompt] = float(s[valid].max()) if valid.any() else 0.0
        return scores

    def candidates(self, image, prompts, words, min_score=0.3, same=0.5):
        """SAM3 as the approach detector: every instance of one of ``words`` (the target and its look-alikes)
        scoring >= ``min_score`` in the full frame, each with its mask, box and the SAM3 score of every prompt on
        that same segment (the best instance of the prompt overlapping it by mask IoU >= ``same``):
        [{word, score, box, mask, scores}]. The caller decides which candidate is the approached object."""
        import numpy as np

        found = self.model.detect_many(decode(image), prompts)
        out = []
        for word in words:
            d = found.get(word)
            if d is None:
                continue
            for n, s in enumerate(d["scores"]):
                if not np.isfinite(s) or s < min_score:
                    continue
                mask, box = d["masks"][n], d["boxes"][n]
                scores = {}
                for prompt, other in found.items():
                    best = 0.0
                    for k in np.argsort(-np.nan_to_num(other["scores"], nan=-1.0)):
                        t = float(other["scores"][k])
                        if not np.isfinite(t) or t <= best:
                            break   # best first: nothing after this can raise the score
                        b = other["boxes"][k]
                        if b[0] > box[2] or b[2] < box[0] or b[1] > box[3] or b[3] < box[1]:
                            continue   # boxes do not touch: not the same segment
                        if _iou(other["masks"][k], mask) >= same:
                            best = t
                            break
                    scores[prompt] = best
                out.append({"word": word, "score": float(s), "box": [float(v) for v in d["boxes"][n]],
                            "mask": encode(mask, "L"), "scores": scores})
        return out

    def segment(self, image, query, threshold=0.0, max_masks=1):
        """Up to ``max_masks`` SAM3 instances of ``query``, best first: [{mask, score, box}]."""
        frame = decode(image)
        found = self.model.detect(frame, query)
        keep = self.model.highest_confidence_indices(found["scores"], len(found["masks"]),
                                                     threshold, max_masks)
        return [{"mask": encode(found["masks"][i], "L"), "score": float(found["scores"][i]),
                 "box": [float(v) for v in found["boxes"][i]]} for i in keep]


class JevServer:
    def __init__(self, args):
        from perception.jev import JEV_DIR, JevJudge

        self.model = JevJudge(args.jev or JEV_DIR)

    def name(self, image, mask, target, words="gate"):
        """JEV's raw naming distribution for the masked object (outlined in red):
        ``perception.jev.JevJudge.choice`` (``words``: "gate" or "approach")."""
        from perception.images import outlined

        return self.model.choice(outlined(decode(image), decode(mask, "L")), target, words)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=("sam3", "jev"), required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--sam3", default="/data/checkpoints/sam3/sam3.pt")
    parser.add_argument("--jev", default=None, help="jev role: model folder (default perception.jev.JEV_DIR)")
    args = parser.parse_args()
    # jev: JevJudge._slim frees ~4.7 GiB inside loading-time segments; sam3: batched passes fragment ~0.8 GiB,
    # enough to OOM when the GPU also holds the planner's models and sims. Let the allocator return/reuse it.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)   # before torch is imported
    replies = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    server = {"sam3": SAM3Server, "jev": JevServer}[args.role](args)
    replies.write(json.dumps({"ok": True, "result": "ready"}) + "\n")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            reply = {"ok": True, "result": getattr(server, request["op"])(**request.get("args", {}))}
        except Exception as error:  # Reported to the client; the server keeps running.
            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        replies.write(json.dumps(reply) + "\n")
        if args.role == "sam3":   # hand the batched pass's cached blocks back: the GPU is shared with the planner's models
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
