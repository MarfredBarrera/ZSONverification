"""Model worker for ``perception.Verifier``: one JSON request per stdin line, one JSON reply per stdout line."""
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

        self.model = SAM3Preprocessor()

    def classify(self, image, prompts, mask=None, iou=0.3):
        """{prompt: best SAM3 score}; with ``mask``, only detections overlapping it by ``iou`` count."""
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

    def candidates(self, image, prompts, words, min_score=0.3):
        """Instances of ``words`` scoring >= ``min_score``: [{word, score, box, mask, scores per prompt on that segment}]."""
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
                            break
                        b = other["boxes"][k]
                        if b[0] > box[2] or b[2] < box[0] or b[1] > box[3] or b[3] < box[1]:
                            continue
                        if _iou(other["masks"][k], mask) >= 0.5:
                            best = t
                            break
                    scores[prompt] = best
                out.append({"word": word, "score": float(s), "box": [float(v) for v in d["boxes"][n]],
                            "mask": encode(mask, "L"), "scores": scores})
        return out


class JevServer:
    def __init__(self, args):
        from perception.jev import JevJudge

        self.model = JevJudge()

    def name(self, image, mask, target, words="gate"):
        """JEV's raw naming distribution for the masked object (``words``: "gate" or "approach")."""
        from perception.images import outlined

        return self.model.choice(outlined(decode(image), decode(mask, "L")), target, words)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=("sam3", "jev"), required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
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
        except Exception as error:
            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        replies.write(json.dumps(reply) + "\n")
        if args.role == "sam3":
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
