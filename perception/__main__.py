"""Verify one detection in one frame (run inside the container; check nvidia-smi first).

    sam3d-env core python -m perception --image frame.png --target chair --gpu 0
    sam3d-env core python -m perception --image frame.png --mask mask.png --target chair

Without ``--mask``, SAM3 segments the best ``--query`` (default: the target).
Writes input.png, mask.png and verdict.json to ``--out``.
"""
import argparse
import json
from pathlib import Path

from perception.client import HOUSEHOLD, Verifier


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--target", required=True, help="category the detector claimed")
    parser.add_argument("--mask", type=Path, help="object mask (nonzero = object)")
    parser.add_argument("--query", help="SAM3 prompt to find the object without --mask (default: target)")
    parser.add_argument("--vocabulary", nargs="+", default=list(HOUSEHOLD))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/perception"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with Verifier(vocabulary=args.vocabulary, gpu=args.gpu, log_dir=args.out / "logs") as verifier:
        mask = args.mask
        if mask is None:
            found = verifier.segment(args.image, args.query or args.target)
            if not found:
                raise SystemExit(f"SAM3 found no {args.query or args.target!r} in {args.image}")
            mask = found[0][0]
        verdict = verifier.verify(args.image, mask, args.target)
    from perception.images import to_pil
    to_pil(args.image).save(args.out / "input.png")
    to_pil(mask, "L").save(args.out / "mask.png")
    (args.out / "verdict.json").write_text(json.dumps({**verdict.summary(), "target": args.target}, indent=1) + "\n")
    print(f"{verdict.status} {args.target!r}: {verdict.source} top-1 {verdict.label!r} -> {args.out / 'verdict.json'}")


if __name__ == "__main__":
    main()
