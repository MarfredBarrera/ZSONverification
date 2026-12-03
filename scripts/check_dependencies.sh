#!/usr/bin/env bash
# Check the image, CUDA device, SAM3 (core env) and the FP-severity analysis env (sam3d env: SigLIP, cv2).
set -euo pipefail
cd "$(dirname "$0")/.."

docker compose config --quiet
docker compose run --rm dev sam3d-env core python -c '
import torch
assert torch.cuda.is_available(), "CUDA is unavailable"
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
print(f"SAM3 torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")
'
docker compose run --rm dev sam3d-env sam3d python -c '
import cv2, matplotlib, scipy, sklearn, transformers
print(f"analysis env: transformers={transformers.__version__}")
'
