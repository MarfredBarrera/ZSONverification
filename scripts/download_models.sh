#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

sam3_target=/data/checkpoints/sam3
docker compose run --rm dev sam3d-env core bash -c "
  set -euo pipefail
  test ! -e '$sam3_target' || { echo '$sam3_target already exists; refusing to overwrite it.' >&2; exit 1; }
  hf download --repo-type model --local-dir '$sam3_target' --max-workers 1 facebook/sam3
  test -f '$sam3_target/sam3.pt'
"
echo "SAM3 checkpoint available under $sam3_target"
echo "JEV-27B-VL: place the release in /data/models/JEV-27B-VL, then run: python -m perception.jev quantize /data/models/JEV-27B-VL /data/models/JEV-27B-VL-int8"
