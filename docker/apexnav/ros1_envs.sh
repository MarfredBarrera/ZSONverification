#!/usr/bin/env bash
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
APEX=$(cd "$H/../../planners/ApexNav_ros1_zson" && pwd)
for e in apexnav_ros1 apexnav_ros1_hab; do
  /opt/conda/bin/conda create -y -n "$e" --file "$H/envs/$e.conda.txt"
  "/opt/conda/envs/$e/bin/python" -m pip install --no-deps -r "$H/envs/$e.pip.txt"
done
LAB=$APEX/external/habitat-lab
[ -d "$LAB" ] || git clone https://github.com/facebookresearch/habitat-lab.git "$LAB"
git -C "$LAB" checkout 142616776544f918c19e7f0392b65cc8cc69fa13
/opt/conda/envs/apexnav_ros1_hab/bin/python -m pip install --no-deps -e "$LAB/habitat-lab" -e "$LAB/habitat-baselines" \
  -e "$APEX/habitat2ros"
