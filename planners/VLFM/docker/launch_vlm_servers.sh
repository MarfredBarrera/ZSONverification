#!/usr/bin/env bash
# Run inside the vlfm container (ports and data paths come from the compose environment):
#   docker exec vlfm docker/launch_vlm_servers.sh   ->  tmux session vlm_servers_*, 4 servers on the container's GPU
#   docker exec vlfm tmux kill-server               ->  stop them (frees the GPU)
# yolov7 and GroundingDINO are source checkouts that vlfm.vlm expects under the working directory.
set -e
cd /workspace/VLFM
ln -sfn /opt/yolov7 yolov7
ln -sfn /opt/GroundingDINO GroundingDINO
exec ./scripts/launch_vlm_servers.sh
