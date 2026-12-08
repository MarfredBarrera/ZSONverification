#!/usr/bin/env bash
set -e
cd /workspace/VLFM
ln -sfn /opt/yolov7 yolov7
ln -sfn /opt/GroundingDINO GroundingDINO
exec ./scripts/launch_vlm_servers.sh
