#!/usr/bin/env bash
# habitat-sim 0.3.1 only exists for python 3.9 while RoboStack noetic is python >= 3.11, so habitat_evaluation.py
# (conda env apexnav_ros1_hab, py3.9) cannot import ROS from the ROS env. The ROS python-side packages it needs
# are pure python, so link them from the ROS env into ros1_glue/pyros (put on PYTHONPATH by run_ros1.sh).
# Compiled parts are replaced: tf -> only tf.transformations (numpy); cv_bridge -> real core.py plus a small
# stand-in for the boost lookup getCvType (encoding string -> OpenCV type).
set -e
R=/opt/conda/envs/apexnav_ros1
S=$R/lib/python3.12/site-packages
H="$(cd "$(dirname "$0")/.." && pwd)"
D=$H/ros1_glue/pyros
rm -rf "$D"; mkdir -p "$D/tf" "$D/cv_bridge/boost"
for p in rospy roscpp rosgraph roslib catkin catkin_pkg genpy genmsg std_msgs sensor_msgs geometry_msgs nav_msgs rosgraph_msgs actionlib_msgs std_srvs; do
  ln -s "$S/$p" "$D/$p"
done
for p in "$H"/devel/lib/python3*/site-packages/*; do ln -s "$p" "$D/$(basename "$p")"; done   # plan_env, trajectory_manager, lkh_mtsp_solver msgs
touch "$D/tf/__init__.py"; ln -s "$S/tf/transformations.py" "$D/tf/transformations.py"
ln -s "$S/cv_bridge/__init__.py" "$D/cv_bridge/__init__.py"; ln -s "$S/cv_bridge/core.py" "$D/cv_bridge/core.py"
touch "$D/cv_bridge/boost/__init__.py"
cat > "$D/cv_bridge/boost/cv_bridge_boost.py" <<'PY'
import re
import cv2

_NAMED = {"rgb8": "8UC3", "bgr8": "8UC3", "rgba8": "8UC4", "bgra8": "8UC4", "mono8": "8UC1", "mono16": "16UC1"}


def getCvType(encoding):
    t = _NAMED.get(encoding, encoding)
    m = re.fullmatch(r"(8U|8S|16U|16S|32S|32F|64F)C(\d)", t)
    if not m:
        raise RuntimeError("Unsupported encoding: " + encoding)
    return getattr(cv2, f"CV_{m.group(1)}C{m.group(2)}")
PY
