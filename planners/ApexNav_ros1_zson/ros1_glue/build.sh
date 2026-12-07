#!/usr/bin/env bash
# Build the upstream catkin workspace (repo root = workspace) inside the ROS env.
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate apexnav_ros1
cd "$(dirname "$0")/.."
# libstdc++ header without the C++17 "comparison object must be invocable as const" static_assert (see cxx17.sh)
mkdir -p ros1_glue/shim/bits
python - "$CONDA_PREFIX" <<'PY'
import glob, re, sys
src = glob.glob(sys.argv[1] + "/x86_64-conda-linux-gnu/include/c++/*/bits/stl_tree.h")[0]
t = open(src).read()
t, n = re.subn(r"static_assert\(\s*is_invocable_v<const _Compare&, const _Key&, const _Key&>,\s*\"comparison object must be invocable as const\"\);", ";", t)
assert n == 1, n
open("ros1_glue/shim/bits/stl_tree.h", "w").write(t)
PY
export CXX="$PWD/ros1_glue/cxx17.sh"
ARGS="-j${JOBS:-8} -DPYTHON_EXECUTABLE=$CONDA_PREFIX/bin/python -DCMAKE_BUILD_TYPE=Release"
# upstream's plan_env/trajectory_manager do not depend on their own generated message headers: generate them first
catkin_make $ARGS --make-args plan_env_generate_messages_cpp trajectory_manager_generate_messages_cpp
catkin_make -j${JOBS:-8} -DPYTHON_EXECUTABLE=$CONDA_PREFIX/bin/python -DCMAKE_BUILD_TYPE=Release
