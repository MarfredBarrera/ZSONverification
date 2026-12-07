#!/usr/bin/env bash
# Original ROS1 ApexNav on HM3D-v2 val, headless, W parallel workers, one set of 4 VLM servers.
# Run inside the `apexnav` container (cwd anywhere):
#   docker exec apexnav bash /workspace/ZSONverification/planners/ApexNav_ros1/run_ros1.sh GPU EPISODE_FILE W OUT_DIR
# EPISODE_FILE: one `test_epi_num` per line (same numbering as the ROS2 port's epi<N>); OUT_DIR is created.
# Per episode (fresh each time): its own roscore on port MASTER_BASE+worker, a planner launch
# (ros1_glue/exploration_worker.launch) and `python habitat_evaluation.py --dataset hm3dv2 test_epi_num=N need_video=false`;
# stdout -> OUT_DIR/epi<N>.log. Episodes whose log already has a "Result:" line are skipped (resume).
# `touch OUT_DIR/ABORT` stops after the running episodes. Everything started here is killed on exit.
# Afterwards: results.tsv via parse_ros1.py. Env: EP_TIMEOUT (s, default 1800), MASTER_BASE (default 11511),
# ENV_HAB (habitat env, e.g. a habitat-sim version swap), SHARED_VLM=1 (use the VLM servers another run already serves).
# ZSON gate (this branch): VLM_PORT_BASE (default 12181; dino, blip2, sam, yolov7 = base .. base+3, so a run can have
# its own servers next to another), MASTER_BASE for the ROS masters, and
#   GATE=1                 the perception gate (otherwise exactly upstream's behaviour)
#   VERIFIER_URL           the Verifier (python -m perception.server --selector jev_sam3); default
#                          http://zsonverification-dev-1:${VERIFIER_PORT:-8772}
#   GATE_STEP=lockstep|async  how the gate's phases are stepped (habitat_evaluation.py; default lockstep)
#   NAV_SPLIT=true|false   the split last-mile navigator (default true with the gate: the hm3d_split1000 config)
# Records (episodes.jsonl, records/, verification/) go to OUT_DIR/<gate|base>/epi<N>.
set -u
GPU=${1:?GPU index}; EPS=${2:?episode file}; W=${3:?workers}; OUT=${4:?output dir}
H=$(cd "$(dirname "$0")" && pwd)
ENV_ROS=/opt/conda/envs/apexnav_ros1; ENV_HAB=${ENV_HAB:-/opt/conda/envs/apexnav_ros1_hab}; ENV_VLM=/opt/conda/envs/apexnav_vlm
EP_TIMEOUT=${EP_TIMEOUT:-1800}; MASTER_BASE=${MASTER_BASE:-11511}
VLM_PORT_BASE=${VLM_PORT_BASE:-12181}; VLM_PORTS="$VLM_PORT_BASE $((VLM_PORT_BASE+1)) $((VLM_PORT_BASE+2)) $((VLM_PORT_BASE+3))"
GATE=${GATE:-0}; GATE_STEP=${GATE_STEP:-lockstep}; NAV_SPLIT=${NAV_SPLIT:-true}
ZSON=$(cd "$H/../.." && pwd)   # ZSONverification (nav/, perception/)
case "$GATE_STEP" in lockstep|async) ;; *) echo "GATE_STEP must be lockstep or async" >&2; exit 2 ;; esac
if [ "$GATE" = 1 ]; then
  ARM=gate; export VERIFIER_URL=${VERIFIER_URL:-http://zsonverification-dev-1:${VERIFIER_PORT:-8772}}
  # the hm3d_split1000 configuration (ApexNav scripts/run_worker.sh)
  EVAL_ARGS="verification.enabled=true verification.approach=true verification.on_error=reject +verification.multiview=true +verification.multiview_grid=false +verification.multiview_sam3=never +verification.multiview_min_views=1 +verification.approach_planner=mppi_v15 verification.on_no_evidence=defer"
  LAUNCH_ARGS="verification_gate:=true verification_approach:=true gate_lockstep:=$([ "$GATE_STEP" = lockstep ] && echo true || echo false)"
else
  ARM=base; NAV_SPLIT=false; EVAL_ARGS=""; LAUNCH_ARGS=""
fi
mkdir -p "$OUT/.pg" && OUT=$(cd "$OUT" && pwd); EPS=$(readlink -f "$EPS")
cd "$H"
unset ROS_DOMAIN_ID ROS_DISTRO AMENT_PREFIX_PATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export VLM_PORT_BASE NAV_SPLIT GATE_STEP

# Code snapshot: the episodes import nav/ (and perception.jev / perception.select) from $OUT/code, so edits made while
# the run goes on do not leak into its later episodes (as ApexNav scripts/run_gate_e2e.sh)
CODE=$OUT/code
CODE_PATH=; [ "$GATE" = 1 ] && CODE_PATH=$CODE:
if [ "$GATE" = 1 ] && [ ! -d "$CODE" ]; then
  mkdir -p "$CODE/perception" && (cd "$ZSON" && cp --parents $(find nav -name '*.py' ! -name 'test_*') "$CODE/") \
    && cp "$ZSON"/perception/{__init__,jev,select}.py "$CODE/perception/"
fi

port_up() { (exec 3<>/dev/tcp/127.0.0.1/$1) 2>/dev/null; }
reg() { touch "$OUT/.pg/$1"; }                   # process group leader (started with setsid)
stop_pg() {                                      # INT, wait, KILL a group registered with reg
  local p=$1 i
  [ -e "$OUT/.pg/$p" ] || return 0
  kill -INT -- "-$p" 2>/dev/null
  for i in $(seq 20); do kill -0 -- "-$p" 2>/dev/null || break; sleep 0.5; done
  kill -KILL -- "-$p" 2>/dev/null; rm -f "$OUT/.pg/$p"
}
cleanup() {
  trap '' EXIT INT TERM
  jobs -p | xargs -r kill 2>/dev/null           # workers
  sleep 1
  for f in "$OUT"/.pg/*; do [ -e "$f" ] && stop_pg "$(basename "$f")"; done
  echo "$(date +%T) cleaned up"
}
trap cleanup EXIT; trap 'exit 143' INT TERM

# -- VLM servers (upstream hardcodes ports 12181-12184: VLM_PORT_BASE) --------------------------------------------------------
if [ "${SHARED_VLM:-0}" = 1 ]; then
  for p in $VLM_PORTS; do port_up $p || { echo "SHARED_VLM: port $p not served" >&2; exit 1; }; done
else
for p in $VLM_PORTS; do port_up $p && { echo "port $p busy" >&2; exit 1; }; done
vlm() {  # module port
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$H setsid "$ENV_VLM/bin/python" -m "$1" --port "$2" > "$OUT/vlm_$2.log" 2>&1 < /dev/null &
  reg $!
}
vlm vlm.detector.grounding_dino $VLM_PORT_BASE; vlm vlm.itm.blip2itm $((VLM_PORT_BASE+1)); vlm vlm.segmentor.sam $((VLM_PORT_BASE+2)); vlm vlm.detector.yolov7 $((VLM_PORT_BASE+3))
echo "$(date +%T) waiting for VLM servers on GPU $GPU"
for t in $(seq 300); do
  up=0; for p in $VLM_PORTS; do port_up $p && up=$((up+1)); done
  [ $up = 4 ] && break
  for pg in "$OUT"/.pg/*; do kill -0 "$(basename "$pg")" 2>/dev/null || { echo "a VLM server died, see $OUT/vlm_*.log" >&2; exit 1; }; done
  sleep 2
done
[ "${up:-0}" = 4 ] || { echo "VLM servers not up after 10 min" >&2; exit 1; }
fi

# -- workers ------------------------------------------------------------------------------------------------------
rosenv() {  # run a command in the ROS env (noetic, master of this worker); callers background the subshell themselves
  set +u; source /opt/conda/etc/profile.d/conda.sh; conda activate apexnav_ros1; source "$H/devel/setup.bash"
  export ROS_MASTER_URI=http://127.0.0.1:$MPORT ROS_IP=127.0.0.1 ROS_HOME=$OUT/ros_home_w$WORKER PYTHONPATH=$H/ros1_glue:$PYTHONPATH
  exec "$@"
}
ros() { ( rosenv "$@" ); }
ros_bg() {  # command ... -> setsid'd group leader, registered in PG
  ( rosenv setsid "$@" ) > "$LOGF" 2>&1 < /dev/null &
  PG=$!; reg $PG
}
next_episode() { flock "$OUT/queue.lock" bash -c 'head -n 1 "$1"; sed -i 1d "$1"' _ "$OUT/queue"; }
run_episode() {  # N
  local N=$1 log=$OUT/epi$1.log pr pl ph t0=$SECONDS rc
  grep -q '^Result: ' "$log" 2>/dev/null && { echo "w$WORKER epi$N done already"; return 0; }
  port_up $MPORT && { echo "w$WORKER: master port $MPORT busy" >&2; return 1; }
  mkdir -p "$OUT/tsp_w$WORKER" "$OUT/ros_home_w$WORKER"
  LOGF=$OUT/roscore_w$WORKER.log ros_bg roscore -p $MPORT; pr=$PG
  for t in $(seq 60); do port_up $MPORT && break; sleep 0.5; done
  LOGF=$OUT/planner_w$WORKER.log ros_bg roslaunch "$H/ros1_glue/exploration_worker.launch" tsp_dir:="$OUT/tsp_w$WORKER" $LAUNCH_ARGS; pl=$PG
  for t in $(seq 60); do ros rosnode list 2>/dev/null | grep -q tsp_solver && break; sleep 1; done
  sleep 3
  echo "$(date +%T) w$WORKER epi$N start"
  ROS_MASTER_URI=http://127.0.0.1:$MPORT ROS_IP=127.0.0.1 ROS_HOME=$OUT/ros_home_w$WORKER CUDA_VISIBLE_DEVICES=$GPU \
  ROS_PYTHON_LOG_CONFIG_FILE=$ENV_ROS/etc/ros/python_logging.conf \
  PYTHONPATH=$H/ros1_glue:$H/ros1_glue/pyros:$H:$H/GroundingDINO:${CODE_PATH}$ZSON \
    setsid timeout -k 20 "$EP_TIMEOUT" "$ENV_HAB/bin/python" habitat_evaluation.py --dataset hm3dv2 test_epi_num=$N need_video=false \
      video_output_path=$OUT/$ARM/epi$N "record.flush_on=[all]" $EVAL_ARGS \
      > "$log" 2>&1 < /dev/null &
  ph=$!; reg $ph; wait $ph; rc=$?; rm -f "$OUT/.pg/$ph"
  echo "RUN_RC=$rc SECONDS=$((SECONDS - t0))" >> "$log"
  stop_pg $pl; stop_pg $pr
  echo "$(date +%T) w$WORKER epi$N rc=$rc $(grep '^Result: ' "$log" | tail -1)"
}
worker() {
  WORKER=$1; MPORT=$((MASTER_BASE + $1))
  while [ ! -e "$OUT/ABORT" ]; do
    N=$(next_episode); [ -n "$N" ] || break
    run_episode "$N" || break
  done
}
grep -v "^[[:space:]]*$" "$EPS" > "$OUT/queue"
WPIDS=; for w in $(seq 0 $((W - 1))); do worker $w & WPIDS="$WPIDS $!"; done
wait $WPIDS     # not the VLM servers, also children of this shell
"$ENV_HAB/bin/python" "$H/parse_ros1.py" "$OUT" > "$OUT/results.tsv" && echo "wrote $OUT/results.tsv"
