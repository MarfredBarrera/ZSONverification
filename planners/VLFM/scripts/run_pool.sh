#!/usr/bin/env bash
# Usage: GPU=<id> [CTR=vlfm] [WORKERS=3] [SEED=0] [NAV_SPLIT=true] scripts/run_pool.sh <episodes file> <vlfm_zson|vlfm_raw>=<run name> ...
# Evaluates the arms one after the other on one episode list (run names contain hm3d). Starts the VLM servers (vlfm container)
# and, for vlfm_zson, the Verifier (dev container) when down; stops them on exit. Resumes a run when the same line is rerun.
# Results: outputs/<run>/results.jsonl.
set -u
cd "$(dirname "$0")/.."
EPISODES=${1:?usage: run_pool.sh <episodes file> <vlfm_zson|vlfm_raw>=<run name> ...}; shift
GPU=${GPU:?set GPU}; CTR=${CTR:-vlfm}; WORKERS=${WORKERS:-3}; ROUNDS=${ROUNDS:-3}; WTIMEOUT=${WTIMEOUT:-172800}
DEV=${DEV:-zsonverification-dev-1}; VERIFIER_PORT=${VERIFIER_PORT:-8773}; NAV_SPLIT=${NAV_SPLIT:-true}
SLOG=outputs/vlfm_online/server_$VERIFIER_PORT
mkdir -p outputs; L=outputs/pool_$(date +%Y%m%d_%H%M).log; CUR=""
gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | grep -E "^$GPU," | tr '\n' ' '; }
stop_verifier() {
  for p in $(docker exec $DEV pgrep -f "^python -m perception.server --host 0.0.0.0 --port $VERIFIER_PORT "); do
    w=$(docker exec $DEV pgrep -P $p | tr '\n' ' '); docker exec $DEV kill $p
    sleep 20; for q in $w; do docker exec $DEV kill $q 2>/dev/null; done
  done
}
stop_vlm() { docker exec $CTR tmux kill-server 2>/dev/null; }
stop_workers() {
  for sig in TERM KILL; do
    P=$(docker exec $CTR pgrep -f "data/subsets/$1/w"); [ -z "$P" ] && break
    docker exec $CTR kill -$sig $P 2>/dev/null; sleep 10
  done
  echo "$1: workers left: $(docker exec $CTR pgrep -f "data/subsets/$1/w" | wc -l)"
}
cleanup() {
  trap - EXIT INT TERM; trap '' TERM
  echo "cleanup $(date) (current run: $CUR)" >> $L
  stop_verifier >> $L 2>&1; stop_vlm >> $L 2>&1
  echo "services stopped $(date); GPU MiB: $(gpus)" >> $L
  [ -n "$CUR" ] && stop_workers $CUR >> $L 2>&1
  sleep 10; echo "final GPU MiB: $(gpus)" >> $L
}
trap cleanup EXIT; trap 'exit 143' INT TERM
vlm_up() { docker exec $CTR bash -c 'for p in 12481 12482 12483 12484; do (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null || exit 1; done'; }
if ! vlm_up; then
  docker exec $CTR docker/launch_vlm_servers.sh >/dev/null
  for _ in $(seq 60); do vlm_up && break; sleep 5; done
  vlm_up || { echo "VLM servers did not come up" >> $L; exit 1; }
fi
ping_server() { docker exec $DEV sam3d-env core python -m perception.server ping http://localhost:$VERIFIER_PORT 2>/dev/null; }
start_verifier() {
  if ! ping_server >/dev/null; then
    docker exec $DEV mkdir -p /workspace/$SLOG
    docker exec -d $DEV bash -lc "cd /workspace && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 sam3d-env core python -m perception.server --host 0.0.0.0 --port $VERIFIER_PORT --gpu $GPU --selector jev_sam3 --log-dir $SLOG >> $SLOG/server.out 2>&1"
    for _ in $(seq 90); do ping_server >/dev/null && break; sleep 10; done
    ping_server >/dev/null || { echo "Verifier did not come up" >> $L; exit 1; }
  fi
}
echo "VLM servers up $(date)" >> $L
for spec in "$@"; do
  ARM=${spec%%=*}; CUR=${spec#*=}
  case $CUR in *hm3d*) ;; *) echo "run name must contain hm3d (vlfm infers the dataset type from the subset path)" >&2; exit 2 ;; esac
  case $ARM in
    vlfm_zson) ENVS="-e HABITAT_ENV_DEBUG=1 -e ZSON_VERIFIER_URL=http://$DEV:$VERIFIER_PORT -e NAV_SPLIT=$NAV_SPLIT -e SEED=${SEED:-0}"; start_verifier ;;
    vlfm_raw) ENVS="-e HABITAT_ENV_DEBUG=1 -e ZSON_RECORD=1"; stop_verifier >> $L 2>&1 ;;
    *) echo "arm must be vlfm_zson or vlfm_raw" >&2; exit 2 ;;
  esac
  echo "$CUR ($ARM) start $(date)" >> $L
  noprogress=0; last=-1
  first=$(ls -d data/subsets/$CUR/w*_r* 2>/dev/null | sed 's/.*_r//' | sort -n | tail -n 1)
  first=$(( ${first:--1} + 1 ))
  for rnd in $(seq $first $((first + 99))); do
    left=$(docker exec $CTR python scripts/pool_plan.py plan $CUR $EPISODES $WORKERS $rnd)
    echo "$CUR round $rnd: $left episodes left $(date)" >> $L
    [ "$left" -eq 0 ] && break
    if [ "$left" -eq "$last" ]; then noprogress=$((noprogress + 1)); [ $noprogress -ge $ROUNDS ] && { echo "$CUR: no progress, stop" >> $L; break; }; else noprogress=0; fi
    last=$left
    for k in $(seq 0 $((WORKERS - 1))); do
      W=$CUR/w${k}_r$rnd
      [ -f data/subsets/$W/val/val.json.gz ] || continue
      docker exec -d $ENVS -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 $CTR bash -lc "cd /workspace/VLFM && mkdir -p outputs/$W && ZSOS_LOG_DIR=outputs/$W ZSON_EPISODE_INDEX=data/subsets/$W/index.tsv setsid timeout $WTIMEOUT python -m vlfm.run --config-name=experiments/vlfm_objectnav_hm3d_apexnav1000 habitat.dataset.data_path=data/subsets/$W/val/val.json.gz > outputs/$W/run.log 2>&1"
      sleep 20
    done
    sleep 30; while docker exec $CTR pgrep -f "data/subsets/$CUR/w" >/dev/null; do sleep 30; done
    stop_workers $CUR >> $L 2>&1
  done
  echo "$CUR done: $(docker exec $CTR python scripts/pool_plan.py collect $CUR) episodes $(date)" >> $L
  CUR=""
done
echo "all done $(date)" >> $L
