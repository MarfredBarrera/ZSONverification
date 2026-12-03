#!/usr/bin/env bash
# Queue for the two lowered-target-threshold gate runs (host side). One job per planner, each on its own GPU:
#   VLFM    hm3d_gate_coco01_1000   vlfm_zson, COCO_CONF=0.1 (VLFM coco_threshold 0.8 -> 0.1 and the YOLO server floor 0.25 -> 0.1)
#   ApexNav hm3d_split_conf03_1000  split arm, FUSION_THRESHOLD_DELTA=0.3 (every per-class fused-confidence cutoff - 0.3)
# Each job: wait for a GPU with >= $NEED_MIB MiB free (the Verifier alone holds ~29 GB; no other user on it), run a 4-episode
# smoke (scripts/queue_conf_runs.sh validates every recorded field), and only then the 1000 episodes.
# The Verifier is started before the VLM servers (JEV loading peaks at ~28 GB). A failed start retries; a failed smoke stops the job.
# Our GPU use is capped at 2: a job starts only while (run_pool.sh processes alive) < 2.
#   setsid scripts/queue_conf_runs.sh > outputs/queue_conf/queue.out 2>&1 < /dev/null &
#   status: tail outputs/queue_conf/queue.log     stop: kill -TERM $(cat outputs/queue_conf/queue.pid)   (stops pools, Verifiers, sims)
set -u
cd "$(dirname "$0")/.."
Q=outputs/queue_conf; mkdir -p $Q; LOG=$Q/queue.log; echo $$ > $Q/queue.pid
NEED=${NEED_MIB:-42000}; DEV=zsonverification-dev-1; WTIME=${RUN_TIMEOUT:-40h}
V_RUN=hm3d_gate_coco01_1000; V_PORT=8792; V_CTR=vlfm_c01
A_RUN=hm3d_split_conf03_1000; A_PORT=8791; A_DOM0=211; A_SESSION=zson_c03; A_VLM=12581
log() { echo "$(date '+%F %T') $*" >> $LOG; }

claimed() { ls $Q/gpu_*.claim 2>/dev/null | sed 's/.*gpu_\([0-9]*\).claim/\1/'; }
free_gpus() { nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits | awk -F', ' '{print $1, $2-$3}' | sort -k2 -nr; }
# claim <job>: block until a GPU is free enough (twice, 30 s apart) and our cap allows it; prints the index
claim() {
  while :; do
    (
      flock 9
      pools=$(pgrep -fc '^bash (\./)?scripts/run_pool.sh'); own=$(claimed | wc -l)
      [ $(( (pools > own ? pools - own : 0) + own )) -lt 2 ] || exit 1   # foreign pools + our claims < 2 GPUs
      while read -r g f; do
        claimed | grep -qx $g && continue
        [ "$f" -ge $NEED ] || continue
        sleep 30; [ "$(free_gpus | awk -v g=$g '$1==g{print $2}')" -ge $NEED ] || continue
        echo $1 > $Q/gpu_$g.claim; echo $g; exit 0
      done < <(free_gpus)
      exit 1
    ) 9> $Q/lock && return 0
    sleep 60
  done
}
release() { rm -f $Q/gpu_$1.claim; }

stop_verifier() {   # $1 port: the Verifier of this job only (and its workers)
  for p in $(docker exec $DEV pgrep -f "^python -m perception.server --host 0.0.0.0 --port $1 "); do
    w=$(docker exec $DEV pgrep -P $p | tr '\n' ' '); docker exec $DEV kill $p; sleep 20
    for q in $w; do docker exec $DEV kill $q 2>/dev/null; done
  done
}
start_verifier() {   # $1 port, $2 gpu, $3 log dir (repo relative)
  local ping="docker exec $DEV sam3d-env core python -m perception.server ping http://localhost:$1"
  docker exec $DEV mkdir -p /workspace/$3
  docker exec -d $DEV bash -lc "cd /workspace && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 sam3d-env core python -m perception.server --host 0.0.0.0 --port $1 --gpu $2 --selector jev_sam3 --log-dir $3 >> $3/server.out 2>&1"
  for _ in $(seq 90); do $ping >/dev/null 2>&1 && return 0; sleep 10; done
  stop_verifier $1; return 1
}
sampler() { while :; do log "usage $1: GPU $2 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $2) | $(docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' | grep -E 'apexnav|vlfm_c01|dev' | tr '\n' ';')"; sleep 600; done; }

# validate <root> <run> <episodes file> <native fusion check 0|1>: every field the CLOSER FS/FR attribution needs
validate() {
  python3 - "$1" "$2" "$3" "$4" <<'E' || return 1
import glob, json, os, sys
root, run, eps, apex = sys.argv[1], sys.argv[2], open(sys.argv[3]).read().split(), sys.argv[4] == "1"
native = {"couch": .6, "tv": .45, "chair": .5, "toilet": .45, "bed": .65, "potted plant": .4}
for e in eps:
    d = f"{root}{run}/gate/epi{e}"
    last = [json.loads(l) for l in open(d + "/episodes.jsonl") if l.strip()][-1]
    assert "result" in last, (e, "no final episodes.jsonl line")
    metas = glob.glob(d + "/records/*/*/meta.json"); assert len(metas) == 1, (e, "meta.json", metas)
    meta = json.load(open(metas[0])); steps = [json.loads(l) for l in open(metas[0].replace("meta.json", "steps.jsonl")) if l.strip()]
    assert bool(steps) == bool(last["count_steps"]), (e, "steps", len(steps), last["count_steps"])
    for s in steps:
        assert s.get("habitat_pose"), (e, s["step"], "habitat_pose")
        assert "dropped_detections" in s or apex, (e, s["step"], "dropped_detections")
        for det in s["detections"]: assert "score" in det and "semantic_instances" in det, (e, s["step"], det)
    dec = d + "/verification/decisions.jsonl"   # absent when the gate was never asked
    rows = [json.loads(l) for l in open(dec) if l.strip()] if os.path.exists(dec) else []
    assert all("ground_truth" in r for r in rows), (e, "decisions ground_truth")
    if apex: assert abs(meta["fusion_threshold"] - (native[meta["target_label"]] - 0.3)) < 1e-6, (e, meta["fusion_threshold"])
    print("ok", e, last["result"], f"steps={len(steps)} decisions={len(rows)} detections={sum(s['num_detections'] for s in steps)}"
          + ("" if apex else f" dropped={sum(len(s['dropped_detections']) for s in steps)}"))
E
}

pool_vlfm() {   # <gpu> <episodes file> <run> <workers>
  ( cd planners/VLFM/docker && VLFM_NAME=$V_CTR VLFM_GPU=$1 docker compose -p $V_CTR up -d ) >> $LOG 2>&1 || return 1
  start_verifier $V_PORT $1 outputs/vlfm_online/server_$V_PORT || return 1
  ( cd planners/VLFM && GPU=$1 CTR=$V_CTR VERIFIER_PORT=$V_PORT WORKERS=$4 COCO_CONF=0.1 timeout $WTIME bash ./scripts/run_pool.sh $2 vlfm_zson=$3 ) >> $LOG 2>&1
}
pool_apex() {
  start_verifier $A_PORT $1 outputs/apexnav_online/server_conf03 || return 1
  ( cd planners/ApexNav && GPU=$1 WORKERS=$4 DOM0=$A_DOM0 SESSION=$A_SESSION VLM_PORT_BASE=$A_VLM VERIFIER_PORT=$A_PORT SERVER_LOG=outputs/apexnav_online/server_conf03 \
      FUSION_THRESHOLD_DELTA=0.3 timeout $WTIME bash scripts/run_pool.sh $2 split=$3 ) >> $LOG 2>&1
}
cleanup_vlfm() { stop_verifier $V_PORT >> $LOG 2>&1; docker exec $V_CTR tmux kill-server 2>/dev/null; ( cd planners/VLFM/docker && VLFM_NAME=$V_CTR docker compose -p $V_CTR down ) >> $LOG 2>&1; }
cleanup_apex() { stop_verifier $A_PORT >> $LOG 2>&1; docker exec apexnav tmux kill-session -t "=$A_SESSION" 2>/dev/null; bash planners/ApexNav/scripts/stop_run.sh $1 $A_DOM0 3 >> $LOG 2>&1; }

done_count() { grep -l '"result"' $1/gate/epi*/episodes.jsonl 2>/dev/null | wc -l; }

# job <vlfm|apex>: smoke (4 episodes, validated) then the 1000; a stage is repeated (it resumes) until complete, up to 3 passes without progress
job() {
  local k=$1 d root stage run eps want g n last noprog rc S
  if [ $k = vlfm ]; then d=planners/VLFM; root=$d/outputs; else d=planners/ApexNav; root=$d/videos; fi
  for stage in smoke full; do
    if [ $stage = smoke ]; then want=4; [ $k = vlfm ] && { run=hm3d_smoke_gate_coco01; eps=outputs/smoke_conf_eps.tsv; } || { run=hm3d_smoke_split_conf03; eps=videos/smoke_conf_eps.txt; }
    else want=1000; [ $k = vlfm ] && { run=$V_RUN; eps=episodes_apexnav1000.tsv; } || { run=$A_RUN; eps=videos/hm3dv2_val1000.txt; }; fi
    last=-1; noprog=0
    while [ "$(done_count $root/$run)" -lt $want ]; do
      [ $noprog -ge 3 ] && { log "$k $stage: no progress in 3 passes, job stopped"; return 1; }
      g=$(claim $k); log "$k $stage: GPU $g claimed, starting $run"
      sampler $k $g & S=$!
      if [ $k = vlfm ]; then pool_vlfm $g $eps $run $([ $stage = smoke ] && echo 2 || echo 3); else pool_apex $g $eps $run $([ $stage = smoke ] && echo 2 || echo 3); fi; rc=$?
      kill $S 2>/dev/null
      if [ $k = vlfm ]; then cleanup_vlfm; else cleanup_apex $run; fi
      release $g
      n=$(done_count $root/$run); log "$k $stage: pool rc=$rc, $n/$want episodes done; GPU $g now $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $g)"
      [ "$n" -gt "$last" ] && noprog=0 || noprog=$((noprog + 1)); last=$n
      [ "$n" -lt $want ] && sleep 300
    done
    if [ $stage = smoke ]; then
      validate $root/ $run $d/$eps $([ $k = vlfm ] && echo 0 || echo 1) >> $LOG 2>&1 || { log "$k smoke FAILED validation: job stopped, full run not started"; return 1; }
      log "$k smoke validated"
    fi
  done
  log "$k finished: $(done_count $root/$run) episodes"
}

trap 'trap "" TERM INT; log "queue TERM"; kill $(jobs -p) 2>/dev/null; pkill -TERM -f "^bash (\./)?scripts/run_pool.sh .*(conf03|coco01)"; sleep 90; cleanup_vlfm; cleanup_apex $A_RUN; rm -f $Q/gpu_*.claim; trap - TERM; kill -TERM 0' TERM INT
printf "193\n463\n222\n408\n" > planners/VLFM/outputs/smoke_conf_eps.tsv
printf "84\n324\n63\n455\n" > planners/ApexNav/videos/smoke_conf_eps.txt
log "queue start (NEED_MIB=$NEED)"
job vlfm & job apex & wait
log "queue end"
