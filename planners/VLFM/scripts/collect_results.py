"""Collect a VLFM run's per-episode JSONs ($ZSOS_LOG_DIR) into one record per episode.

  python scripts/collect_results.py outputs/test3 data/subsets/hm3d_test3/index.tsv > outputs/test3/results.jsonl
"""
import csv
import glob
import json
import sys

log_dir, index = sys.argv[1:3]
rows = {(r["scene"].split("-", 1)[1], r["episode_id"]): r for r in csv.DictReader(open(index), delimiter="\t")}
for f in sorted(glob.glob(f"{log_dir}/*.json")):
    d = json.load(open(f))
    r = rows[d["scene_id"], str(d["episode_id"])]
    print(json.dumps({"run_index": int(r["run_index"]), "scene": r["scene"], "episode_id": r["episode_id"], "target": r["target"], "success": d["success"], "spl": d["spl"], "distance_to_goal": d["distance_to_goal"], "steps": d["num_steps"], "failure_cause": d["failure_cause"]}))
