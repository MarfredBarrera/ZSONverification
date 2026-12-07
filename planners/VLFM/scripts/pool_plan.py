"""Bookkeeping of scripts/run_pool.sh (runs in the vlfm container, cwd = the VLFM repo).

  python scripts/pool_plan.py plan    <run> <episodes file> <workers> <round>   # subsets of the not-yet-done episodes
  python scripts/pool_plan.py collect <run>                                     # outputs/<run>/results.jsonl, prints done count

Episodes file: run_index per line (first token; the TSV episodes_apexnav1000.tsv works too). Worker k of round n runs
data/subsets/<run>/w<k>_r<n> and writes outputs/<run>/w<k>_r<n>; an episode is done when one of those folders has its JSON.
"""
import csv
import glob
import json
import os
import subprocess
import sys


def done_results(run):
    """{run_index: record} of every finished episode of every worker folder of the run."""
    out = {}
    for d in sorted(glob.glob(f"outputs/{run}/w*_r*")):
        index = f"data/subsets/{run}/{os.path.basename(d)}/index.tsv"
        if not os.path.exists(index):
            continue
        rows = {(r["scene"].split("-", 1)[1], r["episode_id"]): r for r in csv.DictReader(open(index), delimiter="\t")}
        for f in sorted(glob.glob(f"{d}/*.json")):
            j = json.load(open(f))
            r = rows[j["scene_id"], str(j["episode_id"])]
            out[int(r["run_index"])] = {
                "run_index": int(r["run_index"]), "scene": r["scene"], "episode_id": r["episode_id"], "target": r["target"],
                "success": j["success"], "spl": j["spl"], "distance_to_goal": j["distance_to_goal"],
                "steps": j["num_steps"], "failure_cause": j["failure_cause"], "worker": os.path.basename(d)}
    return out


if sys.argv[1] == "collect":
    run = sys.argv[2]
    res = done_results(run)
    with open(f"outputs/{run}/results.jsonl", "w") as f:
        for i in sorted(res):
            f.write(json.dumps(res[i]) + "\n")
    print(len(res))
else:
    run, episodes, workers, rnd = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    wanted = [int(l.split()[0]) for l in open(episodes) if l.split() and l.split()[0].isdigit()]
    done = done_results(run)
    todo = [i for i in wanted if i not in done]
    for k in range(workers):
        mine = todo[k::workers]   # interleaved: every worker visits every scene
        if mine:
            subprocess.run([sys.executable, "scripts/make_episode_subset.py", "--out", f"data/subsets/{run}/w{k}_r{rnd}",
                            "--run-indices", ",".join(map(str, mine))], check=True, stdout=subprocess.DEVNULL)
    print(len(todo))
