"""Write a habitat ObjectNav dataset holding only the episodes listed in a TSV.

The TSV (run_index, scene, episode_id, target; see episodes_apexnav1000.tsv) identifies an
episode by its position in the HM3D-v2 val scene file, which is the episode_id ApexNav logs
(habitat renumbers episodes by file position on load; the file's own ids are not unique).
Habitat will renumber the subset the same way, so <out>/index.tsv maps run_index to the
(scene, episode_id) a run over the subset reports. The dataset path must contain "hm3d"
(VLFM infers the dataset type from it). Use the result with
  python -m vlfm.run habitat.dataset.data_path=<out>/val/val.json.gz
and join the results with scripts/collect_results.py.
"""
import argparse
import csv
import gzip
import json
import os
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--tsv", default="episodes_apexnav1000.tsv")
p.add_argument("--src", default="data/datasets/objectnav/hm3d/v2/val")
p.add_argument("--out", required=True, help="output dataset dir, e.g. data/subsets/test3")
p.add_argument("--run-indices", help="comma-separated run_index subset of the TSV (default: all)")
a = p.parse_args()

keep = {int(i) for i in a.run_indices.split(",")} if a.run_indices else None
wanted = defaultdict(list)  # scene hash -> episode positions
run_index = {}
for r in csv.DictReader(open(a.tsv), delimiter="\t"):
    if keep is None or int(r["run_index"]) in keep:
        wanted[r["scene"].split("-", 1)[1]].append(int(r["episode_id"]))
        run_index[r["scene"].split("-", 1)[1], int(r["episode_id"])] = r
assert keep is None or sum(map(len, wanted.values())) == len(keep), "run_index not in the TSV"

os.makedirs(f"{a.out}/val/content", exist_ok=True)
index = open(f"{a.out}/index.tsv", "w")
index.write("run_index\tscene\tepisode_id\ttarget\n")
for scene, idx in wanted.items():
    for rank, i in enumerate(sorted(idx)):  # habitat's episode_id for this episode
        r = run_index[scene, i]
        index.write(f"{r['run_index']}\t{r['scene']}\t{rank}\t{r['target']}\n")
    d = json.load(gzip.open(f"{a.src}/content/{scene}.json.gz"))
    d["episodes"] = [d["episodes"][i] for i in sorted(idx)]
    json.dump(d, gzip.open(f"{a.out}/val/content/{scene}.json.gz", "wt"))
json.dump(json.load(gzip.open(f"{a.src}/val.json.gz")), gzip.open(f"{a.out}/val/val.json.gz", "wt"))
print(f"{sum(map(len, wanted.values()))} episodes in {len(wanted)} scenes -> {a.out}")
