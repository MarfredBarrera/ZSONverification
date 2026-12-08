"""Write a habitat ObjectNav dataset holding only the listed run_index episodes of episodes_apexnav1000.tsv."""
import argparse
import csv
import gzip
import json
import os
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--tsv", default="episodes_apexnav1000.tsv")
p.add_argument("--src", default="data/datasets/objectnav/hm3d/v2/val")
p.add_argument("--out", required=True, help="output dataset dir, e.g. data/subsets/hm3d_subset")
p.add_argument("--run-indices", required=True, help="comma-separated run_index values of the TSV")
a = p.parse_args()

keep = {int(i) for i in a.run_indices.split(",")}
wanted = defaultdict(list)
run_index = {}
for r in csv.DictReader(open(a.tsv), delimiter="\t"):
    if int(r["run_index"]) in keep:
        wanted[r["scene"].split("-", 1)[1]].append(int(r["episode_id"]))
        run_index[r["scene"].split("-", 1)[1], int(r["episode_id"])] = r
assert sum(map(len, wanted.values())) == len(keep), "run_index not in the TSV"

os.makedirs(f"{a.out}/val/content", exist_ok=True)
index = open(f"{a.out}/index.tsv", "w")
index.write("run_index\tscene\tepisode_id\ttarget\n")
for scene, idx in wanted.items():
    for rank, i in enumerate(sorted(idx)):
        r = run_index[scene, i]
        index.write(f"{r['run_index']}\t{r['scene']}\t{rank}\t{r['target']}\n")
    d = json.load(gzip.open(f"{a.src}/content/{scene}.json.gz"))
    d["episodes"] = [d["episodes"][i] for i in sorted(idx)]
    json.dump(d, gzip.open(f"{a.out}/val/content/{scene}.json.gz", "wt"))
json.dump(json.load(gzip.open(f"{a.src}/val.json.gz")), gzip.open(f"{a.out}/val/val.json.gz", "wt"))
print(f"{sum(map(len, wanted.values()))} episodes in {len(wanted)} scenes -> {a.out}")
