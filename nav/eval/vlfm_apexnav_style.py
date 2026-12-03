"""VLFM runs in the ApexNav-style outcome bins (S, FP, >1 m, No frontier, Step out, Stucking, Other), CPU only.

  python3 -m nav.eval.vlfm_apexnav_style [--out DIR]

S / FP / >1 m come from the eye ledger (S, FS-perc, FS-nav+NAV). Every other episode: Other if no goal lies on the start floor
(ApexNav failure_check.is_on_same_floor), else Stucking if ApexNav's stuck rule (exploration_fsm.cpp callActionPlanner, applied to
VLFM's per-step poses) fires, else No frontier (STOP by no frontier) / Step out (500 steps) / Other.
Stuck rule: per action, displacement to the previous pose < 0.05 m -> count++ else 0; count >= 25 -> STUCKING.  Escape-from-stuck
(started when a MOVE_FORWARD did not move, unless at a past stuck point/yaw) suspends counting for 10 actions and ends when the
agent moves; fire_plain below is the same without that escape."""
import argparse, csv, glob, json, math, os
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RUNS = {"VLFM baseline": ("hm3d_rec_raw1000", "baseline"), "VLFM + verification": ("hm3d_rec_zson1000", "gate")}
LEDGER = ROOT + "/outputs/apexnav_online/labels/ledger.tsv"
DIST, MAXN, ESC_N, ANGLE, FWD = 0.05, 25, 10, math.pi / 6, 1
BINS = ["S", "FP", ">1m", "No frontier", "Step out", "Stucking", "Other"]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def stuck_fire(steps, escape):
    """First step at which ApexNav would return STUCKING (or None)."""
    esc, ne, pts, cnt, ep = False, 0, [], 0, None
    for prev, s in zip(steps, steps[1:]):
        a, b = prev["habitat_pose"]["position"], s["habitat_pose"]["position"]
        d, yaw = math.hypot(a[0] - b[0], a[2] - b[2]), s["pose"][2]
        if escape:
            if not esc and d < DIST and prev["action"] == FWD:
                if not any(math.hypot(q[0] - b[0], q[2] - b[2]) < DIST and abs(py - yaw) < ANGLE for q, py in pts):
                    esc, ne, ep = True, 0, (b, yaw)
            if esc and d >= DIST:
                esc = False
            if esc and ne >= ESC_N:
                esc = False
                pts.append(ep)
            elif esc:
                ne += 1
                continue
        cnt = cnt + 1 if d < DIST else 0
        if cnt >= MAXN:
            return s["step"]
    return None


def frozen(steps):
    last = steps[-1]["habitat_pose"]["position"]
    t = steps[-100:]
    return len(steps) >= 100 and all(math.hypot(s["habitat_pose"]["position"][0] - last[0], s["habitat_pose"]["position"][2] - last[2]) < 0.3 for s in t)


def feasible(m):
    y = m["start_position"][1]
    return any(y <= g["habitat_position"][1] < y + 2.0 for g in m["ground_truth_goals"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ROOT + "/outputs/apexnav_online/vlfm_apexnav_style_2026-11-27")
    a = ap.parse_args()
    led = {(r["run"], int(r["episode"])): r["label"] for r in csv.DictReader(open(LEDGER), delimiter="\t")}
    rows = []
    for name, (run, arm) in RUNS.items():
        for d in sorted(glob.glob(f"{ROOT}/planners/VLFM/outputs/{run}/{arm}/epi*"), key=lambda p: int(p.rsplit("epi", 1)[1])):
            ep = int(d.rsplit("epi", 1)[1])
            E = jl(d + "/episodes.jsonl")[-1]
            sp = glob.glob(d + "/records/*/*/steps.jsonl")[0]
            steps, meta = jl(sp), json.load(open(os.path.dirname(sp) + "/meta.json"))
            lab = led[(run, ep)]
            ending = ("no frontier" if E["final_state"] == 4 and E["expl_result"] == 6 else
                      "step out" if E["count_steps"] >= 500 else "stop" if E["final_state"] == 4 else "other")
            fp, fe, fz = stuck_fire(steps, False), stuck_fire(steps, True), frozen(steps)
            if lab == "S": cat = "S"
            elif lab == "FS-perc": cat = "FP"
            elif lab in ("FS-nav", "NAV"): cat = ">1m"
            elif not feasible(meta): cat = "Other"
            elif fe: cat = "Stucking"
            else: cat = {"no frontier": "No frontier", "step out": "Step out"}.get(ending, "Other")
            rows.append(dict(arm=name, run=run, epi=ep, label=lab, category=cat, ending=ending, stuck_fire_step=fe or "",
                             fire_plain=fp or "", frozen_end=int(fz), spl=E["spl"], steps=E["count_steps"]))
    os.makedirs(a.out, exist_ok=True)
    with open(a.out + "/per_episode.tsv", "w") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    out = [f"{'arm':20s} n " + " ".join(f"{b:>11s}" for b in BINS) + "   FR    SPL"]
    for name in RUNS:
        R = [r for r in rows if r["arm"] == name]; n = len(R); c = Counter(r["category"] for r in R)
        out.append(f"{name:20s} {n} " + " ".join(f"{100 * c[b] / n:10.1f}%" for b in BINS) +
                   f" {sum(r['label'] == 'FR' for r in R):4d} {100 * sum(r['spl'] for r in R) / n:6.1f}")
        out.append("  counts " + " ".join(f"{b}={c[b]}" for b in BINS))
        for key in ("stuck_fire_step", "fire_plain"):
            fired = [r for r in R if r[key] != ""]
            out.append(f"  {key} fires: {len(fired)} total; by category " + str(dict(Counter(r["category"] for r in fired))))
        fz = [r for r in R if r["frozen_end"]]
        out.append(f"  frozen at end (>=100 final steps within 0.3 m): {len(fz)}; by category " + str(dict(Counter(r["category"] for r in fz)))
                   + f"; frozen & not stuck-fire: {sum(r['stuck_fire_step'] == '' for r in fz)}")
    print("\n".join(out)); open(a.out + "/summary.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
