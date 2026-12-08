"""Scores the four paper runs in the ApexNav-style outcome bins (S, FP, No frontier, Step out, Stucking, Other).
Usage: python3 -m nav.eval.apexnav_style [--eye] [--out DIR]; --eye takes S / FP / >1m from the eye ledger."""
import argparse, csv, glob, json, math, os, re
from collections import Counter
from math import comb

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
LEDGER = ROOT + "/outputs/apexnav_online/labels/ledger.tsv"
DIST, MAXN, ESC_N, ANGLE, FWD = 0.05, 25, 10, math.pi / 6, 1
P = ROOT + "/planners/"
ARMS = [("ApexNav", "baseline", [P + "ApexNav_ros1/videos/hm3d_ros1_1000"]),
        ("ApexNav", "+ verification", [P + "ApexNav_ros1_zson/videos/hm3d_ros1_zson1000/gate"]),
        ("VLFM", "baseline", [P + "VLFM/outputs/hm3d_rec_raw1000/baseline"]),
        ("VLFM", "+ verification", [P + "VLFM/outputs/hm3d_rec_zson1000/gate"])]
BINS = ["S", "FP", "No frontier", "Step out", "Stucking", "Other"]
EYE = {"S": "S", "FS-perc": "FP", "FS-nav": ">1m"}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def stuck_fire(steps):
    """First step at which ApexNav's stuck rule would fire (None if never)."""
    esc, ne, pts, cnt, ep = False, 0, [], 0, None
    for prev, s in zip(steps, steps[1:]):
        a, b = prev["habitat_pose"]["position"], s["habitat_pose"]["position"]
        d, yaw = math.hypot(a[0] - b[0], a[2] - b[2]), s["pose"][2]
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


def feasible(m):
    y = m["start_position"][1]
    return any(y <= g["habitat_position"][1] < y + 2.0 for g in m["ground_truth_goals"])


def run_name(d):
    """Ledger run name of a run dir (.../<run> or .../<run>/<arm>)."""
    b = os.path.basename(d)
    return os.path.basename(os.path.dirname(d)) if b in ("baseline", "gate") else b


def apexnav_bin(result):
    r = result.lower()
    if r == "success": return "S"
    if r == "false positive": return "FP"
    if "stucking" in r: return "Stucking"
    if "no frontier" in r: return "No frontier"
    if "stepout" in r: return "Step out"
    return "Other"


def apexnav_episodes(d):
    """{episode: (bin, success, spl, result)} from ApexNav's per-episode logs (ROS1 baseline) or record folders."""
    out = {}
    for f in glob.glob(d + "/epi*.log"):
        t = open(f, errors="replace").read()
        res, spl = re.findall(r"^Result: (.+)$", t, re.M), re.findall(r"Average SPL\s*\|\s*([\d.]+)%", t)
        if res:
            out[int(f.rsplit("epi", 1)[1][:-4])] = (apexnav_bin(res[-1]), res[-1] == "success", float(spl[-1]) / 100, res[-1])
    for e in glob.glob(d + "/epi*/episodes.jsonl"):
        E = [x for x in jl(e) if "result" in x]
        if E:
            E = E[-1]; out[int(os.path.basename(os.path.dirname(e))[3:])] = (apexnav_bin(E["result"]), E["success"] == 1, E["spl"], E["result"])
    return out


def vlfm_episodes(d):
    out = {}
    for e in glob.glob(d + "/epi*/episodes.jsonl"):
        E = [x for x in jl(e) if "result" in x]
        if not E: continue
        E, ep = E[-1], int(os.path.basename(os.path.dirname(e))[3:])
        r = E["result"]
        if E["success"] == 1: b = "S"
        elif r in ("false positive", "last mile nav failure"): b = "FP"
        else:
            sp = glob.glob(os.path.dirname(e) + "/records/*/*/steps.jsonl")[0]
            if not feasible(json.load(open(os.path.dirname(sp) + "/meta.json"))): b = "Other"
            elif stuck_fire(jl(sp)): b = "Stucking"
            else: b = apexnav_bin(r)
        out[ep] = (b, E["success"] == 1, E["spl"], r)
    return out


def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eye", action="store_true", help="S / FP / >1m from the eye ledger")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.out = a.out or ROOT + "/outputs/apexnav_online/apexnav_style_" + ("eye" if a.eye else "auto")
    led = {(r["run"], int(r["episode"])): r["label"] for r in csv.DictReader(open(LEDGER), delimiter="\t")} if a.eye else {}
    bins = BINS[:2] + [">1m"] + BINS[2:] if a.eye else BINS
    per, rows = {}, []
    for planner, arm, dirs in ARMS:
        eps = {}
        for d in dirs:
            for ep, v in (apexnav_episodes if planner == "ApexNav" else vlfm_episodes)(d).items():
                if ep in eps: continue
                if a.eye:
                    lab = led[(run_name(d), ep)]
                    b = EYE.get(lab, "Other" if v[0] in ("S", "FP") else v[0])
                    v = (b, lab == "S", v[2], v[3], lab)
                eps[ep] = v
        assert len(eps) == 1000, (planner, arm, len(eps))
        per[(planner, arm)] = eps
    for (planner, arm), eps in per.items():
        base = per[(planner, "baseline")]
        c, n = Counter(v[0] for v in eps.values()), len(eps)
        wins = sum(eps[e][1] and not base[e][1] for e in eps); losses = sum(base[e][1] and not eps[e][1] for e in eps)
        rows.append({"planner": planner, "arm": arm, "n": n, **{b: round(100 * c[b] / n, 1) for b in bins},
                     **({"FR": sum(v[4] == "FR" for v in eps.values())} if a.eye else {}),
                     "SPL": round(100 * sum(v[2] for v in eps.values()) / n, 1),
                     "wins": "" if arm == "baseline" else wins, "losses": "" if arm == "baseline" else losses,
                     "p_success": "" if arm == "baseline" else f"{mcnemar(wins, losses):.4f}"})
    os.makedirs(a.out, exist_ok=True)
    with open(a.out + "/per_episode.tsv", "w") as f:
        f.write("planner\tarm\tepisode\tbin\tsuccess\tspl\tresult" + ("\teye" if a.eye else "") + "\n")
        for (pl, arm), eps in per.items():
            for e in sorted(eps): f.write(f"{pl}\t{arm}\t{e}\t{eps[e][0]}\t{int(eps[e][1])}\t{eps[e][2]:.4f}\t" + "\t".join(map(str, eps[e][3:])) + "\n")
    with open(a.out + "/summary.tsv", "w") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    head = {"S": "Success", "FP": "FS wrong obj.", ">1m": "FS $>$1\\,m"}
    cols = bins + ["SPL"] + (["FR"] if a.eye else [])
    tex = ["\\begin{tabular}{ll" + "r" * len(cols) + "}", "\\toprule",
           "Planner & Arm & " + " & ".join(head.get(b, b) for b in cols) + " \\\\", "\\midrule"]
    for r in rows:
        tex.append(f"{r['planner']} & {r['arm']} & " + " & ".join(f"{r[b]:.1f}" if b != "FR" else (str(r[b]) if r["arm"] != "baseline" else "--") for b in cols) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    open(a.out + "/outcomes.tex", "w").write("\n".join(tex) + "\n")
    print(open(a.out + "/summary.tsv").read())


if __name__ == "__main__":
    main()
