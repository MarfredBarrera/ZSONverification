"""All closed-loop arms in the ApexNav-style outcome bins, automatic labels only (no eye ledger), CPU only.

  python3 -m nav.eval.apexnav_style [--eye] [--out DIR]   -> DIR/{per_episode.tsv,summary.tsv,outcomes.tex}

Labels are the benchmark's: ApexNav's failure_check result per episode (ApexNav: the episode log's "Result:" line or the
record folder; VLFM: zson_record's port of it, which has no floor test and no stuck state). Bins, % of episodes:
  S         Habitat success (STOP within 1 m of a goal viewpoint)
  FP        any other STOP on an object ("false positive"; VLFM's "last mile nav failure", a STOP > 1 m from a committed
            real goal, is counted here: ApexNav's check cannot tell the two apart)
  Other     goal not on the start floor ("infeasible"; VLFM: failure_check.is_on_same_floor) or an unknown failure
  Stucking  ApexNav's STUCKING state (VLFM: ApexNav's stuck rule on its poses, vlfm_apexnav_style.stuck_fire)
  No frontier / Step out   the remaining endings (with or without the target passed on the way)
SPL from Habitat. McNemar on success against the arm's baseline (same 1000 episodes).
--eye: S, FP and >1m from the eye ledger instead (S; FS-perc = FP; FS-nav, NAV = >1m: the right object, STOP > 1 m away);
every other episode keeps its automatic ending bin (Other if that ending was a STOP), plus the FR count (gate false rejects,
already inside the ending bins)."""
import argparse, csv, glob, json, os, re
from collections import Counter
from math import comb

from nav.eval.vlfm_apexnav_style import LEDGER, feasible, jl, stuck_fire

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
P = ROOT + "/planners/"
# (planner, arm, run dirs: the first holding an episode wins, baseline arm of the planner)
ARMS = [("ApexNav", "baseline", [P + "ApexNav_ros1/videos/hm3d_ros1_1000"]),
        ("ApexNav", "+ verification", [P + "ApexNav_ros1_zson/videos/hm3d_ros1_zson1000/gate"]),
        ("VLFM", "baseline", [P + "VLFM/outputs/hm3d_rec_raw1000/baseline"]),
        ("VLFM", "+ verification", [P + "VLFM/outputs/hm3d_rec_zson1000/gate"]),
        ("VLFM", "+ verification s1", [P + "VLFM/outputs/hm3d_rec_zson1000_s1/gate", P + "VLFM/outputs/hm3d_rec_zson1000_s1b/gate"]),
        ("VLFM", "+ verification s2", [P + "VLFM/outputs/hm3d_rec_zson1000_s2/gate"])]
BINS = ["S", "FP", "No frontier", "Step out", "Stucking", "Other"]
EYE = {"S": "S", "FS-perc": "FP", "FS-nav": ">1m", "NAV": ">1m"}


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
    return "Other"   # infeasible, unknown failure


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
            elif stuck_fire(jl(sp), True): b = "Stucking"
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
                if a.eye:   # (bin, success, spl, result, eye label): success = eye S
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
    head = {"S": "Success", "FP": "False pos.", ">1m": "$>$1\\,m"}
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
