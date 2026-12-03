"""Brier score of the stop decision: how confidently wrong is each arm? (false-stop severity from the system's own confidence)

Unit = one episode's decisive perception call, outcome y from the eye ledger:
  S / NAV   the accepted object is a real goal, y = 1, p = confidence of the final accept
  FS-perc   accepted a non-goal, y = 0,          p = confidence of the final accept      (Brier term p^2)
  FR        gate rejected a real goal, y = 1,     p = confidence of the last rejection of a real-goal cluster
  EXPL / FS-nav / no commit: no perception call on the stopped object -> not scored (term 0 in the per-episode mean).
Confidence p:
  raw arm   planner_commit.confidence at the commit (first step of the last non-EXPLORE stretch, as fp_severity.decision_frame):
            ApexNav fused cluster confidence, VLFM detector score. Old ApexNav episodes without planner_commit: the highest
            confident target cluster at that step (ApexNav's mode-1 rule). Unscored: ApexNav SEARCH_EXTREME give-up stops and old
            mode-3 (suspicious-object) commits, whose target score is not logged; this leaves low-confidence raw FS out (conservative).
  gate arm  server call: SAM3 verdict.scores[target]; approach call: the Dirichlet belief (size.belief_after[target]) at its commit.
Scores are not calibrated probabilities and the scales differ by system, so each arm is also Platt-calibrated on its own outcomes
(10-fold cross-fitted; gate arms get a server/approach indicator). Reported per arm: n, raw-scale and calibrated Brier per call,
Murphy decomposition (10 bins, calibrated), FS mean p^2, and Brier per episode (sum / N episodes; the p = 1 version = (FS + FR) / N).
Raw vs gate: paired bootstrap of the per-episode Brier difference on the same episodes.
Figure: AUC of p for real goal (S/NAV) vs false stop per arm and call type, stratified bootstrap 95% CI (scale-free, no calibration).
  sam3d-env sam3d python -m nav.eval.fp_brier [fig]   -> outputs/fp_severity/brier/{calls.tsv, summary.tsv} | figures/confidence_auc.png"""
import csv, glob, json, os
import numpy as np
from nav.eval import fp_severity as fs

OUT = fs.OUT + "brier/"
POS, NEG, REJ = {"S", "NAV"}, {"FS-perc"}, {"FR"}
PAIRS = [("hm3d_raw1000", "hm3d_split1000"), ("hm3d_rec_raw1000", "hm3d_rec_zson1000"), ("ovon_raw200", "ovon_split200")]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def raw_p(run, ep):
    sp = glob.glob(f"{fs.RUNS[run][0]}/epi{ep}/records/*/*/steps.jsonl")
    if len(sp) != 1: raise FileNotFoundError(f"{len(sp)} steps.jsonl: {run} ep{ep}")
    S = jl(sp[0]); t = len(S)
    while t > 0 and S[t - 1]["final_state"] != 0: t -= 1
    if t == len(S) or S[t]["expl_result"] == 6: return None   # never committed / SEARCH_EXTREME give-up stop (not an accept)
    c = [r["planner_commit"]["confidence"] for r in S[t:] if (r.get("planner_commit") or {}).get("confidence") is not None]
    if c: return c[0], "commit"
    if fs.RUNS[run][1] != "apexnav" or S[t]["expl_result"] != 1: return None
    # ApexNav mode-1 commits logged before planner_commit: its rule (highest confident target cluster; = planner_commit on 298/298).
    # Mode-3 (suspicious) commits rank all clusters by target score, which is not logged for non-target clusters -> unscored.
    cs = [k["confidence"] for k in S[t]["object_fusion"]["clusters"] if k["best_label"] == 0 and k.get("is_confident")]
    return (max(cs), "commit") if cs else None


def call_p(d, r):
    """(p, source) of one gate decision, or None (undecided approach)."""
    if r.get("approach") is None:
        return (r["verdict"]["scores"][r["target"]], "server") if r.get("verdict") else None   # no verdict = server call failed
    ap = f"{d}/verification/approach/{os.path.basename(r['approach']['log'])}/approach.jsonl"
    c = [e for e in jl(ap) if e.get("event") == "commit" and "belief_after" in (e.get("size") or {})]
    return (c[-1]["size"]["belief_after"][r["target"]], "approach") if c else None


def gate_p(run, ep, label):
    d = f"{fs.RUNS[run][0]}/epi{ep}"
    if not os.path.exists(d + "/verification/decisions.jsonl"): return None   # the gate was never called
    dec = jl(d + "/verification/decisions.jsonl")
    if label in REJ:   # last rejection of a cluster that any decision's ground truth marks as a real goal instance
        true = {x["cluster"]["id"] for x in dec if x.get("cluster") and (x.get("ground_truth") or {}).get("is_correct_instance")}
        rej = [x for x in dec if x.get("state") == -1 and x.get("cluster") and x["cluster"]["id"] in true]
        rej = [c for c in map(lambda x: call_p(d, x), rej) if c]
        return rej[-1] if rej else None
    acc = [x for x in dec if x.get("state") == 1]
    return call_p(d, acc[-1]) if acc else None


def platt_cv(p, src, y, k=10, seed=0):
    from sklearn.linear_model import LogisticRegression
    x = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    X = np.c_[x, src == "approach", x * (src == "approach")] if len(set(src)) > 1 else x[:, None]
    fold = np.random.default_rng(seed).permutation(len(y)) % k; q = np.zeros(len(y))
    for f in range(k):
        m = LogisticRegression(C=1e6).fit(X[fold != f], y[fold != f]); q[fold == f] = m.predict_proba(X[fold == f])[:, 1]
    return q


def murphy(q, y, bins=10):
    b = np.minimum((q * bins).astype(int), bins - 1); yb = y.mean(); rel = res = 0.0
    for i in range(bins):
        m = b == i
        if m.any(): rel += m.sum() * (q[m].mean() - y[m].mean()) ** 2; res += m.sum() * (y[m].mean() - yb) ** 2
    return rel / len(y), res / len(y), yb * (1 - yb)


def main():
    os.makedirs(OUT, exist_ok=True)
    led = {}
    for r in fs.rows(fs.LEDGER): led[(r["run"], int(r["episode"]))] = r["label"]
    calls, summ, per_ep = [], [], {}
    for run in [r for p in PAIRS for r in p]:
        eps = sorted(e for (r, e) in led if r == run); C = []; miss = []
        for e in eps:
            lab = led[(run, e)]
            if lab not in POS | NEG | REJ: continue
            pq = (raw_p(run, e) if fs.RUNS[run][3] == "raw" else gate_p(run, e, lab))
            if pq is None: miss.append(f"{e}:{lab}"); continue
            C.append(dict(run=run, episode=e, label=lab, y=int(lab not in NEG), p=float(pq[0]), source=pq[1]))
        if miss: print(run, "no confidence for", len(miss), "calls:", " ".join(miss))
        p, y, src = (np.array([c[k] for c in C]) for k in ("p", "y", "source"))
        q = platt_cv(p, src, y)
        for c, v in zip(C, q): c["q"] = float(v)
        rel, res, unc = murphy(q, y); fsm = y == 0
        bq = (q - y) ** 2; per_ep[run] = {c["episode"]: v for c, v in zip(C, bq)}
        summ.append(dict(run=run, arm=fs.RUNS[run][3], episodes=len(eps), calls=len(C), FS=int(fsm.sum()), FR=sum(c["label"] in REJ for c in C),
                         unscored=len(miss), brier_raw=((p - y) ** 2).mean(), brier_cal=bq.mean(), reliability=rel, resolution=res, uncertainty=unc,
                         FS_mean_p2=(p[fsm] ** 2).mean() if fsm.any() else np.nan, FS_mean_q2=(q[fsm] ** 2).mean() if fsm.any() else np.nan,
                         brier_per_ep_cal=bq.sum() / len(eps), brier_per_ep_binary=(fsm.sum() + sum(c["label"] in REJ for c in C)) / len(eps)))
        calls += C
    with open(OUT + "calls.tsv", "w") as f:
        w = csv.DictWriter(f, list(calls[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(calls)
    rng = np.random.default_rng(0)
    for a, b in PAIRS:
        eps = sorted(e for (r, e) in led if r == a and (b, e) in led)
        dlt = np.array([per_ep[a].get(e, 0.0) - per_ep[b].get(e, 0.0) for e in eps])
        bs = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(10000)])
        for s in summ:
            if s["run"] == b: s.update(delta_vs_raw=dlt.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p_boot=float((bs <= 0).mean()))
    with open(OUT + "summary.tsv", "w") as f:
        w = csv.DictWriter(f, list(summ[1]), delimiter="\t", lineterminator="\n"); w.writeheader()
        for s in summ: w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in s.items()})
    print(open(OUT + "summary.tsv").read())


def fig():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C = {"raw": "#2a78d6", "gate": "#2e9e5b"}   # = fp_plot.C
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titlelocation": "left",
                         "mathtext.fontset": "stix", "font.family": "STIXGeneral"})   # Times, as the paper figures
    from sklearn.metrics import roc_auc_score
    R = [r for r in fs.rows(OUT + "calls.tsv") if r["label"] not in REJ]; rng = np.random.default_rng(0)
    GR = [("ApexNav · HM3D", PAIRS[0]), ("VLFM · HM3D", PAIRS[1]), ("ApexNav · OVON", PAIRS[2])]
    KIND = [("raw", "commit", "Baseline: planner confidence", "o", "full"), ("gate", "server", "+ Verifier: SAM3 score (server call)", "o", "full"),
            ("gate", "approach", "+ Verifier: belief (approach call)", "D", "none")]
    f, ax = plt.subplots(figsize=(7.5, 4.2)); ax.grid(axis="x", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    ax.axvline(0.5, color="#888", ls="--", lw=1); ax.text(0.5, 1.0, "chance", color="#666", fontsize=8, ha="center", va="bottom", transform=ax.get_xaxis_transform())
    yt, seen = [], set()
    for g, (gname, pair) in enumerate(GR):
        rows_g = []
        for k, (arm, src, lab, mk, fill) in enumerate(KIND):
            X = [r for r in R if r["run"] == pair[arm == "gate"] and r["source"] == src]
            y = np.array([int(r["y"]) for r in X]); p = np.array([float(r["p"]) for r in X]); nf = int((y == 0).sum())
            if nf < 3: continue
            pos, neg = p[y == 1], p[y == 0]
            bs = [roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(nf)], np.r_[rng.choice(pos, len(pos)), rng.choice(neg, nf)]) for _ in range(2000)]
            a = roc_auc_score(y, p); yy = -(g * 4 + k); c = C[arm]
            ax.plot(np.percentile(bs, [2.5, 97.5]), [yy, yy], color=c, lw=2, solid_capstyle="round")
            ax.plot(a, yy, mk, ms=8, color=c, mfc=c if fill == "full" else "white", mew=2, label=None if lab in seen else lab); seen.add(lab); rows_g.append(yy)
            ax.text(1.005, yy, f"{a:.2f}   {nf} FS / {len(pos)} S", va="center", fontsize=8, color="#444", transform=ax.get_yaxis_transform())
        yt.append((np.mean(rows_g), gname))
    ax.set_yticks([t for t, _ in yt], [n for _, n in yt]); ax.tick_params(axis="y", length=0); ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("AUC of the system's own confidence, real goal vs false stop\n0.5 = false stops as confident as real goals  …  1 = always less confident")
    ax.set_title("How confidently wrong is the stop?  (95% bootstrap CI)", pad=14)
    h, l = ax.get_legend_handles_labels(); ax.legend(h, l, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    f.tight_layout(); f.subplots_adjust(right=0.8); f.savefig(fs.OUT + "figures/confidence_auc.png", dpi=150, bbox_inches="tight"); print(fs.OUT + "figures/confidence_auc.png")


if __name__ == "__main__":
    import sys
    fig() if sys.argv[1:] == ["fig"] else main()
