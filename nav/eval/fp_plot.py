"""Pooled ApexNav + VLFM false stops, baseline vs verifier (decision frame) -> outputs/fp_severity/figures/:
paper figures (single column, STIX) -> outputs/figures/fp_severity/: pooled_llm_rating: blind LLM judges (each case counts 1/2 to
Opus's and 1/2 to Sonnet's rating), one panel per arm; pooled_<score>: SigLIP score on the object crop; caught_<score>,
caught_pooled_<score>: matched-episode split; fp_examples, fp_caught_examples: example images. Diagnostic: <score>_examples.png (example crops) in outputs/fp_severity/figures/.
  sam3d-env sam3d python -m nav.eval.fp_plot [lerf|lerf_t10|lerf_t50|rel_sem_sep]"""
import csv, os, sys, numpy as np, scipy.stats as st, matplotlib; from PIL import Image; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from nav.eval import fp_masks as fm, fp_severity as fs
D = fs.OUT; FIG = D + "figures/"; PAPER = fs.ROOT + "/outputs/figures/fp_severity/"; os.makedirs(FIG, exist_ok=True); os.makedirs(PAPER, exist_ok=True); ARMS = ("raw", "gate"); C = {"raw": "#7f7f7f", "gate": "#7b4fb3"}; NAME = {"raw": "Baseline", "gate": "+ Verifier"}; MK = {"apexnav": "o", "vlfm": "^"}
rows = lambda f: [r for r in csv.DictReader(open(D + f), delimiter="\t") if r["kind"] == "item"]
arm = lambda r: "raw" if r["arm"] == "raw" else "gate"
def test(V):
    u = st.mannwhitneyu(V["raw"], V["gate"], alternative="greater"); auc = u.statistic / len(V["raw"]) / len(V["gate"])
    return f"AUC {auc:.2f}, p {'< .001' if u.pvalue < .001 else f'{u.pvalue:.3f}'}"
def legend(ax, V, extra=()):
    h = [plt.Rectangle((0, 0), 1, 1, color=C[a], label=f"{NAME[a]}  (n={len(V[a])}, mean {V[a].mean():.2f})") for a in ARMS]
    ax.legend(handles=h + list(extra), frameon=False, loc="upper left")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8, "axes.titlelocation": "left",
                     "mathtext.fontset": "stix", "font.family": "STIXGeneral", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})   # as nav/eval/fig_gate.py etc. (RSS: Times)
def paper(fig, name):
    fig.savefig(PAPER + name + ".pdf", dpi=600); fig.savefig(PAPER + name + ".png", dpi=300); print(PAPER + name + ".pdf")
def grid(*axs):   # no grid lines, as the other paper figures
    pass
PN = {"apexnav": "ApexNav", "vlfm": "VLFM"}
S = sys.argv[1] if len(sys.argv) > 1 else "lerf"   # SigLIP score column of siglip/scores.tsv
YL = {"rel_sem_sep": ("(best label - goal) / (best label - worst label)\n0 = goal is the best label  …  1 = the worst", (-0.03, 0.8), "SigLIP relative semantic separation"),
      **{c: ("1 - relevancy\n0 = goal  …  1 = not the goal", (-0.03, 1.03), f"SigLIP relevancy{t}")
         for c, t in (("lerf", ""), ("lerf_t10", ", T = 10"), ("lerf_t50", ", T = 50"))},
}[S]
YS = {"rel_sem_sep": "SigLIP relative separation", "lerf": "SigLIP severity", "lerf_t10": "SigLIP severity",
      "lerf_t50": "SigLIP severity"}[S]

# LLM rating: fraction of each arm at each rating, dashed line at the arm's mean
fig, (a1t, a1b) = plt.subplots(2, 1, figsize=(3.4, 2.4), sharex=True, sharey=True); grid(a1t, a1b)
Q = rows("llm_judge/scores.tsv"); x = np.arange(1, 6)
V = {a: np.array([float(r["mean"]) for r in Q if arm(r) == a]) for a in ARMS}
F = {a: np.array([np.mean([(int(r["opus"]) == l) + (int(r["sonnet"]) == l) for r in Q if arm(r) == a]) / 2 for l in range(1, 6)]) for a in ARMS}   # python ints: numpy bools would add as OR
for ax, a in zip((a1t, a1b), ARMS):   # one panel per arm, same axes
    ax.bar(x, F[a], width=0.5, color=C[a]); ax.axvline(V[a].mean(), color="black", ls="--", lw=0.9, zorder=3)
    ax.text(0.99, 0.95, NAME[a], transform=ax.transAxes, ha="right", va="top", color=C[a], weight="bold")
    ax.set(ylabel="fraction", yticks=np.arange(0, 0.51, 0.1))
a1b.set(xticks=x, xlim=(0.5, 5.5), ylim=(0, 0.55), xlabel="LLM severity rating")
print("llm", {a: F[a].round(3) for a in ARMS}, test(V))
fig.tight_layout(pad=0.3); paper(fig, "pooled_llm_rating")

# SigLIP score on a crop of the decision frame around the stopped object (fp_siglip): violin + dots (marker = planner)
fig, a2 = plt.subplots(figsize=(3.4, 2.3)); grid(a2)
T = list(csv.DictReader(open(D + "siglip/scores.tsv"), delimiter="\t"))
R = [(r["planner"], arm(r) if r["kind"] == "item" else "ref", float(r[S])) for r in T]
G3 = ARMS + ("ref",); C3 = {**C, "ref": "#1b8a4b"}; N3 = {**{a: NAME[a] + "\nfalse stops" for a in ARMS}, "ref": "correct\nstops"}
V = {a: np.array([v for _, b, v in R if b == a]) for a in G3}; rng = np.random.default_rng(0)
for i, a in enumerate(G3):
    a2.violinplot(V[a], [i], widths=0.7, showextrema=False)["bodies"][0].set(facecolor=C3[a], alpha=0.18, edgecolor="none")
    for pl in MK:
        v = np.array([v for p, b, v in R if b == a and p == pl])
        a2.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=7, marker=MK[pl], color=C3[a], edgecolor="white", linewidth=0.3, zorder=3)
    a2.hlines(V[a].mean(), i - 0.28, i + 0.28, color=C3[a], ls="--", lw=1.0, zorder=4)
a2.axvline(1.5, color="#bbb", lw=0.8, ls=":")
a2.set(xticks=range(3), xticklabels=[N3[a] for a in G3], xlim=(-0.5, 2.5), ylim=YL[1], ylabel=YS)
a2.legend(handles=[plt.Line2D([], [], ls="", marker=MK[p], color="black", ms=3, label=n) for p, n in (("apexnav", "ApexNav"), ("vlfm", "VLFM"))], frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
print(S, "crop", {a: (len(V[a]), round(V[a].mean(), 3)) for a in G3}, test(V))
fig.tight_layout(pad=0.3); paper(fig, f"pooled_{S}")

# What a score looks like: object crops (magenta = stopped object's mask), false stops (top) and correct stops (bottom) by score,
# with the labels SigLIP ranks above the goal on the crop
EXF = [("742", "couch", "hm3d_raw1000"), ("645", "couch", "hm3d_rec_raw1000"), ("160", "couch", "hm3d_rec_raw1000"), ("166", "chair", "hm3d_rec_raw1000"), ("888", "tv", "hm3d_raw1000"), ("563", "bed", "hm3d_rec_raw1000"), ("448", "bed", "")]
EXR = [("142", "couch", ""), ("184", "bed", ""), ("126", "couch", ""), ("216", "bed", ""), ("365", "couch", ""), ("691", "potted plant", ""), ("842", "tv", "")]
MI = {(r["run"], r["episode"], r["kind"]): r for r in csv.DictReader(open(D + "masks/index.tsv"), delimiter="\t")}
def pick(ep, goal, run, kind):
    c = [r for r in T if r["episode"] == ep and r["goal"] == goal and run in ("", r["run"]) and r["kind"] == kind and (kind == "ref" or r["arm"] == "raw")]; assert len(c) == 1, (ep, kind, len(c)); return c[0]
fig, ax = plt.subplots(2, 7, figsize=(19, 6.8))
for i, (ex, kind, lab) in enumerate(((EXF, "item", "false stops"), (EXR, "ref", "correct stops"))):
    for k, (ep, goal, run) in enumerate(ex):
        r = pick(ep, goal, run, kind); m = MI[(r["run"], r["episode"], r["kind"])]; x0, y0, x1, y1 = map(int, r["crop_xyxy"].split())
        mk = plt.imread(m["mask_path"]); mk = ((mk[..., 0] if mk.ndim == 3 else mk) > 0)[y0:y1, x0:x1]; a = ax[i, k]
        im = np.asarray(Image.open(fm.box_frame(m)).convert("RGB").resize(Image.open(m["decision_frame"]).size))[y0:y1, x0:x1]; h, w_ = mk.shape; n = max(h, w_); oy, ox = (n - h) // 2, (n - w_) // 2   # letterbox onto a square
        sq = np.full((n, n, 3), 255, im.dtype); sq[oy:oy + h, ox:ox + w_] = im[..., :3]; ms = np.zeros((n, n), bool); ms[oy:oy + h, ox:ox + w_] = mk
        a.imshow(sq); a.contour(ms, [0.5], colors="magenta", linewidths=1.2); a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
        a.set_title(f'goal "{r["goal"]}"   score {float(r[S]):.2f}', fontsize=10, color="#c0392b" if kind == "item" else "#333", weight="bold")
        ab = [w for w in r["above"].split(", ") if w]
        a.set_xlabel(f"{x1 - x0}x{y1 - y0} px crop\nabove the goal: " + (", ".join(ab[:3]) or "nothing (goal is the top label)"), fontsize=8)
    ax[i, 0].set_ylabel(lab, fontsize=12, color="#c0392b" if kind == "item" else "#333", weight="bold")
fig.suptitle(f"{YL[2]} on the object crop: examples (magenta = object the agent stopped at; " + YL[0].split(chr(10))[1] + ")", fontsize=12)
fig.tight_layout(); fig.savefig(FIG + f"{S}_examples.png", dpi=130)

# Matched episodes: baseline false stops split by what the verifier arm did in the same episode; grey = correct stops (reference)
FSV = {(r["run"], r["episode"]) for r in csv.DictReader(open(D + "items.tsv"), delimiter="\t") if r["kind"] == "item"}
GATE = {pl: g for pl, (_, g) in fs.PL.items()}
K = ("caught", "missed", "ref"); KC = {"caught": C["raw"], "missed": C["gate"], "ref": "#1b8a4b"}
KN = {"caught": "caught", "missed": "not caught", "ref": "correct\nstops"}
def group(r):
    if r["kind"] == "ref": return "ref"
    if r["arm"] == "raw": return "missed" if (GATE[r["planner"]], r["episode"]) in FSV else "caught"
def caught_panel(ax, pls, name):   # caught / missed / correct stops of the planners pls, marker = planner
    V = {k: np.array([float(r[S]) for r in T if r["planner"] in pls and group(r) == k]) for k in K}
    for i, k in enumerate(K):
        ax.violinplot(V[k], [i], widths=0.7, showextrema=False)["bodies"][0].set(facecolor=KC[k], alpha=0.18, edgecolor="none")
        for pl in pls:
            v = np.array([float(r[S]) for r in T if r["planner"] == pl and group(r) == k])
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=7, marker=MK[pl], color=KC[k], edgecolor="white", linewidth=0.3, zorder=3)
        ax.hlines(V[k].mean(), i - 0.28, i + 0.28, color=KC[k], ls="--", lw=1.0, zorder=4)
    ax.axvline(1.5, color="#bbb", lw=0.8, ls=":")
    t = test({"raw": V["caught"], "gate": V["missed"]})
    ax.set(xticks=range(3), xticklabels=[KN[k] for k in K], xlim=(-0.5, 2.5), ylim=YL[1], title=name)
    print("caught", name, {k: len(V[k]) for k in K}, t)
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.1), sharey=True); grid(*axs)
for ax, pl in zip(axs, PN): caught_panel(ax, [pl], PN[pl])
axs[0].set(ylabel=YS)
fig.tight_layout(pad=0.3); paper(fig, f"caught_{S}")
fig, ax = plt.subplots(figsize=(3.4, 2.3)); grid(ax); caught_panel(ax, list(PN), ""); ax.set(ylabel=YS)
ax.legend(handles=[plt.Line2D([], [], ls="", marker=MK[p], color="black", ms=3, label=n) for p, n in PN.items()], frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
fig.tight_layout(pad=0.3); paper(fig, f"caught_pooled_{S}")

# Examples (double column), as the judges saw them, with mean rating and score; ids = llm_judge/img ids, chosen by eye.
# fp_examples: verifier false stops rated not severe; fp_caught_examples: severe baseline false stops in episodes where the
# verifier arm did not stop falsely
SS = {(r["run"], r["episode"]): float(r[S]) for r in rows("siglip/scores.tsv")}; QI = {r["id"]: r for r in Q}
CONF = {(r["run"], r["episode"]): float(r["p"]) for r in csv.DictReader(open(fs.ROOT + "/outputs/fp_severity/brier/calls.tsv"), delimiter="\t")}   # planner's own confidence at the stop (fp_brier)
EYE = {(r["run"], r["episode"]): r["label"] for r in fs.rows(fs.LEDGER)}   # why Habitat's FP is one, by eye (labels/README.md)
WHY = {"S": "unannotated goal", "FS-perc": "wrong object", "FS-nav": "> 1 m from goal"}
def examples(ids, ok, name, scores=True):
    fig, axs = plt.subplots(2, 4, figsize=(7.16, 3.8))
    for ax, i in zip(axs.flat, ids):
        r = QI[str(i)]; assert ok(r), i
        ax.imshow(Image.open(D + f"llm_judge/img/{i}.jpg")); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(f"{r['goal']} ({PN[fs.RUNS[r['run']][1]]})\n{WHY[EYE[(r['run'], r['episode'])]]}", loc="center")
        ax.set_xlabel(f"LLM {float(r['mean']):.1f},  SigLIP {SS[(r['run'], r['episode'])]:.2f}" if scores else
                      f"planner confidence {CONF[(r['run'], r['episode'])]:.2f}", labelpad=2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.91, bottom=0.06, wspace=0.03, hspace=0.42); paper(fig, name)
# first 2: goal present but unannotated (eye S); 3rd: real goal accepted, STOP > 1 m (eye FS-nav);
# rest: stopped at a non-goal object (eye FS-perc), rising severity
examples((18176, 70753, 51800, 10529, 40216, 22048, 41999, 29483), lambda r: arm(r) == "gate", "fp_examples")
caught = lambda r: arm(r) == "raw" and (GATE[fs.RUNS[r["run"]][1]], r["episode"]) not in FSV
examples((48050, 25433, 41728, 48796, 58585, 91784, 23135, 70476), caught, "fp_caught_examples", scores=False)
