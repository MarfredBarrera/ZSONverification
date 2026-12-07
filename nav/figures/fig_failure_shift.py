"""Paper figure (ApexNav above VLFM): failure modes with and without ActID, in the style of fig_failures,
from nav.eval.apexnav_style's summary -> outputs/figures/failures/failure_shift.{pdf,png}.
  python -m nav.figures.fig_failure_shift"""
import csv, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SRC = ROOT + "/outputs/apexnav_online/apexnav_style_auto/summary.tsv"; OUT = ROOT + "/outputs/figures/failures/"
BINS = [("FP", "False positive"), ("No frontier", "No frontier"), ("Step out", "Out of Steps"), ("Stucking", "Stuck"), ("Other", "Other")]
GRAY, RED, PINK = "#b3b3b3", "#c0392b", "#e6a39b"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix", "font.family": "STIXGeneral",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

R = {(r["planner"], r["arm"]): r for r in csv.DictReader(open(SRC), delimiter="\t")}
ARMS = [("baseline", "baseline", [GRAY] * len(BINS)), ("+ verification", "ActID", [RED] + [PINK] * (len(BINS) - 1))]
fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.8), sharex=True)
x, w = np.arange(len(BINS)), 0.38
for ax, planner in zip(axes, ["ApexNav", "VLFM"]):
    for j, (arm, _, colors) in enumerate(ARMS):
        v = np.array([float(R[planner, arm][b]) for b, _ in BINS]); xs = x + (j - 0.5) * w
        ax.bar(xs, v, w, color=colors)
        for k, d in zip(xs, v): ax.text(k, d + 0.2, f"{d:.1f}", ha="center", va="bottom", fontsize=6)
    ax.set(ylim=(0, 15.5), yticks=range(0, 16, 5), ylabel="episodes (%)")
    ax.text(0.99, 0.95, planner, transform=ax.transAxes, ha="right", va="top", fontsize=8)
fig.legend([Patch(facecolor=GRAY, lw=0), (Patch(facecolor=RED, lw=0), Patch(facecolor=PINK, lw=0))], ["baseline", "ActID"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="upper center", ncol=2, frameon=False)
axes[1].set_xticks(x); axes[1].set_xticklabels(["\n".join(n.rsplit(" ", 1)) for _, n in BINS])
fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0, 0, 1, 0.93)); os.makedirs(OUT, exist_ok=True)
fig.savefig(OUT + "failure_shift.pdf", dpi=600); fig.savefig(OUT + "failure_shift.png", dpi=300); print(OUT + "failure_shift.pdf")
