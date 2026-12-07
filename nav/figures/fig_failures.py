"""Paper figure (one bar per failure mode): failure modes of the ApexNav baseline (ApexNav-style bins, automatic labels, % of the 1000 HM3D episodes),
from nav.eval.apexnav_style's summary -> outputs/figures/failures/failures.{pdf,png}.
  sam3d-env sam3d python -m nav.figures.fig_failures"""
import csv, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SRC = ROOT + "/outputs/apexnav_online/apexnav_style_auto/summary.tsv"; OUT = ROOT + "/outputs/figures/failures/"
BINS = [("FP", "False positive", "#c0392b"), ("No frontier", "No frontier", "#2a6fdb"), ("Step out", "Out of Steps", "#7b4fb3"),
        ("Stucking", "Stuck", "#1b8a4b"), ("Other", "Other", "#a6a6a6")]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix", "font.family": "STIXGeneral",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})   # as fp_plot
R = {r["planner"]: r for r in csv.DictReader(open(SRC), delimiter="\t") if r["arm"] == "baseline"}
fig, ax = plt.subplots(figsize=(3.4, 2.0))
x = np.arange(len(BINS)); v = np.array([float(R["ApexNav"][b]) for b, _, _ in BINS])
ax.bar(x, v, 0.6, color=[c for _, _, c in BINS])
for k, d in enumerate(v): ax.text(k, d + 0.2, f"{d:.1f}", ha="center", va="bottom", fontsize=6.5)
ax.set(xticks=x, ylim=(0, 1.12 * v.max()), yticks=range(0, 14, 3), ylabel="episode share (%)")
ax.set_xticklabels(["\n".join(n.rsplit(" ", 1)) for _, n, _ in BINS])
P = lambda c: Patch(facecolor=c, lw=0)
fig.legend([P(BINS[0][2]), tuple(P(c) for _, _, c in BINS[1:4]), P(BINS[4][2])], ["identification", "exploration", "other"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9)); os.makedirs(OUT, exist_ok=True)
fig.savefig(OUT + "failures.pdf", dpi=600); fig.savefig(OUT + "failures.png", dpi=300); print(OUT + "failures.pdf")
