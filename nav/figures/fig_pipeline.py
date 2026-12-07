"""Paper figure: the verification pipeline as a whole, double column.

  base planner -> target -> observational uncertainty u -> u < tau_u ? yes: current view / no: active approach
  (view-aware MPPI <-> Dirichlet belief until P_cons >= tau_beta) -> SAM3 verdict -> accept: last-mile A* -> stop,
  reject: base planner resumes exploration

    sam3d-env sam3d python -m nav.figures.fig_pipeline
"""
from pathlib import Path

import matplotlib.pyplot as plt

from nav.figures.fig_mppi import MPPI_C, UNC, YES, arrow, box

OUT = Path("outputs/figures/pipeline")


def path(ax, pts, label=None, at=None, **kw):
    """Polyline through pts with an arrowhead on the last segment; label at (x, y) = at."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, c="k", lw=0.8, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1])
    if label:
        ax.text(*at, label, fontsize=6, **kw)


def main():
    W, H = 7.0, 1.45
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    m = 0.82                                                            # the main row's center line

    box(ax, 0.02, m - 0.27, 0.92, 0.54, "Base ZSON planner\nexplore, detect,\npropose target", ec="0.45", fc="0.95")
    path(ax, [(0.94, m), (1.16, m)])
    box(ax, 1.16, m - 0.27, 1.36, 0.54, "", ec=UNC, fc="#f3eefa")
    ax.text(1.84, m + 0.14, "Observational uncertainty", fontsize=6.5, weight="bold", color=UNC, ha="center",
            va="center")
    ax.text(1.84, m - 0.1, "best view $\\rightarrow$ JEV $p$\n$u = \\frac{1}{2}(F_H(H) + F_C(C))$", fontsize=6,
            ha="center", va="center")
    path(ax, [(2.52, m), (2.70, m)])
    box(ax, 2.70, m - 0.18, 0.56, 0.36, "$u < \\tau_u$ ?")

    # yes: decide on the current view
    path(ax, [(2.98, m + 0.18), (2.98, 1.30), (5.76, 1.30), (5.76, m + 0.27)],
         "yes: current view suffices", (3.08, 1.33), va="bottom")
    # no: active approach, the MPPI / belief loop
    box(ax, 3.40, 0.17, 1.98, 0.58, "", ec=MPPI_C, fc="#f7f9fe")
    ax.text(4.39, 0.66, "Active approach", fontsize=6.5, weight="bold", color=MPPI_C, ha="center", va="center")
    path(ax, [(2.98, m - 0.18), (2.98, 0.37), (3.48, 0.37)], "no", (3.03, 0.47), va="center")
    box(ax, 3.48, 0.23, 0.86, 0.36, "View-aware\nMPPI", ec=MPPI_C, fc="#eaf1fc")
    box(ax, 4.46, 0.23, 0.84, 0.36, "Dirichlet belief\n$P_{cons}$", ec=UNC, fc="#f3eefa")
    path(ax, [(4.34, 0.49), (4.46, 0.49)])
    path(ax, [(4.46, 0.30), (4.34, 0.30)])
    path(ax, [(5.30, 0.41), (5.76, 0.41), (5.76, m - 0.27)],
         "$P_{cons} \\geq \\tau_\\beta$", (5.36, 0.45), va="bottom")

    box(ax, 5.46, m - 0.27, 0.60, 0.54, "SAM3\nverdict\n(fused views)", ec=YES, fc="#e8f5ec")
    path(ax, [(6.06, m), (6.36, m)], "accept", (6.21, m + 0.04), ha="center", va="bottom")
    box(ax, 6.36, m - 0.27, 0.62, 0.54, "Last-mile A*\n(clearance)\n$\\rightarrow$ stop")
    # reject: back to the base planner
    path(ax, [(5.96, m - 0.27), (5.96, 0.06), (0.48, 0.06), (0.48, m - 0.27)],
         "reject: resume exploration", (2.0, 0.09), va="bottom")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "pipeline.pdf")
    fig.savefig(OUT / "pipeline.png", dpi=300)
    print(OUT / "pipeline.pdf")


if __name__ == "__main__":
    main()
