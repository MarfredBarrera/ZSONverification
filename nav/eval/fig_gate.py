"""Paper figure: the first verification decision (selector jev_sam3) on one frame: yes / no / uncertain.

The block diagram is the column header; each row is one request of a run flowing through it: RGB with the request
mask -> JEV's top names -> the uncertainty score s = (pct_H + pct_c) / 2 of the frozen JEV gate against tau ->
the outcome (SAM3's label decides yes / no when s < tau). Goal = the episode's object category; target = the detected
object under investigation (the goal object or not).

    sam3d-env sam3d python -m nav.eval.fig_gate [--run hm3d_split1000] [--out fig.pdf]
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from scipy.ndimage import binary_dilation

from perception import jev as J

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})   # Times, as the RSS template
# (outcome, run index, cluster id, step), eye-checked. Running examples: raw ApexNav false-stops at the same object
# (hm3d_raw1000; epi50 dining chair for bed, epi779 armchair for couch, both rated obvious 5/5 in fp_llm_judge)
EXAMPLES = [("yes", 888, 19, 145), ("no", 50, 2, 69), ("uncertain", 779, 4, 77)]
COLOR = {"yes": "#1b8a4b", "no": "#c0392b", "uncertain": "#7b4fb3"}
FILL = {"yes": "#e8f5ec", "no": "#fbeae8", "uncertain": "#f3eefa"}
STATUS = {"yes": "correct", "no": "wrong", "uncertain": "insufficient"}
H_C, C_C, GOAL_C, LOOK_C = "#c9b6e4", "#7b4fb3", "#b9cff5", "#f6d5b3"


def request(run, run_index, cid, step):
    """(decision row, request folder) of one gate request of the run."""
    root = f"planners/ApexNav/videos/{run}/gate/epi{run_index}/verification"
    for line in open(f"{root}/decisions.jsonl"):
        e = json.loads(line)
        if e["cluster"]["id"] == cid and e["step"] == step and e.get("source") == "server":
            return e, glob.glob(f"{root}/epi{run_index}_*/c{cid}_s{step}")[0]
    raise KeyError((run_index, cid, step))


def box(ax, x, y, w, h, text, ec="k", fc="white", **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015", fc=fc, ec=ec, lw=0.8,
                                transform=ax.transAxes, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", transform=ax.transAxes, **kw)


def arrow(fig, x0, x1, y):
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7,
                                   lw=0.8, color="k"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="hm3d_split1000")
    ap.add_argument("--out", type=Path, default=Path("outputs/figures/gate/gate_decision.pdf"))
    a = ap.parse_args()

    n = len(EXAMPLES)
    W, HDR, ROW, LEG = 3.4, 0.26, 0.8, 0.16   # single column, inches
    H = HDR + n * ROW + LEG
    fig = plt.figure(figsize=(W, H))

    def axes(x, y, w, h):   # inches from the top-left corner
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    widths = (0.92, 0.80, 0.78, 0.52)   # view, JEV scores, uncertainty, decision
    gap = (W - 0.04 - sum(widths)) / (len(widths) - 1)   # equal gaps, so the header arrows are the same length
    cols = [(0.02 + sum(widths[:i]) + i * gap, w) for i, w in enumerate(widths)]
    hdr = axes(0, 0, W, HDR)
    hdr.axis("off")
    for (x, w), t in zip(cols, ["RGB", "JEV scores", "uncertainty", "decision"]):
        box(hdr, x / W, 0.15, w / W, 0.7, t, fontsize=6.5, weight="bold")
    for (x, w), (x1, _) in zip(cols[:-1], cols[1:]):
        arrow(fig, (x + w + 0.01) / W, (x1 - 0.01) / W, 1 - HDR / 2 / H)
    for k, (outcome, *key) in enumerate(EXAMPLES):
        e, d = request(a.run, *key)
        assert e["status"] == STATUS[outcome], (outcome, e["status"])
        g, color, goal = e["verdict"]["gate"], COLOR[outcome], e["target"]
        looks = J.APPROACH_LOOKALIKES[goal]   # the gate's words are "approach" (jev_gate_hm3d.json)
        y, h = HDR + k * ROW + 0.13, 0.62
        # view: frame with the target mask
        img = np.asarray(Image.open(d + "/input.jpg").convert("RGB")).copy()
        m = np.asarray(Image.open(d + "/mask.png").convert("L").resize(img.shape[1::-1])) > 0
        img[binary_dilation(m, iterations=3) & ~m] = (255, 230, 0)
        ax = axes(cols[0][0], y, cols[0][1], h)
        ax.imshow(img, aspect="auto", interpolation="none")   # embedded at native resolution
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"goal: {goal}", fontsize=6, pad=1.5, loc="left")
        # JEV scores: the top 2 named options, "...", "something else"
        ax = axes(cols[1][0], y, cols[1][1], h)
        other = "something else"
        named = [kv for kv in sorted(g["probabilities"].items(), key=lambda kv: -kv[1]) if kv[0] != other][:2]
        rows = (named + [("...", None), (other, g["probabilities"][other])])[::-1]
        for i, (nm, p) in enumerate(rows):
            if p is not None:
                ax.barh(i, p, height=0.8, color=GOAL_C if nm == goal else LOOK_C if nm in looks else "0.85")
            ax.text(0.03, i, "..." if p is None else f"{nm} {p:.2f}", va="center", fontsize=6,
                    weight="bold" if nm == goal else "normal")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, 1)
        ax.axis("off")
        # uncertainty: entropy and contention percentiles, their mean s against tau
        bw = cols[2][1] - 0.26
        for j, (pct, c, lab) in enumerate(((g["pct_entropy"], H_C, "$H$"), (g["pct_contention"], C_C, "$C$"))):
            r = axes(cols[2][0] + 0.1, y + 0.04 + 0.17 * j, bw, 0.09)
            r.barh(0, 1, color="0.94", height=1)
            r.barh(0, pct, color=c, height=1)
            r.set_xlim(0, 1)
            r.set_ylim(-0.5, 0.5)
            r.axis("off")
            r.text(-0.04, 0, lab, fontsize=6, va="center", ha="right")
            r.text(1.03, 0, f"{pct:.0%}", fontsize=5.5, va="center")
        r = axes(cols[2][0] + 0.1, y + 0.43, bw, 0.13)
        r.barh(0, 1, color="0.94", height=1)
        r.barh(0, g["pct_entropy"] / 2, color=H_C, height=1)
        r.barh(0, g["pct_contention"] / 2, left=g["pct_entropy"] / 2, color=C_C, height=1)
        r.plot([g["threshold"]] * 2, [-0.8, 0.8], c="k", lw=1.0, clip_on=False)
        r.set_xlim(0, 1)
        r.set_ylim(-0.5, 0.5)
        r.axis("off")
        r.text(-0.04, 0, "$U$", fontsize=6, va="center", ha="right")
        r.text(g["threshold"], -0.85, "$\\tau$", ha="center", va="top", fontsize=6)
        r.text(1.03, 0, ("≥" if g["score"] >= g["threshold"] else "<") + "$\\tau$", fontsize=6, va="center",
               color=color, weight="bold")
        # decision
        ax = axes(cols[3][0], y, cols[3][1], h)
        ax.axis("off")
        label = "approach" if outcome == "uncertain" else outcome
        box(ax, 0.0, 0.25, 1.0, 0.5, "", ec=color, fc=FILL[outcome])
        ax.text(0.5, 0.58 if outcome != "uncertain" else 0.5, label, ha="center", va="center", fontsize=6.5 if outcome == "uncertain" else 7, color=color,
                weight="bold", transform=ax.transAxes)
        if outcome != "uncertain":
            ax.text(0.5, 0.37, f"SAM3: {e['verdict']['label']}", ha="center", va="center", fontsize=5.5, color=color,
                    transform=ax.transAxes)
    # legend: the JEV bars' colours
    for x, c, t in ((cols[1][0], GOAL_C, "goal"), (cols[1][0] + 0.32, LOOK_C, "look-alike")):
        fig.text(x / W, 0.02 / H, "■", color=c, fontsize=7, va="bottom")
        fig.text((x + 0.1) / W, 0.03 / H, t, fontsize=6, va="bottom")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=600)   # images in the PDF are rasterised at this dpi
    fig.savefig(a.out.with_suffix(".png"), dpi=300)
    print(a.out)


if __name__ == "__main__":
    main()
