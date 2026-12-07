"""Paper figure (double column): baseline false stops (left) and the first verification decision (selector jev_sam3)
of the verifier arm in the same episode (right): yes / no / uncertain.

Left: severe raw ApexNav / VLFM false stops as the LLM judges saw them, with the planner's own confidence at the stop
(fp_brier), one column per planner; the tiles outlined in an outcome's colour are the episodes of the verifier rows they
point to (the yes row's episode is not in the grid).
Right: the block diagram is the column header; each row is one request of the gate run flowing through it: RGB with the
request mask -> JEV's top names -> the uncertainty score s = (pct_H + pct_c) / 2 of the frozen JEV gate against tau ->
the outcome (SAM3's label decides yes / no when s < tau). Goal = the episode's object category; target = the detected
object under investigation (the goal object or not).

    sam3d-env sam3d python -m nav.figures.fig_gate [--run hm3d_split1000] [--out fig.pdf]
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Bbox
from PIL import Image
from scipy.ndimage import binary_dilation

from perception import jev as J

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})   # Times, as the RSS template
# (outcome, run index, cluster id, step, llm_judge image id of the raw false stop in the grid or None), eye-checked. All
# three episodes are raw ApexNav false stops (hm3d_raw1000; every raw false stop of either planner is a wrong object, so
# a yes on it would be a gate error): epi888 mirror for tv (the gate rejects that mirror, then accepts the real tv shown
# here; not in the grid), epi50 dining chair for bed, epi779 armchair for couch (no / uncertain: the gate's view is of
# the stopped-at object)
EXAMPLES = [("yes", 888, 19, 145, None), ("no", 50, 2, 69, 48917), ("uncertain", 779, 4, 77, 71453)]
# severe raw false stops (llm_judge ids), one column per planner, one row per example: VLFM washing machine for toilet,
# stair railing for bed, ottoman for bed; ApexNav chair for toilet, dining chair for bed, armchair for couch
GRID = {"VLFM": [60216, 35109, 51042], "ApexNav": [46821, 48917, 71453]}
PLANNER = {"hm3d_raw1000": "ApexNav", "hm3d_rec_raw1000": "VLFM"}
RAW = "hm3d_raw1000"
COLOR = {"yes": "#1b8a4b", "no": "#c0392b", "uncertain": "#7b4fb3"}
FILL = {"yes": "#e8f5ec", "no": "#fbeae8", "uncertain": "#f3eefa"}
STATUS = {"yes": "correct", "no": "wrong", "uncertain": "insufficient"}
LABEL = {"yes": "accept", "no": "reject", "uncertain": "uncertain"}   # the decision box text
H_C, C_C, GOAL_C, LOOK_C = "#c9b6e4", "#7b4fb3", "#b9cff5", "#f6d5b3"
FS = 7   # font size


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


def arrow(fig, x0, x1, y, color="k"):
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8,
                                   lw=0.8, color=color))


def image(ax, img, title):
    ax.imshow(img, aspect="auto", interpolation="none")   # embedded at native resolution
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=FS, pad=4, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="hm3d_split1000")
    ap.add_argument("--out", type=Path, default=Path("outputs/figures/gate/fp_gate_decision.pdf"))
    a = ap.parse_args()
    judged = {r["id"]: r for r in csv.DictReader(open("outputs/fp_severity/llm_judge/scores.tsv"), delimiter="\t")}
    conf = {(r["run"], r["episode"]): float(r["p"]) for r in csv.DictReader(open("outputs/fp_severity/brier/calls.tsv"),
                                                                             delimiter="\t")}

    n = len(EXAMPLES)
    W, HDR, ROW, LEG = 7.16, 0.3, 1.25, 0.18   # double column, inches
    H = HDR + n * ROW + LEG
    fig = plt.figure(figsize=(W, H))

    def axes(x, y, w, h):   # inches from the top-left corner
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    tw, tg, lab = 1.0, 0.06, 0.17   # baseline tile width (640x480 frames), gap, planner label band
    th, trow = 0.75 * tw, (n * ROW - lab) / len(GRID["VLFM"])
    x0 = 0.02 + 2 * tw + tg + 0.3   # verifier side (panel b) starts after a gap
    h = 0.95   # verifier view height
    widths = (4 / 3 * h, 1.05, 1.05, 0.8)   # view, JEV scores, uncertainty, decision
    gap = (W - 0.02 - x0 - sum(widths)) / (len(widths) - 1)   # equal gaps, so the header arrows are the same length
    cols = [(x0 + sum(widths[:i]) + i * gap, w) for i, w in enumerate(widths)]
    hdr = axes(0, 0, W, HDR)
    hdr.axis("off")
    box(hdr, 0.02 / W, 0.15, (2 * tw + tg) / W, 0.7, "baseline false positives", fontsize=FS + 0.5, weight="bold")
    for (x, w), t in zip(cols, ["RGB", "JEV scores", "uncertainty", "decision"]):
        box(hdr, x / W, 0.15, w / W, 0.7, t, fontsize=FS + 0.5, weight="bold")
    for (x, w), (x1, _) in zip(cols[:-1], cols[1:]):
        arrow(fig, (x + w + 0.02) / W, (x1 - 0.02) / W, 1 - HDR / 2 / H)
    # baseline false stops as the LLM judges saw them (magenta = stopped-at object), the planner's confidence below
    tiles = {}   # llm_judge id -> (axes, (run, episode), (x, top y) of the tile's right edge, inches)
    for c, (pl, ids) in enumerate(GRID.items()):
        x = 0.02 + c * (tw + tg)
        fig.text((x + tw / 2) / W, 1 - (HDR + 0.1) / H, pl, fontsize=FS + 0.5, weight="bold", ha="center", va="center")
        for i, jid in enumerate(ids):
            r = judged[str(jid)]
            assert r["arm"] == "raw" and r["kind"] == "item" and PLANNER[r["run"]] == pl, jid
            y = HDR + lab + i * trow + (trow - th) / 2
            ax = axes(x, y, tw, th)
            image(ax, Image.open(f"outputs/fp_severity/llm_judge/img/{jid}.jpg"), f"goal: {r['goal']}")
            ax.set_xlabel(f"{pl} confidence: {conf[(r['run'], r['episode'])]:.2f}", fontsize=FS - 0.5, labelpad=4)
            tiles[jid] = ax, (r["run"], int(r["episode"])), (x + tw, y)
    s = h / 0.62   # uncertainty bars scale with the row
    for k, (outcome, *key, jid) in enumerate(EXAMPLES):
        e, d = request(a.run, *key)
        assert e["status"] == STATUS[outcome], (outcome, e["status"])
        g, color, goal = e["verdict"]["gate"], COLOR[outcome], e["target"]
        looks = J.APPROACH_LOOKALIKES[goal]   # the gate's look-alike sets (jev_gate_hm3d.json)
        y = HDR + lab + k * trow + (trow - h) / 2   # beside grid row k, so the panels' rows align
        # view: frame with the target mask
        img = np.asarray(Image.open(d + "/input.jpg").convert("RGB")).copy()
        m = np.asarray(Image.open(d + "/mask.png").convert("L").resize(img.shape[1::-1])) > 0
        img[binary_dilation(m, iterations=3) & ~m] = (255, 230, 0)
        view = axes(cols[0][0], y, cols[0][1], h)
        image(view, img, f"goal: {goal}")
        for sp in view.spines.values():
            sp.set(color=color, linewidth=1.5)
        if jid is not None:   # the episode's tile in the grid (row k): outlined in the outcome's colour, arrow to this row
            ax, ep, (xt, yt) = tiles[jid]
            assert ep == (RAW, key[0]) and GRID["ApexNav"].index(jid) == k, jid
            for sp in ax.spines.values():
                sp.set(color=color, linewidth=1.5)
            arrow(fig, (xt + 0.03) / W, (cols[0][0] - 0.03) / W, 1 - (yt + th / 2) / H, color=color)
        # JEV scores: the top 2 named options, "...", "something else"
        ax = axes(cols[1][0], y, cols[1][1], h)
        other = "something else"
        named = [kv for kv in sorted(g["probabilities"].items(), key=lambda kv: -kv[1]) if kv[0] != other][:2]
        rows = (named + [("...", None), (other, g["probabilities"][other])])[::-1]
        for i, (nm, p) in enumerate(rows):
            if p is not None:
                ax.barh(i, p, height=0.8, color=GOAL_C if nm == goal else LOOK_C if nm in looks else "0.85")
            ax.text(0.03, i, "..." if p is None else f"{nm} {p:.2f}", va="center", fontsize=FS,
                    weight="bold" if nm == goal else "normal")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, 1)
        ax.axis("off")
        # uncertainty: entropy and contention percentiles, their mean s against tau
        bw = cols[2][1] - 0.33
        for j, (pct, c, sym) in enumerate(((g["pct_entropy"], H_C, "$H$"), (g["pct_contention"], C_C, "$C$"))):
            r = axes(cols[2][0] + 0.1, y + s * (0.04 + 0.17 * j), bw, s * 0.09)
            r.barh(0, 1, color="0.94", height=1)
            r.barh(0, pct, color=c, height=1)
            r.set_xlim(0, 1)
            r.set_ylim(-0.5, 0.5)
            r.axis("off")
            r.text(-0.04, 0, sym, fontsize=FS, va="center", ha="right")
            r.text(1.03, 0, f"{pct:.0%}", fontsize=FS - 0.5, va="center")
        r = axes(cols[2][0] + 0.1, y + s * 0.43, bw, s * 0.13)
        r.barh(0, 1, color="0.94", height=1)
        r.barh(0, g["pct_entropy"] / 2, color=H_C, height=1)
        r.barh(0, g["pct_contention"] / 2, left=g["pct_entropy"] / 2, color=C_C, height=1)
        r.plot([g["threshold"]] * 2, [-0.8, 0.8], c="k", lw=1.0, clip_on=False)
        r.set_xlim(0, 1)
        r.set_ylim(-0.5, 0.5)
        r.axis("off")
        r.text(-0.04, 0, "$u$", fontsize=FS, va="center", ha="right")
        r.text(g["threshold"], -0.85, "$\\tau_u$", ha="center", va="top", fontsize=FS)
        r.text(1.03, 0, ("≥" if g["score"] >= g["threshold"] else "<") + "$\\tau_u$", fontsize=FS, va="center",
               color=color, weight="bold")
        # decision
        ax = axes(cols[3][0], y, cols[3][1], h)
        ax.axis("off")
        box(ax, 0.0, 0.22, 1.0, 0.56, "", ec=color, fc=FILL[outcome])
        ax.text(0.5, 0.58 if outcome != "uncertain" else 0.5, LABEL[outcome], ha="center", va="center", fontsize=FS + 1.5,
                color=color, weight="bold", transform=ax.transAxes)
        if outcome != "uncertain":
            ax.text(0.5, 0.4, f"SAM3: {e['verdict']['label']}", ha="center", va="center", fontsize=FS + 0.5,
                    color=color, transform=ax.transAxes)
    # legend: the JEV bars' colours
    for x, c, t in ((cols[1][0], GOAL_C, "goal"), (cols[1][0] + 0.35, LOOK_C, "look-alike")):
        fig.text(x / W, 0.02 / H, "■", color=c, fontsize=FS + 1, va="bottom")
        fig.text((x + 0.12) / W, 0.03 / H, t, fontsize=FS, va="bottom")
    # two panels that tile the figure (LaTeX subfigures, rows aligned): (a) baseline grid, (b) the arrows + the gate. In
    # LaTeX, (b)'s arrows overhang its subfigure box to the left, so each subcaption centres on its panel's content
    a.out.parent.mkdir(parents=True, exist_ok=True)
    xa = 0.04 + 2 * tw + tg
    for name, x_0, x_1 in (("baseline", 0, xa), ("gate", xa, W)):
        out = a.out.with_name(f"{a.out.stem}_{name}.pdf")
        fig.savefig(out, dpi=600, bbox_inches=Bbox([[x_0, 0], [x_1, H]]))   # images rasterised at this dpi
        print(out)
    print(f"LaTeX widths: (a) {xa / W:.4f}\\textwidth, (b) box {(W - x0 + 0.02) / W:.4f}\\textwidth, "
          f"(b) image {(W - xa) / (W - x0 + 0.02):.4f}\\linewidth (of its box)")


if __name__ == "__main__":
    main()
