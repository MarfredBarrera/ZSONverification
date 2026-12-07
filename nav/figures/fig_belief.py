"""Paper figures: the approach's Dirichlet belief over JEV's names (nav.approach.decide.Belief), single column.

  belief_update     a stack of the counted views -> alpha <- alpha + p_v -> Dir(alpha) on the simplex (top name,
                    runner-up, other: merging names of a Dirichlet gives a Dirichlet with summed alphas)
  belief_threshold  x = theta_1st / (theta_1st + theta_2nd) ~ Beta(alpha_1st, alpha_2nd); P_cons = P(x > 1/2) is the
                    shaded area, against tau_beta, at the first view, the last view below it and the first above it

    sam3d-env sam3d python -m nav.figures.fig_belief [approach dir] [--out outputs/figures/belief]
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import beta, dirichlet
from scipy.ndimage import binary_dilation

from nav.approach import decide as D

P = D.DEFAULTS
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})   # Times, as the RSS template
# epi835 (goal bed, bed vs couch): its belief crosses P_STAR at the 3rd view (0.61, 0.73, 0.85, 0.93), so (b) reads
# red, red, green; the running example epi779 crosses at the 2nd view
APPROACH = "planners/ApexNav/videos/hm3d_split1000/gate/epi835/verification/approach/epi835_c1_s39"
GOAL_C, OTHER_C, REST_C, PASS, FAIL = "#7fa6ea", "0.6", "0.85", "#1b8a4b", "#c0392b"


def replay(adir):
    """(goal, [(frame, alpha over the options, P_cons, from the history)] per counted view up to the commit,
    options, commit event)."""
    rows = [json.loads(l) for l in open(adir / "approach.jsonl")]
    commit = next(e for e in rows if e.get("event") == "commit")
    goal = json.loads(open(adir.parents[2] / "episodes.jsonl").readline())["target_label"]
    counted, out = [], []
    for e in rows:
        fr = e.get("frame")
        if fr is None or not D.usable(fr):
            continue
        counted, changed = D.admit(fr, counted, P)
        if not changed:
            continue
        b = D.build_belief(counted, goal)
        out.append((fr, b.alpha.copy(), D.p_consistent(b), e.get("event") == "seed"))
        if fr["step"] != 0 and e.get("event") != "seed" and len(counted) >= P["N_MIN"] and D.sure(b, P):
            break
    assert [v[0]["step"] for v in out] == commit["views"][:len(out)], (commit["views"], [v[0]["step"] for v in out])
    return goal, out, b.options, commit


def simplex(ax, a3, colors, names):
    """The Dirichlet over (top name, runner-up, rest) on the simplex, as density contours; corners in the names' colours."""
    V = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]])
    n = 80
    i, j = np.mgrid[0:n + 1, 0:n + 1]
    keep = i + j <= n
    t = np.clip(np.stack([i[keep], j[keep], n - i[keep] - j[keep]], -1) / n, 1e-3, None)
    t /= t.sum(1, keepdims=True)
    d = dirichlet.pdf(t.T, a3)
    top = np.percentile(d, 99) ** 0.5
    xy = t @ V
    ax.tricontourf(xy[:, 0], xy[:, 1], np.clip(d, 0, top ** 2) ** 0.5, levels=8, cmap="Purples", vmin=-0.3 * top)
    ax.add_patch(plt.Polygon(V, fill=False, ec="k", lw=0.6))
    ax.scatter(V[:, 0], V[:, 1], s=14, c=list(colors), edgecolors="k", linewidths=0.4, zorder=5, clip_on=False)
    for v, nm, va in ((V[0], names[0], "top"), (V[1], names[1], "top"), (V[2], "other", "bottom")):
        ax.text(v[0], v[1] + (-0.07 if va == "top" else 0.06), nm, fontsize=8, ha="center", va=va)
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.12, 0.95)
    ax.set_aspect("equal")
    ax.axis("off")


def beta_panel(ax, a1, a2, p, names, label=None):
    """P_cons as an area: the density of the top name's share x = theta_1st / (theta_1st + theta_2nd) ~ Beta(a1, a2),
    shaded right of the tie x = 1/2; the shaded area is P_cons (green once >= P_STAR)."""
    x = np.linspace(0.001, 0.999, 500)
    d = beta.pdf(x, a1, a2)
    top = 3.0
    c = PASS if p >= P["P_STAR"] else FAIL
    ax.fill_between(x, 0, np.minimum(d, top), where=x >= 0.5, color=c, alpha=0.35, lw=0)
    ax.plot(x, np.minimum(d, top), c="k", lw=0.7)
    ax.axvline(0.5, c="k", lw=0.6, ls=(0, (2, 1.5)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, top)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1], [names[1], "0.5", names[0]], fontsize=5)
    ax.tick_params(length=2, pad=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)
    if label:
        ax.set_title(label, fontsize=6, pad=2)


def figure(W, H):
    """A figure, an axes factory in inches from the top-left corner, and a blank full-figure canvas (inches)."""
    fig = plt.figure(figsize=(W, H))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    canvas = axes(0, 0, W, H)
    canvas.set_xlim(0, W)
    canvas.set_ylim(H, 0)
    canvas.axis("off")
    return fig, axes, canvas


def arrow(canvas, x0, x1, y):
    canvas.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k", mutation_scale=7))


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600)   # images in the PDF are rasterised at this dpi
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(out)


def fullres(adir, step, small):
    """The episode's full-resolution RGB of an approach frame (the approach saves 320x240 copies): a history view
    (step < 0) is the recorded frame of its bank step, an approach view the request step + step. Checked against the
    small copy."""
    if step < 0:
        rec = next(json.loads(l)["bank_step"] for l in open(adir / "approach.jsonl")
                   if json.loads(l).get("event") == "seed" and json.loads(l)["step"] == step)
    else:
        rec = int(adir.name.rsplit("_s", 1)[1]) + step
    f = next(adir.parents[2].glob(f"records/*/*/rgb/{rec:06d}.jpg"))
    img = np.asarray(Image.open(f).convert("RGB")).copy()
    ref = np.asarray(Image.open(small).convert("RGB"), float)
    diff = np.abs(np.asarray(Image.fromarray(img).resize(ref.shape[1::-1], Image.BILINEAR), float) - ref).mean()
    assert diff < 10, (f, diff)
    return img


def update(adir, views, names, colors, alpha, out):
    """The belief update: a stack of the views (first at the back, last in front) -> alpha += p_v -> Dir(alpha)."""
    W, H = 3.4, 1.15
    fig, axes, canvas = figure(W, H)
    step = 0.12
    for fr, off in ((views[0][0], 2 * step), (views[-2][0], step), (views[-1][0], 0.0)):   # back to front
        f = next(adir.glob(f"frames/f{fr['step']:03d}_a*.jpg"))
        img = fullres(adir, fr["step"], f)
        m = np.asarray(Image.open(str(f)[:-4] + "_mask.png").convert("L").resize(img.shape[1::-1], Image.NEAREST)) > 0
        img[binary_dilation(m, iterations=3) & ~m] = (255, 230, 0)
        ax = axes(0.08 + off, 0.3 - off, 0.8, 0.6)
        ax.imshow(img, aspect="auto", interpolation="none")   # embedded at native resolution
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
    arrow(canvas, 1.25, 1.95, 0.57)
    canvas.text(1.6, 0.5, "$\\alpha \\leftarrow \\alpha + p_v$", fontsize=8.5, ha="center")
    canvas.text(1.6, 0.7, "Dir($\\alpha$)", fontsize=8.5, ha="center")
    simplex(axes(2.1, 0.06, 0.95, 0.95), alpha, colors, names)
    save(fig, out)


def threshold(views, lead, run, names, out):
    """The threshold: x = theta_1st / (theta_1st + theta_2nd) ~ Beta(alpha_1st, alpha_2nd), P_cons = P(x > 1/2), at
    the first view, the last view below tau_beta and the first view at or above it."""
    ps = [v[2] for v in views]
    cross = next(k for k, q in enumerate(ps) if q >= P["P_STAR"])
    assert cross >= 2, f"the belief crosses P_STAR at view {cross + 1}: no red-red-green sequence"
    W, H = 3.4, 1.2
    fig, axes, canvas = figure(W, H)
    pw, gap = 0.78, 0.36
    x0 = (W - 3 * pw - 2 * gap) / 2
    for j, k in enumerate((0, cross - 1, cross)):
        al, p = views[k][1], views[k][2]
        bp = axes(x0 + j * (pw + gap), 0.3, pw, 0.6)
        beta_panel(bp, al[lead], al[run], p, names)
        g = axes(x0 + j * (pw + gap), 0.16, pw, 0.06)   # the shaded area against the threshold
        g.barh(0, 1, color="0.92", height=1)
        g.barh(0, p, color=PASS if p >= P["P_STAR"] else FAIL, alpha=0.6, height=1)
        g.plot([P["P_STAR"]] * 2, [-0.9, 0.9], c="k", lw=1.0, clip_on=False)
        g.text(P["P_STAR"], 1.0, "$\\tau_\\beta$", fontsize=6.5, ha="center", va="bottom")
        g.set_xlim(0, 1)
        g.set_ylim(-0.5, 0.5)
        g.axis("off")
        if j == 1:
            bp.set_xlabel(f"$\\theta_{{\\rm {names[0]}}} / (\\theta_{{\\rm {names[0]}}} + \\theta_{{\\rm {names[1]}}})$",
                          fontsize=6, labelpad=1)
        if j < 2:   # more views: a small frame stack over an arrow
            cx = x0 + j * (pw + gap) + pw + gap / 2
            for q in range(3):
                canvas.add_patch(plt.Rectangle((cx - 0.1 + 0.03 * q, 0.48 - 0.03 * q), 0.14, 0.1, fc="white",
                                               ec="k", lw=0.5))
            arrow(canvas, cx - 0.13, cx + 0.13, 0.66)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adir", type=Path, nargs="?", default=Path(APPROACH))
    ap.add_argument("--out", type=Path, default=Path("outputs/figures/belief"))
    a = ap.parse_args()
    goal, views, options, _ = replay(a.adir)
    lead, run = np.argsort(views[-1][1])[::-1][:2]
    names = [options[lead], options[run]]

    def agg(v):
        return np.array([v[lead], v[run], v.sum() - v[lead] - v[run]])

    colors = [GOAL_C if names[0] == goal else OTHER_C, GOAL_C if names[1] == goal else OTHER_C, REST_C]
    update(a.adir, views, names, colors, agg(views[-1][1]), a.out / "belief_update.pdf")
    threshold(views, lead, run, names, a.out / "belief_threshold.pdf")


if __name__ == "__main__":
    main()
