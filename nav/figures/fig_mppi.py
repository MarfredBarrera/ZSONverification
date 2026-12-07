"""Paper figures for the approach phase (nav.approach.mppi.MppiV15 driven by the JEV belief), single column.

  loop       block diagram: view -> JEV scores -> Dirichlet belief -> P_cons >= tau_beta ? -> SAM3 fused yes / no,
             else MPPI -> action
  view_cost  the view cost from the camera: the target cloud projected into the image at a far, the best and a close
             pose on the line to the object (window, size, completeness), and the cost terms over the distance. J is
             MppiV15.view_cost itself (empty voxel map: no occlusion), the terms are recomputed and checked against it.

    sam3d-env sam3d python -m nav.figures.fig_mppi {loop,view_cost}
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from nav.approach import geom as G
from nav.approach import scene as S
from nav.approach.mppi import MppiV15, VoxelMap

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})   # Times, as the RSS template
# running example: epi779, the real couch (approached after the armchair was rejected)
APPROACH = "planners/ApexNav/videos/hm3d_split1000/gate/epi779/verification/approach/epi779_c6_s123"
OUT = Path("outputs/figures/mppi")
UNC, MPPI_C, YES = "#7b4fb3", "#2a6fdb", "#1b8a4b"


def box(ax, x, y, w, h, text, ec="k", fc="white", **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.5, **kw)


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="k", shrinkA=0, shrinkB=0))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=600)   # images in the PDF are rasterised at this dpi
    fig.savefig(OUT / f"{name}.png", dpi=300)
    print(OUT / f"{name}.pdf")


def loop():
    W, H = 3.4, 1.3
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    box(ax, 0.02, 0.78, 0.46, 0.42, "view")
    box(ax, 0.62, 0.78, 0.62, 0.42, "JEV\nscores $p_t$")
    box(ax, 1.40, 0.78, 1.98, 0.42, "", ec=UNC, fc="#f3eefa")
    ax.text(2.39, 1.09, "Dirichlet belief", fontsize=6.5, weight="bold", color=UNC, ha="center", va="center")
    ax.text(2.39, 0.90, "$\\alpha \\leftarrow \\alpha + p_t$,   $P_{cons} = P(\\theta_{1st} > \\theta_{2nd})$",
            fontsize=6, ha="center", va="center")
    arrow(ax, (0.48, 0.99), (0.62, 0.99))
    arrow(ax, (1.24, 0.99), (1.40, 0.99))
    box(ax, 1.62, 0.08, 0.74, 0.42, "$P_{cons} \\geq \\tau_\\beta$ ?")
    box(ax, 2.58, 0.08, 0.80, 0.42, "SAM3 fused\n→ yes / no", ec=YES, fc="#e8f5ec")
    box(ax, 0.02, 0.08, 1.36, 0.42, "MPPI view planner", ec=MPPI_C, fc="#eaf1fc")
    arrow(ax, (1.99, 0.78), (1.99, 0.50))
    arrow(ax, (2.36, 0.29), (2.58, 0.29))
    ax.text(2.47, 0.32, "yes", fontsize=6, ha="center", va="bottom")
    arrow(ax, (1.62, 0.29), (1.38, 0.29))
    ax.text(1.50, 0.32, "no", fontsize=6, ha="center", va="bottom")
    arrow(ax, (0.25, 0.50), (0.25, 0.78))
    ax.text(0.29, 0.64, "action", fontsize=6, va="center")
    save(fig, "mppi_loop")


def project(pts, cam_xz, yaw, floor_y):
    """Image coordinates (u, v in [0, 1] inside the frame), depth and in-front flag, as MppiV15.view_cost."""
    f = np.array([-math.sin(yaw), -math.cos(yaw)])
    r = np.array([math.cos(yaw), -math.sin(yaw)])
    d = pts[:, [0, 2]] - cam_xz
    zc, xc = d @ f, d @ r
    yc = pts[:, 1] - (floor_y + G.H_CAM)
    z = np.maximum(zc, 0.1)
    return (S.WIDTH / 2 + S.FOCAL * xc / z) / S.WIDTH, (S.HEIGHT / 2 - S.FOCAL * yc / z) / S.HEIGHT, z, zc > 0.1


def tukey(x, a):
    lo = 0.5 * (1 - np.cos(math.pi * np.clip(x, 0, a) / a))
    hi = 0.5 * (1 - np.cos(math.pi * np.clip(1 - x, 0, a) / a))
    return np.where((x < 0) | (x > 1), 0.0, np.minimum(lo, hi))


def view_cost():
    """Four views of the couch cloud, each isolating one term of J = sat(size) * completeness^KAPPA * centered:
    far (size), close (completeness), turned away (centeredness) and the best view on the line to the object. Beside
    each frame: the three factors and J. J is MppiV15.view_cost (empty voxel map: no occlusion); the factors are recomputed
    and checked against it."""
    import torch
    z = np.load(f"{APPROACH}/object_cloud.npz")
    cloud, floor_y = z["cloud"].astype(float), float(z["floor_y"])
    start = next(json.loads(l) for l in open(f"{APPROACH}/approach.jsonl") if json.loads(l).get("event") is None)
    _, idx = np.unique(np.floor(cloud / 0.05).astype(np.int64), axis=0, return_index=True)   # as model_points
    pts = cloud[idx]
    area = np.full(len(pts), 0.0025)
    center = G.ObjectModel(cloud, floor_y).center
    m = MppiV15()
    m.dev, m.vox = torch.device("cpu"), VoxelMap(center, floor_y)
    m._prepare(None, pts, area, center, np.zeros((m.vox.n, m.vox.n), bool))
    out = np.asarray(start["position"])[[0, 2]] - center
    out /= np.linalg.norm(out)

    def J_of(d, turn=0.0):
        cam = center + d * out
        return cam, G.bearing_yaw(cam, center) + math.radians(turn)

    def terms(cam, yaw):
        J = float(np.exp(-m.view_cost(np.array([[cam[0], cam[1], yaw]])))[0] - 1e-4)
        u, v, zz, front = project(pts, cam, yaw, floor_y)
        w = tukey(u, m.WIN) * tukey(v, m.WIN) * front
        comp = (area * w).sum() / area.sum()
        size = min((area * w * S.FOCAL ** 2 / zz ** 2).sum() / (S.WIDTH * S.HEIGHT), 1.0)
        off = abs(math.degrees(G.wrap(G.bearing_yaw(cam, center) - yaw)))
        cent = math.exp(-(max(off - 15.0, 0.0) / 10.0) ** 2)
        f = (size / (size + m.S0), comp ** m.KAPPA, cent)
        assert abs(f[0] * f[1] * f[2] - J) < 2e-3, (f, J)
        return f, J

    dists = np.linspace(0.6, 5.0, 89)
    best = float(dists[int(np.argmax([terms(*J_of(d))[1] for d in dists]))])
    views = [("size", J_of(4.5)), ("completeness", J_of(0.8)), ("centeredness", J_of(best, 27.0)), ("best", J_of(best))]

    X, Y = S.WIDTH, S.HEIGHT
    W, H = 3.4, 1.72
    fig = plt.figure(figsize=(W, H))
    fw, bw, mg = 0.82, 0.32, 0.12           # frame and bar-chart widths, margin for cut points (fraction of frame)
    fh = fw * Y / X
    cw = W / 2                              # cell width
    uu, vv = np.meshgrid(np.linspace(0, 1, 160), np.linspace(0, 1, 120))
    shade = 1 - 0.4 * (1 - tukey(uu, m.WIN) * tukey(vv, m.WIN))
    for k, (name, (cam, yaw)) in enumerate(views):
        bx = 0.3 + (k % 2) * cw             # bars on the left (labels left of them), then the frame
        x0 = bx + bw + 0.04 + mg * fw
        y0 = H - 0.14 - fh - (k // 2) * (fh + 0.24)
        hot = name == "best"
        # the frame, with room on the right for points that leave it
        ax = fig.add_axes([(x0 - mg * fw) / W, (y0 - mg * fh) / H, (1 + 2 * mg) * fw / W, (1 + 2 * mg) * fh / H])
        ax.set_xlim(-mg * X, (1 + mg) * X)
        ax.set_ylim((1 + mg) * Y, -mg * Y)
        ax.axis("off")
        ax.imshow(shade, cmap="gray", vmin=0, vmax=1, extent=[0, X, Y, 0], aspect="auto")
        ax.add_patch(plt.Rectangle((0, 0), X, Y, fill=False, ec=MPPI_C if hot else "k", lw=1.3 if hot else 0.6,
                                   zorder=3))
        u, v, _, front = project(pts, cam, yaw, floor_y)
        w = tukey(u, m.WIN) * tukey(v, m.WIN) * front
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & front
        ax.scatter(u[inside] * X, v[inside] * Y, s=0.3, c=w[inside], cmap="Purples", vmin=-0.4, vmax=1, lw=0)
        ghost = ~inside & front
        ax.scatter(u[ghost] * X, v[ghost] * Y, s=0.3, c="k", lw=0)   # clipped to the margin around the frame
        c3 = np.array([[center[0], np.mean(pts[:, 1]), center[1]]])
        cu = project(c3, cam, yaw, floor_y)[0][0] * X
        ax.plot(X / 2, Y / 2, "+", c="k", ms=4, mew=0.6)
        if abs(cu - X / 2) > 0.08 * X:
            ax.annotate("", (cu, Y / 2), (X / 2, Y / 2),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MPPI_C, mutation_scale=5))
        ax.text(X / 2, -0.03 * Y, name, fontsize=6.5, ha="center", va="bottom", color=MPPI_C if hot else "k",
                weight="bold" if hot else "normal")
        # the factors and J beside it
        f, J = terms(cam, yaw)
        b = fig.add_axes([bx / W, y0 / H, bw / W, fh / H])
        vals, labs = list(f) + [J], ["size", "compl.", "center", "$J$"]
        cols = ["#b9a3dc"] * 3 + [MPPI_C]
        b.barh(range(4)[::-1], [1] * 4, color="0.93", height=0.7)
        b.barh(range(4)[::-1], vals, color=cols, height=0.7)
        b.set_yticks(range(4)[::-1], labs, fontsize=5.5)
        b.set_xlim(0, 1)
        b.set_xticks([])
        b.tick_params(length=0, pad=1.5)
        for sp in b.spines.values():
            sp.set_visible(False)
    save(fig, "mppi_view_cost")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["loop", "view_cost"])
    {"loop": loop, "view_cost": view_cost}[ap.parse_args().what]()
