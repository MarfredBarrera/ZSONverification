"""Paper teaser (single column): the same HM3Dv2 episode without and with ActID (run index 779, goal couch).

Left: navmesh top-down map with both trajectories. ApexNav (hm3d_raw1000) stops at a look-alike (a floral armchair);
ApexNav + ActID (hm3d_split1000) flags it as uncertain, approaches it, rejects it, and then accepts the goal. Wedges show
the camera's field of view at each view (circled numbers, placed behind the agent). Right: the ApexNav stop frame and the four ActID views stacked, each with JEV's goal / look-alike
probabilities on its right (the stop frame with the detector's fused confidence).

Runs in the apexnav container (habitat_sim for the navmesh):
    docker exec apexnav bash -lc "source /opt/apexnav/apexnav-env.sh && use_core && cd /workspace/ZSONverification &&
        python -m nav.figures.fig_teaser"
"""
import argparse
import glob
import json
from pathlib import Path

import habitat_sim
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from scipy.ndimage import binary_dilation, binary_erosion

from nav.approach.scene import HFOV

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})   # Times, as the RSS template
EP, LOOK, RAW_STOP = 779, "chair", 79   # episode, look-alike in the bars, last ApexNav commit step with a mask
# the ActID views after the gate view: (approach, frame stem, step in approach.jsonl, label)
VIEWS = [("epi779_c4_s77", "f011_a011", 11, "2  seeking view"), ("epi779_c4_s77", "f037_a037", 37, "3  reject"),
         ("epi779_c6_s123", "f007_a007", 7, "4  accept")]
RED, GREEN, PURPLE, BLUE, GRAY = "#c0392b", "#1b8a4b", "#7b4fb3", "#2c6fbb", "#9a9a9a"
GOAL_C, LOOK_C, RED_C = "#b9cff5", "#f6d5b3", "#f2c4bf"
FS = 7


def record(run_dir):
    rec = glob.glob(f"{run_dir}/records/*/*/steps.jsonl")
    assert len(rec) == 1, rec
    return Path(rec[0]).parent


def steps(run_dir):
    return [json.loads(l) for l in open(record(run_dir) / "steps.jsonl")]


def planner_to_habitat(h, p):
    """(x, z) = A (p - t) from the planner's episodic frame, fitted by least squares on matched points: Habitat (x, z)
    h and planner p (the ground-truth goals and the approach start poses, which are logged in both frames).
    The planner frame is (-gps.z, -gps.x), a reflection of Habitat's ground plane, so p = A h + t, A = [[c, s], [s, -c]]."""
    h, p = np.asarray(h, float), np.asarray(p, float)
    M = np.vstack([np.c_[h[:, 0], h[:, 1], np.ones(len(h)), np.zeros(len(h))],
                   np.c_[-h[:, 1], h[:, 0], np.zeros(len(h)), np.ones(len(h))]])
    c, s, *t = np.linalg.lstsq(M, np.r_[p[:, 0], p[:, 1]], rcond=None)[0]
    n = np.hypot(c, s)
    assert abs(n - 1) < 1e-2, n
    A = np.array([[c, s], [s, -c]])
    res = np.abs(h @ A.T + t - p).max()
    assert res < 0.05, res
    return lambda q: (A @ (np.asarray(q, float)[..., :2] - t).T).T   # A is its own inverse


def outline(img, mask, color):
    """Outline a mask (0/1 or 0/255; approach frames are half the mask size). The band also covers the green
    outline baked into the approach frames."""
    out = np.asarray(img.convert("RGB")).copy()
    m = np.asarray(Image.open(mask).convert("L").resize(img.size, Image.NEAREST)) > 0
    width = round(2.5 * img.size[0] / 320)   # same printed width on full- and half-size frames
    edge = binary_dilation(m, iterations=width) & ~binary_erosion(m, iterations=width)
    out[edge] = (np.array(to_rgb(color)) * 255).astype(np.uint8)
    return Image.fromarray(out)


def jev_at(gate, approach, step):
    for line in open(f"{gate}/verification/approach/{approach}/approach.jsonl"):
        e = json.loads(line)
        if e.get("step") == step and (e.get("frame") or {}).get("jev"):
            return e["frame"]["jev"]["probabilities"]
    raise KeyError((approach, step))


def bars(ax, rows):
    """Thin probability bars on a light track: rows of (name, value, color), name left and value right."""
    ys = [1, 0][:len(rows)]   # a single row sits level with the first row of the others
    for y, (name, v, c) in zip(ys, rows):
        ax.barh(y, 1, color="#f0f0f0", height=0.62, edgecolor="none")
        ax.barh(y, v, color=c, height=0.62, edgecolor="none")
        ax.text(0.03, y, name, va="center", ha="left", fontsize=FS - 0.5)
        ax.text(0.97, y, f"{v:.2f}", va="center", ha="right", fontsize=FS - 0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.31, 1.31)   # the bars fill the axes, so its edges are the bars' edges
    ax.axis("off")


def panel(ax, img, color, label):
    """Frame with a colored border and a colored label box in its top-left corner."""
    ax.imshow(img, interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(color)
        s.set_linewidth(1.4)
    box(ax, 0.035, 0.955, label, color, fs=FS - 1.5)


def box(ax, x, y, text, color, ha="left", fs=FS):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs, color="white", ha=ha, va="top", zorder=6,
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.3", fc=color, ec="none"))


def badge(ax, x, y, k, color):
    ax.text(x, y, str(k), fontsize=FS - 1, color="white", ha="center", va="center", fontweight="bold", zorder=7,
            bbox=dict(boxstyle="circle,pad=0.2", fc=color, ec="white", lw=0.6))


def cone(ax, p, d, color, length=0.8):
    """The camera's field of view at p looking along d (unit, Habitat x-z) as a wedge."""
    a = np.arctan2(d[1], d[0]) + np.radians(HFOV / 2) * np.linspace(-1, 1, 20)
    ax.add_patch(Polygon(np.vstack([p, p + length * np.c_[np.cos(a), np.sin(a)]]), closed=True, fc=color, ec=color,
                         alpha=0.35, lw=0.6, zorder=4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/figures/teaser/teaser.pdf"))
    a = ap.parse_args()
    RAW = f"planners/ApexNav/videos/hm3d_raw1000/baseline/epi{EP}"
    GATE = f"planners/ApexNav/videos/hm3d_split1000/gate/epi{EP}"

    meta = json.load(open(record(GATE) / "meta.json"))
    goal = meta["target_label"]
    scene = meta["scene"]
    navmesh = f"/workspace/ApexNav/data/scene_datasets/hm3d/val/{scene}/{scene.split('-')[1]}.basis.navmesh"
    gate_steps = steps(GATE)
    decisions = [json.loads(l) for l in open(f"{GATE}/verification/decisions.jsonl")]
    approach = [(d["step"], n["step"]) for d, n in zip(decisions, decisions[1:])
                if d["status"] == "insufficient" and n["cluster"]["id"] == d["cluster"]["id"]]
    # matched points for the planner -> Habitat transform: ground-truth goals and the start poses of approaches that
    # begin with the agent standing still (pose index k = request step k, as gate[k] below)
    starts = {int(f.split("_s")[-1].split("/")[0]): next(e["position"] for e in map(json.loads, open(f)) if "position" in e)
              for f in glob.glob(f"{GATE}/verification/approach/*/approach.jsonl")}
    still = [k for k in starts if gate_steps[k - 1]["pose"][:2] == gate_steps[k]["pose"][:2]]
    goals = np.array([np.array(g["habitat_position"])[[0, 2]] for g in meta["ground_truth_goals"]])
    to_h = planner_to_habitat(np.vstack([goals, [np.array(starts[k])[[0, 2]] for k in still]]),
                              [g["planner_position"] for g in meta["ground_truth_goals"]] +
                              [gate_steps[k]["pose"][:2] for k in still])
    raw = to_h([s["pose"] for s in steps(RAW)])
    gate = to_h([s["pose"] for s in gate_steps])
    # headings: the planner's yaw is the angle of its (x, y) heading; the transform's linear part carries it to Habitat
    yaw = np.array([s["pose"][2] for s in gate_steps])
    head = to_h(np.c_[np.cos(yaw), np.sin(yaw)]) - to_h(np.zeros(2))
    first_req = next(d for d in decisions if d["status"] == "insufficient")
    floor_y = starts[first_req["step"]][1]   # agent base height in this scene

    # rows: the ApexNav stop frame, the gate view, the ActID views; (image, mask, color, label, bar rows, pose, heading)
    rec = record(RAW)
    stop = next(s for s in steps(RAW) if s["step"] == RAW_STOP)
    commit = next(s["planner_commit"] for s in reversed(steps(RAW)) if s.get("planner_commit"))
    rows = [(rec / f"rgb/{RAW_STOP:06d}.jpg",
             rec / "masks" / stop["detections"][stop["planner_commit"]["matched_detection_index"]]["mask"], RED,
             "baseline", [(goal, commit["confidence"], RED_C)], None, None)]
    r = f"{GATE}/verification/epi{EP}_{goal}/c{first_req['cluster']['id']}_s{first_req['step']}"
    p, k = first_req["verdict"]["gate"]["probabilities"], first_req["evidence"]["step"]
    rows.append((r + "/input.jpg", r + "/mask.png", PURPLE, "1  uncertain",
                 [(goal, p[goal], GOAL_C), (LOOK, p[LOOK], LOOK_C)], gate[k], head[k]))
    for (appr, stem, step, label), color in zip(VIEWS, (PURPLE, PURPLE, GREEN)):
        d = f"{GATE}/verification/approach/{appr}/frames/{stem}"
        p = jev_at(GATE, appr, step)
        pose = json.load(open(d + "_pose.json"))
        rows.append((d + ".jpg", d + "_mask.png", color, label, [(goal, p[goal], GOAL_C), (LOOK, p[LOOK], LOOK_C)],
                     np.array(pose["position"])[[0, 2]], np.array([-np.sin(pose["yaw"]), -np.cos(pose["yaw"])])))

    # layout in inches from the top-left corner: the map with its legend under it on the left; on the right one row
    # per frame, the frame and its probability bars
    found = goals[np.argmin(np.linalg.norm(goals - gate[-1], axis=1))]   # the goal ActID reaches; the other is left out
    pts = np.vstack([raw, gate, found])
    x0, z0 = pts.min(0) - 0.5
    x1, z1 = pts.max(0) + 0.5
    W, pad, gap = 3.5, 0.02, 0.04
    fw, bw = 0.74, 0.7   # frame and bar widths
    fx = W - pad - bw - 0.06 - fw   # the frames' left edge
    mw = fx - 0.08 - pad
    fh = 0.75 * fw
    H = 2 * pad + len(rows) * (fh + gap) - gap
    mh = H - 2 * pad - 0.45   # the map fills the height above its legend; the view widens to fill the box
    fig = plt.figure(figsize=(W, H))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    # map: navmesh around both trajectories and the goals. Both runs drive the same path until ActID intervenes.
    split = next(i for i, (p, q) in enumerate(zip(raw, gate)) if np.linalg.norm(p - q) > 1e-3) - 1
    chair = to_h(commit["centroid"])
    pf = habitat_sim.PathFinder()
    assert pf.load_nav_mesh(navmesh)
    lo, _ = pf.get_bounds()
    mpp = 0.025
    nav = pf.get_topdown_view(mpp, floor_y)
    m = axes(pad, pad, mw, mh)
    m.set_facecolor((0.78,) * 3)   # off the navmesh's bounds: non-navigable
    m.imshow(np.where(nav, 0.97, 0.78), cmap="gray", vmin=0, vmax=1, interpolation="nearest",
             extent=(lo[0], lo[0] + nav.shape[1] * mpp, lo[2] + nav.shape[0] * mpp, lo[2]))
    m.plot(*gate[:split + 1].T, color=GRAY, lw=1.1)
    m.plot(*gate[split:].T, color=BLUE, lw=1.1)
    for s0, s1 in approach:
        m.plot(*gate[s0:s1 + 1].T, color=PURPLE, lw=2.2, solid_capstyle="round", alpha=0.45)
    m.plot(*gate[0], "o", color="k", ms=3.5, zorder=5)
    m.plot(*chair, marker="X", color=RED, ms=6, mec="white", mew=0.5, zorder=5)
    m.plot(*found, ls="none", marker="*", color=GREEN, ms=8, mec="white", mew=0.5, zorder=5)
    m.set_xlim(x0, x1)
    m.set_ylim(z1, z0)
    m.set_aspect("equal", adjustable="datalim")
    m.set_xticks([])
    m.set_yticks([])
    for sp in m.spines.values():   # same border width as the frames
        sp.set_linewidth(1.4)
        sp.set_edgecolor("#333333")
    m.annotate("start", gate[0], xytext=(4, 0), textcoords="offset points", fontsize=FS - 1, va="center")
    box(m, 0.98, 0.97, f"goal: {goal}", "#333333", ha="right")
    placed = []   # the field of view at each view, its badge behind the agent
    for k, (*_, color, _, _, p, d) in enumerate(rows[1:], 1):
        cone(m, p, d, color)
        b = p - 0.3 * d
        if any(np.linalg.norm(b - q) < 0.35 for q in placed):   # two views from one spot: keep the badges apart
            b = b + [0.22, 0]
        placed.append(b)
        badge(m, *b, k, color)
    fig.legend(handles=[Line2D([], [], ls="none", marker="X", color=RED, ms=5, mec="white", mew=0.4,
                               label="false positive"),
                        Line2D([], [], ls="none", marker="*", color=GREEN, ms=7, mec="white", mew=0.4, label=goal),
                        Polygon([[0, 0], [1, 0.4], [1, -0.4]], fc=PURPLE, ec=PURPLE, alpha=0.35,
                                label="field of view")],
               loc="upper center", bbox_to_anchor=((pad + mw / 2) / W, 1 - (pad + mh + 0.1) / H), ncol=1,
               fontsize=FS - 0.5, frameon=False, handletextpad=0.4, labelspacing=0.5, borderpad=0, borderaxespad=0)

    # rows: frame, its probability bars on the right
    for i, (img, mask, color, label, brs, _, _) in enumerate(rows):
        y = pad + i * (fh + gap)
        panel(axes(fx, y, fw, fh), outline(Image.open(img), mask, color), color, label)
        bars(axes(fx + fw + 0.06, y + fh / 2 - 0.2, bw, 0.4), brs)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=600)
    fig.savefig(a.out.with_suffix(".png"), dpi=200)
    print(a.out)


if __name__ == "__main__":
    main()
