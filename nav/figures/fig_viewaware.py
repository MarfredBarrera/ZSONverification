"""Paper figure (double column): view-aware approach. Two ROS1 ApexNav + gate episodes (hm3d_ros1_zson1000) where the
agent stands too close to an uncertain target, drives away from it and decides on a clearer view from further back.

Each row: top-down navmesh map of the approach (object cloud, path, the camera's field of view at the three views) and
the three views: 1 the close-up the gate found uncertain, 2 the agent driving away (target out of view; re-rendered in
Habitat from the logged pose, the approach does not save frames it does not judge), 3 the view the belief decides on.
Views 1 and 3 carry JEV's goal / look-alike probabilities.
  epi855 goal couch: the couch's side up close (chair 0.66 / couch 0.28) -> the whole couch from the front -> accept (correct).
  epi891 goal couch: a cropped armchair (couch 0.49 / chair 0.37) -> the whole armchair -> chair 0.98, reject (correct).

Runs in the apexnav container (habitat_sim):
    docker exec apexnav bash -lc "source /opt/apexnav/apexnav-env.sh && use_core && cd /workspace/ZSONverification &&
        python -m nav.figures.fig_viewaware [--gpu N]"
"""
import argparse
import json
import math
from pathlib import Path

import habitat_sim
import matplotlib.pyplot as plt
import numpy as np
import quaternion  # noqa: F401  (np.quaternion)
from PIL import Image

from nav.approach import scene as S
from nav.eval.eye_spl import DATA
from nav.figures.fig_teaser import GREEN, PURPLE, BLUE, GOAL_C, LOOK_C, badge, bars, box, cone, outline, panel, record, steps

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})   # Times, as the RSS template
RUN = "planners/ApexNav_ros1_zson/videos/hm3d_ros1_zson1000/gate"
# (episode, approach, close-up seed view, driving-away step, decisive view, look-alike, decision). epi855's close-up is
# the gate request's view (seed -2, one step before the approach starts); epi891's the approach start (seed -1)
EXAMPLES = [(855, "epi855_c7_s74", -2, 8, 15, "chair", "accept"), (891, "epi891_c0_s28", -1, 22, 37, "chair", "reject")]


def sim_for(scene, gpu):
    b = f"{DATA}/scene_datasets/hm3d/"
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = f"{b}val/{scene}/{scene.split('-')[1]}.basis.glb"
    cfg.scene_dataset_config_file = b + "hm3d_annotated_basis.scene_dataset_config.json"
    cfg.gpu_device_id = gpu
    cs = habitat_sim.CameraSensorSpec()
    cs.uuid, cs.sensor_type, cs.resolution, cs.hfov = "rgb", habitat_sim.SensorType.COLOR, [S.HEIGHT, S.WIDTH], S.HFOV
    cs.position = np.array([0, S.CAMERA_HEIGHT, 0], dtype=np.float32)
    ag = habitat_sim.agent.AgentConfiguration()
    ag.sensor_specifications = [cs]
    return habitat_sim.Simulator(habitat_sim.Configuration(cfg, [ag]))


def render(sim, pos, yaw):
    st = habitat_sim.AgentState()
    st.position = np.array(pos, dtype=np.float32)
    st.rotation = np.quaternion(math.cos(yaw / 2), 0, math.sin(yaw / 2), 0)
    sim.get_agent(0).set_state(st)
    return Image.fromarray(sim.get_sensor_observations()["rgb"][..., :3])


def heading(yaw):
    return np.array([-np.sin(yaw), -np.cos(yaw)])   # Habitat (x, z) of the camera's forward axis


def example(gpu, ep, appr, seed, away, final, look, decision):
    gate = f"{RUN}/epi{ep}"
    A = Path(f"{gate}/verification/approach/{appr}")
    meta = json.load(open(record(gate) / "meta.json"))
    rows = [json.loads(l) for l in open(A / "approach.jsonl")]
    path = [r for r in rows if "position" in r and "event" not in r]
    jev = {(e.get("frame") or {}).get("step"): e["frame"]["jev"]["probabilities"] for e in rows if (e.get("frame") or {}).get("jev")}
    commit = next(r for r in rows if r.get("event") == "commit")
    assert commit["accept"] == (decision == "accept") and final in commit["views"], commit
    goal = meta["target_label"]
    fin = json.load(open(A / f"frames/f{final:03d}_a{final:03d}_pose.json"))
    s0, sa = path[0], next(r for r in path if r["step"] == away)
    # the seed view's pose: the seed views before the approach start (seed -1) are taken on the planner's own path; it
    # moves straight along the start heading between them, so the seed sits that planner distance behind the start
    bank = {e["step"]: e["bank_step"] for e in rows if e.get("event") == "seed"}
    pose = {r["step"]: r["pose"] for r in steps(gate)}
    q, q1 = pose[bank[seed]], pose[bank[-1]]
    assert abs(q[2] - q1[2]) < 1e-3, (q, q1)
    p1 = np.array(s0["position"])[[0, 2]] - math.dist(q[:2], q1[:2]) * heading(s0["yaw"])

    sim = sim_for(meta["scene"], gpu)
    away_img = render(sim, sa["position"], sa["yaw"])
    sim.close()
    pf = habitat_sim.PathFinder()
    sc = meta["scene"]
    assert pf.load_nav_mesh(f"{DATA}/scene_datasets/hm3d/val/{sc}/{sc.split('-')[1]}.basis.navmesh")
    cloud = np.load(A / "object_cloud.npz")
    views = [  # (image, color, label, bars, position, heading)
        (outline(Image.open(A / f"frames/f{seed:03d}_a000.jpg"), A / f"frames/f{seed:03d}_a000_mask.png", PURPLE), PURPLE,
         "1  uncertain", [(goal, jev[seed][goal], GOAL_C), (look, jev[seed][look], LOOK_C)], p1, heading(s0["yaw"])),
        (away_img, BLUE, "2  driving away", None, np.array(sa["position"])[[0, 2]], heading(sa["yaw"])),
        (outline(Image.open(A / f"frames/f{final:03d}_a{final:03d}.jpg"), A / f"frames/f{final:03d}_a{final:03d}_mask.png",
                 GREEN), GREEN, f"3  {decision}", [(goal, jev[final][goal], GOAL_C), (look, jev[final][look], LOOK_C)],
         np.array(fin["position"])[[0, 2]], heading(fin["yaw"]))]
    traj = np.array([p1] + [np.array(r["position"])[[0, 2]] for r in path] + [views[2][4]])
    return dict(goal=goal, pf=pf, floor_y=float(cloud["floor_y"]), cloud=cloud["cloud"][:, [0, 2]], traj=traj, views=views)


def draw_map(m, ex):
    pts = np.vstack([ex["traj"], ex["cloud"]])
    (x0, z0), (x1, z1) = pts.min(0) - 0.6, pts.max(0) + 0.6
    lo, _ = ex["pf"].get_bounds()
    mpp = 0.025
    nav = ex["pf"].get_topdown_view(mpp, ex["floor_y"])
    m.set_facecolor((0.78,) * 3)
    m.imshow(np.where(nav, 0.97, 0.78), cmap="gray", vmin=0, vmax=1, interpolation="nearest",
             extent=(lo[0], lo[0] + nav.shape[1] * mpp, lo[2] + nav.shape[0] * mpp, lo[2]))
    m.scatter(*ex["cloud"].T, s=0.6, color="#555555", lw=0, zorder=3)
    m.plot(*ex["traj"].T, color=BLUE, lw=1.1, zorder=4)
    m.plot(*ex["traj"][0], "o", color="k", ms=3, zorder=5)
    for k, (_, color, _, _, p, d) in enumerate(ex["views"], 1):
        cone(m, p, d, color, length=0.7)
        badge(m, *(p - 0.3 * d), k, color)
    m.set_xlim(x0, x1)
    m.set_ylim(z1, z0)
    m.set_aspect("equal", adjustable="datalim")
    m.set_xticks([])
    m.set_yticks([])
    for sp in m.spines.values():
        sp.set_linewidth(1.4)
        sp.set_edgecolor("#333333")
    box(m, 0.03, 0.97, f"goal: {ex['goal']}", "#333333")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/figures/viewaware/viewaware.pdf"))
    ap.add_argument("--gpu", type=int, default=1, help="rendering GPU (pick an idle one)")
    a = ap.parse_args()
    exs = [example(a.gpu, *e) for e in EXAMPLES]
    W, pad, gap, mw = 7.16, 0.02, 0.06, 1.55
    fw = (W - 2 * pad - mw - 3 * gap) / 3
    fh = 0.75 * fw
    bh = 0.3
    rh = fh + 0.04 + bh
    H = 2 * pad + len(exs) * rh + (len(exs) - 1) * 0.1
    fig = plt.figure(figsize=(W, H))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    for i, ex in enumerate(exs):
        y = pad + i * (rh + 0.1)
        draw_map(axes(pad, y, mw, rh), ex)
        for j, (img, color, label, brs, _, _) in enumerate(ex["views"]):
            x = pad + mw + gap + j * (fw + gap)
            panel(axes(x, y, fw, fh), img, color, label)
            if brs:
                bars(axes(x + 0.15 * fw, y + fh + 0.04, 0.7 * fw, bh), brs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=600)
    fig.savefig(a.out.with_suffix(".png"), dpi=200)
    print(a.out)


if __name__ == "__main__":
    main()
