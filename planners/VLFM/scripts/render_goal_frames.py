"""Re-render every step of recorded episodes (VLFM or ApexNav records) by teleporting the agent: RGB + goal-category mask,
the input of nav/eval/closer_sam3.py (CLOSER failure attribution with SAM3 as the shared candidate detector).

  python scripts/render_goal_frames.py OUT_DIR EPISODE_DIR [EPISODE_DIR ...]     (vlfm container, /workspace/VLFM)

EPISODE_DIR is a run's .../epi<N> folder, N = run index of episodes_apexnav1000.tsv (scene, start, goals). Pose of frame i (the observation the planner acted on at steps[i]):
  VLFM     steps[i].habitat_pose (habitat position + rotation xyzw)
  ApexNav  frame 0 = the reset view, frame k = after steps[k-1] (rgb/ naming); steps[k-1].pose = planner (x, y, yaw) = (-gps_z, -gps_x, compass) relative to the episode start (dataset), the
           height snapped to the navmesh, camera tilted by steps[i].camera_pitch
OUT_DIR/epi<N>.npz: goal_px (n,) goal-instance pixels per frame; idx (k,) the frames kept (goal_px > 0 or the last 5);
jpg (k,) JPEG bytes; mask (k, 480*640/8) bit-packed goal masks; check = (frame, mean |rendered - recorded rgb|) for the
recorded rgb frames (the recorder keeps the last 30): a few grey levels when the pose is right.
"""
import csv
import glob
import gzip
import json
import os
import sys

import cv2
import habitat_sim
import numpy as np
import quaternion  # noqa: F401  (np.quaternion)
from habitat_sim.utils.common import quat_to_magnum

H, W, HFOV, CAM_H = 480, 640, 79, 0.88
SCENE_CFG = "data/scene_datasets/hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json"
KEEP_LAST = 5


def make_sim(scene_id):
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id, sim_cfg.scene_dataset_config_file = scene_id, SCENE_CFG
    specs = []
    for uuid, kind in (("rgb", habitat_sim.SensorType.COLOR), ("semantic", habitat_sim.SensorType.SEMANTIC)):
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution, s.position, s.hfov = uuid, kind, [H, W], [0.0, CAM_H, 0.0], HFOV
        specs.append(s)
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)]))


EPISODES = {int(r["run_index"]): r for r in csv.DictReader(open("episodes_apexnav1000.tsv"), delimiter="\t")}


def episode(run_index):
    """(scene_id, start position, start rotation, goal object ids = every instance of the target category) of an
    ApexNav-1000 run index; its episode_id is the position in the HM3D-v2 val scene file (the file's ids repeat)."""
    r = EPISODES[run_index]
    name = r["scene"].split("-", 1)[1]
    data = json.load(gzip.open(f"data/datasets/objectnav/hm3d/v2/val/content/{name}.json.gz"))
    e = data["episodes"][int(r["episode_id"])]
    goal = [g["object_id"] for g in data["goals_by_category"][f"{name}.basis.glb_{e['object_category']}"]]
    return (f"data/scene_datasets/{e['scene_id']}", np.array(e["start_position"]),
            np.quaternion(e["start_rotation"][3], *e["start_rotation"][:3]), np.array(sorted(goal)))


def poses(steps, p0, q0, sim):
    """(position, rotation quaternion, camera pitch) of every frame."""
    if steps and "habitat_pose" in steps[0]:
        hp = lambda s: (np.array(s["habitat_pose"]["position"]),
                        np.quaternion(s["habitat_pose"]["rotation"][3], *s["habitat_pose"]["rotation"][:3]),
                        float(s.get("camera_pitch") or 0.0))
        if "object_fusion" not in steps[0]:  # VLFM: logged at the observation
            return [hp(s) for s in steps]
        return [(p0, q0, 0.0)] + [hp(s) for s in steps[:-1]]  # ApexNav: logged after the action
    out, prev = [], p0
    for s in [{"pose": [0.0, 0.0, 0.0], "camera_pitch": 0.0}] + steps:  # frame 0 = reset view, frame k = after step k
        x, y, yaw = s["pose"]
        p = p0 + quaternion.rotate_vectors(q0, np.array([-y, 0.0, -x]))
        p[1] = prev[1]
        prev = p = np.array(sim.pathfinder.try_step(prev, p))  # as habitat moves the agent: stays on its floor
        q = q0 * quaternion.from_rotation_vector([0.0, yaw, 0.0])
        out.append((p, q, float(s.get("camera_pitch") or 0.0)))
    return out


def render(ep_dir, out_dir, sims):
    rec = glob.glob(os.path.join(ep_dir, "records", "*", "*", "steps.jsonl"))
    if len(rec) != 1:
        raise RuntimeError(f"{ep_dir}: expected one record, found {len(rec)}")
    rec_dir = os.path.dirname(rec[0])
    steps = [json.loads(l) for l in open(rec[0]) if l.strip()]
    ep = os.path.basename(ep_dir.rstrip("/"))
    scene_id, p0, q0, goal = episode(int(ep[3:]))
    if scene_id not in sims:
        for s in sims.values():
            s.close()
        sims.clear()
        sims[scene_id] = make_sim(scene_id)
    sim = sims[scene_id]
    agent = sim.get_agent(0)
    recorded = {int(os.path.basename(f)[:6]): f for f in glob.glob(os.path.join(glob.escape(rec_dir), "rgb", "*.jpg"))}
    goal_px, idx, jpg, mask, check = [], [], [], [], []
    ps = poses(steps, p0, q0, sim)
    for i, (p, q, pitch) in enumerate(ps):
        st = habitat_sim.AgentState()
        st.position, st.rotation = p, q
        agent.set_state(st, reset_sensors=True)
        tilt = quat_to_magnum(quaternion.from_rotation_vector([pitch, 0.0, 0.0]))
        for node in agent.scene_node.subtree_sensors.values():
            node.node.rotation = tilt
        obs = sim.get_sensor_observations()
        rgb = obs["rgb"][:, :, :3]
        g = np.isin(obs["semantic"], goal)
        goal_px.append(int(g.sum()))
        if i in recorded:
            ref = cv2.imread(recorded[i])[:, :, ::-1].astype(np.float32)
            check.append((i, float(np.abs(ref - rgb.astype(np.float32)).mean())))
        if goal_px[-1] > 0 or i >= len(ps) - KEEP_LAST:
            idx.append(i)
            jpg.append(cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
            mask.append(np.packbits(g.reshape(-1)))
    np.savez(os.path.join(out_dir, f"{ep}.npz"), goal_px=np.array(goal_px), idx=np.array(idx, dtype=int),
             jpg=np.array(jpg, dtype=object), mask=np.array(mask), check=np.array(check))
    err = max(c[1] for c in check) if check else float("nan")
    print(f"{ep} frames {len(ps)} kept {len(idx)} max_check {err:.1f}", flush=True)


def main():
    out_dir, eps = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    sims = {}
    for ep_dir in sorted(eps, key=lambda d: EPISODES[int(os.path.basename(d.rstrip("/"))[3:])]["scene"]):
        if not os.path.exists(os.path.join(out_dir, os.path.basename(ep_dir.rstrip("/")) + ".npz")):
            render(ep_dir, out_dir, sims)


if __name__ == "__main__":
    main()
