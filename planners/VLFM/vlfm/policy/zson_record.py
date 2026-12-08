"""Passive episode recorder writing VLFM episodes in the format of ApexNav's recorder, so nav.eval scores both planners."""
import csv
import json
import math
import os
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from nav.gate.evidence import MATCH_DISTANCE_M
from nav.gate.clusters import Clusters
from nav.gate.ground_truth import semantic_goal_overlap, slugify_label
from vlfm.policy.habitat_policies import TorchActionIDs

RESULT_DIRNAMES = {"false positive": "false_positive", "last mile nav failure": "last_mile_nav_failure"}
GAVE_UP = 6
OVERLAP = 0.5
ANNOT_LAST = 30
JPEG_QUALITY = 85


def jpeg(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.asarray(rgb)[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    assert ok
    return buf.tobytes()


def planner_goals(episode: Any) -> List[dict]:
    """Goal positions in the planner frame (x forward, y left from the start pose) with object ids."""
    q = np.asarray(episode.start_rotation, float)
    q /= np.linalg.norm(q)
    qv, qw = -q[:3], q[3]
    out = []
    for i, g in enumerate(episode.goals):
        v = np.asarray(g.position, float) - np.asarray(episode.start_position, float)
        local = 2 * qv.dot(v) * qv + (qw * qw - qv.dot(qv)) * v + 2 * qw * np.cross(qv, v)
        out.append({"goal_index": i, "planner_position": [float(-local[2]), float(-local[0])],
                    "habitat_position": [float(c) for c in g.position], "object_id": getattr(g, "object_id", None)})
    return out


def semantic_instances(semantic: np.ndarray, mask: np.ndarray) -> Optional[List[dict]]:
    """Habitat instance ids and pixel counts under one detector mask."""
    binary = np.asarray(mask).squeeze().astype(bool)
    if not binary.any():
        return None
    ids, counts = np.unique(semantic[binary][semantic[binary] > 0], return_counts=True)
    order = np.argsort(counts)[::-1]
    return [{"id": str(int(ids[i])), "pixels": int(counts[i])} for i in order]


class EpisodeRecorder:
    def __init__(self, policy: Any, arm: str) -> None:
        self.policy, self.arm = policy, arm
        self.root = os.path.join(os.path.dirname(os.environ["ZSOS_LOG_DIR"].rstrip("/")), arm)
        with open(os.environ["ZSON_EPISODE_INDEX"]) as f:
            self.index = {(r["scene"].split("-", 1)[1], r["episode_id"]): int(r["run_index"])
                          for r in csv.DictReader(f, delimiter="\t")}
        self.episode = None
        self.success_distance = None
        self.sim = None
        self.started = True

    def reset(self) -> None:
        self.started = False

    @property
    def gate(self):
        return None if self.policy._zson is None else self.policy._zson.gate

    def _start(self, rgb: np.ndarray) -> None:
        ep, p = self.episode, self.policy
        self.run_index = self.index[os.path.basename(ep.scene_id).split(".")[0], str(ep.episode_id)]
        self.scene = os.path.basename(os.path.dirname(ep.scene_id))
        self.dir = os.path.join(self.root, f"epi{self.run_index}")
        self.goal_ids = [str(g.object_id) for g in ep.goals if getattr(g, "object_id", None) is not None]
        self.fx = rgb.shape[1] / (2 * math.tan(p._camera_fov / 2))
        self.clusters = Clusters(MATCH_DISTANCE_M)
        self.conf: List[float] = []
        self.steps: List[dict] = []
        self.frames: List[bytes] = []
        self.annot: List[bytes] = []
        self.t0 = time.time()
        self.pending: Optional[dict] = None
        self.last: Optional[dict] = None
        self.started = True

    def _centroid(self, depth: np.ndarray, mask: np.ndarray, pose) -> Optional[tuple]:
        """World (x, y) of a detection: the mean of its eroded mask's depth points."""
        v, u = np.where(cv2.erode((np.asarray(mask).squeeze() > 0).astype(np.uint8) * 255, None))
        if not len(v):
            return None
        z = depth[v, u]
        lateral = (u - depth.shape[1] // 2) * z / self.fx
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return (float(np.mean(c * z + s * lateral)) + float(pose[0]), float(np.mean(s * z - c * lateral)) + float(pose[1]))

    def observe(self, observations) -> None:
        """Record this frame's target detections and the clusters they join."""
        p = self.policy
        cache = p._observations_cache
        rgb, norm_depth = cache["object_map_rgbd"][0][0], cache["nav_depth"][0].cpu().numpy().squeeze()
        if not self.started:
            self._start(rgb)
        depth = np.where(norm_depth > 0, norm_depth * (p._max_depth - p._min_depth) + p._min_depth, 0.0).astype(np.float32)
        pose = (float(cache["robot_xy"][0]), float(cache["robot_xy"][1]), float(cache["robot_heading"]))
        masks, scores = zip(*p._detected) if p._detected else ((), ())
        centroids = [self._centroid(depth, m, pose) for m in masks]
        semantic = observations["semantic"][0].cpu().numpy().squeeze()
        sems = [semantic_instances(semantic, m) for m in masks]
        dropped = [{"score": sc, "phrase": ph, "semantic_instances": semantic_instances(semantic, m)} for m, sc, ph in p._dropped]
        cids = [None if c is None else self.clusters.add(c) for c in centroids]
        for cid, s in zip(cids, scores):
            if cid is not None:
                self.conf += [0.0] * (len(self.clusters.sums) - len(self.conf))
                self.conf[cid] = max(self.conf[cid], float(s))
        self.last = {"rgb": rgb, "depth": depth, "pose": pose, "masks": list(masks), "scores": list(scores),
                     "centroids": centroids, "cids": cids, "semantic": sems, "dropped": dropped}

    def _fusion(self) -> dict:
        from nav.gate.gate import DEFERRED, REJECTED
        states = self.gate.clusters if self.gate is not None else {}
        out = []
        for i in range(len(self.clusters.sums)):
            state = states.get(i, {}).get("state", 0)
            out.append({"id": i, "best_label": 0, "centroid": [float(v) for v in self.clusters.centroid(i)],
                        "confidence": self.conf[i], "observation_num": self.clusters.counts[i],
                        "is_confident": state not in (REJECTED, DEFERRED), "verification": state})
        return {"clusters": out}

    def _commit(self, goal: np.ndarray, detections: List[dict], fusion: dict) -> dict:
        cid = self.clusters.nearest(goal[:2])
        c = fusion["clusters"][cid]
        commit = {"cluster_id": cid, "label_idx": 0, "confidence": c["confidence"], "observation_num": c["observation_num"],
                  "centroid": c["centroid"], "selection": "vlfm_goal_point"}
        visible = [(i, d) for i, d in enumerate(detections) if d.get("world_centroid") is not None]
        if visible:
            i, d = min(visible, key=lambda x: math.dist(x[1]["world_centroid"], c["centroid"]))
            commit["matched_detection_index"] = i
            commit["match_distance_m"] = round(math.dist(d["world_centroid"], c["centroid"]), 3)
            evidence = semantic_goal_overlap(d.get("semantic_instances"), self.goal_ids, OVERLAP)
            if evidence is not None:
                commit["ground_truth_instance"] = evidence
        return commit

    def log_step(self, mode: str, action: Any, goal: Optional[np.ndarray]) -> None:
        """Record the clusters after the gate's decisions, the action and the commit."""
        last = self.last
        stop = bool((action.flatten()[0] == TorchActionIDs.STOP.flatten()[0]).item())
        navigating = mode in ("navigate", "zson")
        detections = [{"score": s, "label_idx": 0, "semantic_instances": si,
                       **({} if c is None else {"world_centroid": list(c)})}
                      for s, c, si in zip(last["scores"], last["centroids"], last["semantic"])]
        fusion = self._fusion()
        self.frames.append(jpeg(last["rgb"]))
        self.annot.append(jpeg(self._outline(last)))
        self.pending = {
            "step": self.policy._num_steps + 1, "action": int(action.flatten()[0]), "pose": list(last["pose"]),
            "habitat_pose": self._habitat_pose(), "camera_pitch": 0.0, "itm": None, "distance_to_goal": None, "num_detections": len(detections),
            "detections": detections,
            "dropped_detections": last["dropped"],
            "final_state": 4 if stop else int(navigating),
            "expl_result": GAVE_UP if stop and not navigating else int(navigating),
            "object_fusion": fusion,
            "planner_commit": self._commit(goal, detections, fusion) if mode == "navigate" else None,
            "verification": self.gate.pop_events() if self.gate is not None else None}

    def _habitat_pose(self) -> dict:
        a = self.sim.get_agent_state()
        return {"position": [float(v) for v in a.position],
                "rotation": [float(a.rotation.x), float(a.rotation.y), float(a.rotation.z), float(a.rotation.w)]}

    @staticmethod
    def _outline(last: dict) -> np.ndarray:
        img = np.ascontiguousarray(last["rgb"])
        for m in last["masks"]:
            cs, _ = cv2.findContours((np.asarray(m).squeeze() > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (0, 255, 0), 2)
        return img

    def step_done(self, info: Dict[str, Any]) -> None:
        """Record the distance to goal after env.step."""
        self.pending["distance_to_goal"] = float(info["distance_to_goal"])
        self.steps.append(self.pending)

    def _result(self, stats: Dict[str, Any], commit: Optional[dict]) -> str:
        """Outcome bin of the episode."""
        sd, last = self.success_distance, self.steps[-1]
        near = stats["distance_to_goal"] <= sd
        passed = any(s["distance_to_goal"] <= sd for s in self.steps)
        if stats["success"]:
            return "success"
        if last["final_state"] == 4:
            if last["expl_result"] == GAVE_UP:
                return "[no frontier] false negative" if passed else "no frontier"
            if near:
                return "unknown failure (active stop)"
            return "last mile nav failure" if (commit or {}).get("is_correct_instance") else "false positive"
        if near:
            return "stepout true negative"
        return "[stepout] false negative" if passed else "stepout feasible"

    def finish(self, stats: Dict[str, Any], verification: Optional[dict]) -> None:
        commits = [s["planner_commit"]["ground_truth_instance"] for s in self.steps
                   if s["planner_commit"] and s["planner_commit"].get("ground_truth_instance")]
        commit = commits[-1] if commits else None
        last = self.steps[-1]
        result = self._result(stats, commit)
        summary = {"run_index": self.run_index, "scene": self.scene, "episode_id": str(self.episode.episode_id),
                   "target_label": self.policy._target_object, "result": result, "count_steps": len(self.steps),
                   "elapsed_s": round(time.time() - self.t0, 2), "success": stats["success"], "spl": stats["spl"],
                   "soft_spl": stats["soft_spl"], "distance_to_goal": stats["distance_to_goal"],
                   "pass_object": int(any(s["distance_to_goal"] <= self.success_distance for s in self.steps)),
                   "near_object": int(stats["distance_to_goal"] <= self.success_distance),
                   "final_state": last["final_state"], "expl_result": last["expl_result"], "verification": verification}
        if commit:
            summary["commit_ground_truth"] = commit
        name = f"epi{self.run_index}_{self.scene}_{self.episode.episode_id}_{slugify_label(self.policy._target_object)}"
        rec = os.path.join(self.dir, "records", RESULT_DIRNAMES.get(result, result), name)
        os.makedirs(rec, exist_ok=True)
        meta = dict(summary, scene_id=str(self.episode.scene_id), ground_truth_semantic_overlap=OVERLAP,
                    ground_truth_goals=planner_goals(self.episode),
                    start_position=[float(c) for c in self.episode.start_position],
                    start_rotation=[float(c) for c in self.episode.start_rotation])
        with open(os.path.join(rec, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        with open(os.path.join(rec, "steps.jsonl"), "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in self.steps)
        n = len(self.frames)
        keep = {"rgb": [i for i in range(n) if i >= n - ANNOT_LAST or (self.steps[i]["num_detections"] or self.steps[i]["dropped_detections"])],
                "rgb_annot": range(max(0, n - ANNOT_LAST), n)}
        for sub, frames in (("rgb", self.frames), ("rgb_annot", self.annot)):
            os.makedirs(os.path.join(rec, sub), exist_ok=True)
            for i in keep[sub]:
                with open(os.path.join(rec, sub, f"{i:06d}.jpg"), "wb") as f:
                    f.write(frames[i])
        with open(os.path.join(self.dir, "episodes.jsonl"), "a") as f:
            f.write(json.dumps(summary) + "\n")
