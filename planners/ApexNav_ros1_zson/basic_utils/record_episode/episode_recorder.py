"""Per-episode recorder: buffers an episode in RAM, then writes episodes.jsonl and the full record (poses, frames,
masks, per-step detections and gate events)."""

import json
import os
import time

import cv2
import numpy as np

from nav.gate.ground_truth import semantic_goal_overlap, slugify_label
from params import result_dirname

SUMMARY_FILE = "episodes.jsonl"
JPEG_QUALITY = 85
FRAMES_LAST = 30
MAX_BUFFERED_STEPS = 600
GROUND_TRUTH_MATCH_DISTANCE_M = 1.0
GROUND_TRUTH_SEMANTIC_OVERLAP = 0.5


def _scene_token(scene_id):
    """Habitat scene path -> scene name ("00827-BAbdmeyTvMZ")."""
    parts = str(scene_id).split("/")
    if len(parts) >= 2:
        return parts[-2]
    return os.path.splitext(os.path.basename(str(scene_id)))[0]


def _jsonable(value):
    """Convert numpy scalars/arrays into plain python for json.dump."""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def _planner_commit_snapshot(
    object_fusion,
    detections,
    ground_truth_goals=(),
    ground_truth_match_distance_m=1.0,
    ground_truth_semantic_overlap=0.5,
):
    """The planner's confident target cluster, linked to the nearest target detection and the goals."""
    fusion = object_fusion or {}
    candidates = [
        cluster for cluster in fusion.get("clusters", [])
        if cluster.get("is_confident") and cluster.get("best_label") == 0
    ]
    if not candidates:
        return None
    cluster = min(
        candidates,
        key=lambda item: (
            -float(item.get("confidence", 0.0)),
            -int(item.get("observation_num", 0)),
            int(item.get("id", 0)),
        ),
    )
    commit = {
        "cluster_id": int(cluster["id"]),
        "label_idx": int(cluster["best_label"]),
        "confidence": float(cluster["confidence"]),
        "observation_num": int(cluster["observation_num"]),
        "centroid": [float(value) for value in cluster["centroid"]],
        "fusion_update_seq": fusion.get("update_seq"),
        "min_confidence": fusion.get("min_confidence"),
        "min_observation_num": fusion.get("min_observation_num"),
        "selection": "highest_confident_primary_cluster",
    }
    visible_targets = [
        (index, detection) for index, detection in enumerate(detections)
        if detection.get("label_idx") == 0 and detection.get("world_centroid") is not None
    ]
    if visible_targets:
        index, detection = min(
            visible_targets,
            key=lambda item: sum(
                (float(item[1]["world_centroid"][axis]) - commit["centroid"][axis]) ** 2
                for axis in range(2)
            ),
        )
        commit["matched_detection_index"] = index
        commit["match_distance_m"] = round(sum(
            (float(detection["world_centroid"][axis]) - commit["centroid"][axis]) ** 2
            for axis in range(2)
        ) ** 0.5, 3)
        goal_ids = [
            goal.get("object_id") for goal in ground_truth_goals
            if goal.get("object_id") is not None
        ]
        instance_evidence = semantic_goal_overlap(
            detection.get("semantic_instances"),
            goal_ids,
            ground_truth_semantic_overlap,
        )
        if instance_evidence is not None:
            commit["ground_truth_instance"] = instance_evidence
    if ground_truth_goals:
        goal = min(
            ground_truth_goals,
            key=lambda item: sum(
                (float(item["planner_position"][axis]) - commit["centroid"][axis]) ** 2
                for axis in range(2)
            ),
        )
        distance_m = sum(
            (float(goal["planner_position"][axis]) - commit["centroid"][axis]) ** 2
            for axis in range(2)
        ) ** 0.5
        commit["ground_truth_geometry"] = {
            "nearest_goal_index": int(goal["goal_index"]),
            "nearest_goal_distance_m": round(distance_m, 3),
            "match_threshold_m": float(ground_truth_match_distance_m),
            "is_correct_instance": distance_m <= ground_truth_match_distance_m,
        }
    return commit


class EpisodeRecorder:
    """Buffers one episode at a time and writes it to ``output_root``."""

    def __init__(self, output_root):
        self.output_root = output_root
        self.records_dir = os.path.join(output_root, "records")
        self.summary_path = os.path.join(output_root, SUMMARY_FILE)
        self.planner_cfg = None
        self._reset_buffers()
        os.makedirs(self.output_root, exist_ok=True)

    def set_planner_cfg(self, planner_cfg):
        """Attach the planner config stamped into every record."""
        self.planner_cfg = planner_cfg

    def _reset_buffers(self):
        self._active = False
        self._header = {}
        self._steps = []
        self._poses = []
        self._rgb = []
        self._rgb_annot = []
        self._masks = []
        self._dropped_frames = 0
        self._start_wall = None

    def start(
        self,
        scene_id,
        episode_id,
        run_index,
        label,
        llm_answer,
        room,
        fusion_threshold,
        detector_cfg,
        start_pose,
        ground_truth_goals=None,
        start_rgb=None,
    ):
        """Begin buffering a new episode. Any previous buffer is discarded."""
        self._reset_buffers()
        self._active = True
        self._start_wall = time.time()
        self._header = {
            "scene_id": str(scene_id),
            "scene": _scene_token(scene_id),
            "episode_id": str(episode_id),
            "run_index": int(run_index),
            "target_label": str(label),
            "llm_answer": _jsonable(llm_answer),
            "room": str(room),
            "fusion_threshold": float(fusion_threshold),
            "detector": _jsonable(detector_cfg),
            "ground_truth_goals": _jsonable(ground_truth_goals or []),
            "ground_truth_match_distance_m": GROUND_TRUTH_MATCH_DISTANCE_M,
            "ground_truth_semantic_overlap": GROUND_TRUTH_SEMANTIC_OVERLAP,
        }
        self._poses.append(tuple(float(v) for v in start_pose))
        self._append_frames(start_rgb, None)

    def log_step(
        self,
        step,
        action,
        pose,
        camera_pitch,
        rgb_raw=None,
        rgb_annotated=None,
        score_list=None,
        label_list=None,
        itm=None,
        distance_to_goal=None,
        final_state=None,
        expl_result=None,
        object_fusion=None,
        object_masks=None,
        detection_world_centroids=None,
        detection_semantic_instances=None,
        verification=None,
        habitat_pose=None,
    ):
        """Record one simulator step. ``verification``: the gate's events since the last step, or None."""
        if not self._active:
            return

        scores = list(score_list or [])
        labels = list(label_list or [])
        masks = list(object_masks or [])

        mask_names = self._encode_masks(step, masks)

        detections = [
            {"score": float(s), "label_idx": int(l)} for s, l in zip(scores, labels)
        ]
        for index, centroid in enumerate(detection_world_centroids or []):
            if index < len(detections) and centroid is not None:
                detections[index]["world_centroid"] = [float(value) for value in centroid]
        for index, instances in enumerate(detection_semantic_instances or []):
            if index < len(detections) and instances is not None:
                detections[index]["semantic_instances"] = _jsonable(instances)
        for idx, name in enumerate(mask_names):
            if idx < len(detections):
                detections[idx]["mask"] = name

        planner_commit = (
            _planner_commit_snapshot(
                object_fusion,
                detections,
                self._header.get("ground_truth_goals", []),
                GROUND_TRUTH_MATCH_DISTANCE_M,
                GROUND_TRUTH_SEMANTIC_OVERLAP,
            )
            if final_state == 1
            else None
        )
        self._steps.append(
            {
                "step": int(step),
                "action": int(action),
                "pose": [float(v) for v in pose],
                "habitat_pose": _jsonable(habitat_pose),
                "camera_pitch": float(camera_pitch),
                "itm": None if itm is None else float(itm),
                "distance_to_goal": (
                    None if distance_to_goal is None else float(distance_to_goal)
                ),
                "num_detections": len(detections),
                "detections": detections,
                "final_state": None if final_state is None else int(final_state),
                "expl_result": None if expl_result is None else int(expl_result),
                "object_fusion": object_fusion,
                "planner_commit": planner_commit,
                "verification": _jsonable(verification),
            }
        )
        self._poses.append(tuple(float(v) for v in pose))
        self._append_frames(rgb_raw, rgb_annotated)

    def _encode_masks(self, step, masks):
        """PNG-encode this step's detector masks, returning their filenames."""
        if not masks:
            return []
        if len(self._rgb) >= MAX_BUFFERED_STEPS:
            return []

        names = []
        for idx, mask in enumerate(masks):
            if mask is None:
                continue
            arr = np.asarray(mask)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            ok, buf = cv2.imencode(".png", arr.astype(np.uint8))
            if not ok:
                continue
            name = f"{int(step):06d}_{idx}.png"
            self._masks.append((name, buf.tobytes()))
            names.append(name)
        return names

    def _append_frames(self, rgb_raw, rgb_annotated):
        """JPEG-encode frames now so the buffer holds bytes, not arrays."""
        if len(self._rgb) >= MAX_BUFFERED_STEPS:
            self._dropped_frames += 1
            return
        self._rgb.append(self._encode(rgb_raw))
        self._rgb_annot.append(self._encode(rgb_annotated))

    def _encode(self, rgb):
        if rgb is None:
            return None
        bgr = np.asarray(rgb)[:, :, ::-1]
        ok, buf = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        return buf.tobytes() if ok else None

    def finish(self, result_text, metrics):
        """Close the episode, append its summary and write the record. Returns the record directory."""
        if not self._active:
            return None

        summary = self._build_summary(result_text, metrics)
        self._append_summary(summary)

        record_dir = self._write_record(summary, metrics)

        self._reset_buffers()
        return record_dir

    def _build_summary(self, result_text, metrics):
        summary = {
            "run_index": self._header.get("run_index"),
            "scene": self._header.get("scene"),
            "episode_id": self._header.get("episode_id"),
            "target_label": self._header.get("target_label"),
            "result": result_text,
            "count_steps": len(self._steps),
            "elapsed_s": round(time.time() - self._start_wall, 2),
            "fusion_threshold": self._header.get("fusion_threshold"),
            "planner": self.planner_cfg,
        }
        for key in (
            "success",
            "spl",
            "soft_spl",
            "distance_to_goal",
            "pass_object",
            "near_object",
            "final_state",
            "expl_result",
            "verification",
        ):
            if key in metrics:
                summary[key] = _jsonable(metrics[key])
        commits = [entry.get("planner_commit") for entry in self._steps]
        instance_commits = [
            commit for commit in commits if commit and commit.get("ground_truth_instance")
        ]
        if instance_commits:
            summary["commit_ground_truth"] = instance_commits[-1]["ground_truth_instance"]
        geometry_commits = [
            commit for commit in commits if commit and commit.get("ground_truth_geometry")
        ]
        if geometry_commits:
            summary["commit_ground_truth_geometry"] = geometry_commits[-1]["ground_truth_geometry"]
        return summary

    def _append_summary(self, summary):
        try:
            os.makedirs(os.path.dirname(self.summary_path) or ".", exist_ok=True)
            with open(self.summary_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary) + "\n")
        except Exception as exc:
            print(f"[EpisodeRecorder] failed to append summary: {exc}")

    def _record_dir(self, result_text):
        name = "epi{run}_{scene}_{eid}_{label}".format(
            run=self._header["run_index"],
            scene=self._header["scene"],
            eid=self._header["episode_id"],
            label=slugify_label(self._header["target_label"]),
        )
        return os.path.join(self.records_dir, result_dirname(result_text), name)

    def _write_record(self, summary, metrics):
        record_dir = self._record_dir(summary["result"])
        os.makedirs(record_dir, exist_ok=True)

        meta = dict(self._header)
        meta.update(summary)
        meta["planner"] = self.planner_cfg
        meta["dropped_frames"] = self._dropped_frames
        meta["metrics"] = _jsonable(dict(metrics))
        with open(os.path.join(record_dir, "meta.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)

        with open(os.path.join(record_dir, "steps.jsonl"), "w", encoding="utf-8") as handle:
            for entry in self._steps:
                handle.write(json.dumps(entry) + "\n")

        poses = np.asarray(self._poses, dtype=np.float32).reshape(-1, 3)
        np.save(os.path.join(record_dir, "trajectory.npy"), poses)

        rgb, annot = self._rgb, self._rgb_annot
        last = len(rgb) - FRAMES_LAST
        rgb = [f if k >= last or (k and self._steps[k - 1]["num_detections"]) else None
               for k, f in enumerate(rgb)]
        last = len(annot) - FRAMES_LAST
        annot = [f if k >= last else None for k, f in enumerate(annot)]
        self._write_frames(record_dir, "rgb", rgb)
        self._write_frames(record_dir, "rgb_annot", annot)
        self._write_masks(record_dir)

        return record_dir

    def _write_masks(self, record_dir):
        """Write the buffered detector masks under masks/."""
        if not self._masks:
            return
        target = os.path.join(record_dir, "masks")
        os.makedirs(target, exist_ok=True)
        for name, payload in self._masks:
            with open(os.path.join(target, name), "wb") as handle:
                handle.write(payload)

    @staticmethod
    def _write_frames(record_dir, subdir, frames):
        if not any(frame is not None for frame in frames):
            return
        target = os.path.join(record_dir, subdir)
        os.makedirs(target, exist_ok=True)
        for idx, frame in enumerate(frames):
            if frame is None:
                continue
            with open(os.path.join(target, f"{idx:06d}.jpg"), "wb") as handle:
                handle.write(frame)
