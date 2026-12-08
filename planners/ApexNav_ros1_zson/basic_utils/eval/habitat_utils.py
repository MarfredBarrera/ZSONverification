"""Pose and semantic-instance helpers of the evaluation loop (no ROS or habitat imports)."""

import numpy as np


def agent_world_pose(observations):
    """Agent pose in the planner's world frame as (x, y, yaw)."""
    gps = observations["gps"]
    compass = observations["compass"]
    yaw = float(np.asarray(compass).reshape(-1)[0])
    return float(-gps[2]), float(-gps[0]), yaw


def episode_goal_positions_in_planner_frame(episode):
    """Project Habitat goal positions into the planner's episodic XY frame."""
    start = np.asarray(episode.start_position, dtype=np.float64)
    quat = np.asarray(episode.start_rotation, dtype=np.float64)
    if start.shape != (3,) or quat.shape != (4,):
        return []
    quat /= np.linalg.norm(quat)
    qvec, qw = quat[:3], quat[3]
    inverse_qvec = -qvec

    def rotate_into_start_frame(vector):
        return (
            2.0 * np.dot(inverse_qvec, vector) * inverse_qvec
            + (qw * qw - np.dot(inverse_qvec, inverse_qvec)) * vector
            + 2.0 * qw * np.cross(inverse_qvec, vector)
        )

    goals = []
    for index, goal in enumerate(getattr(episode, "goals", ())):
        position = getattr(goal, "position", None)
        if position is None:
            continue
        local = rotate_into_start_frame(
            np.asarray(position, dtype=np.float64) - start
        )
        goal_info = {
            "goal_index": index,
            "planner_position": [float(-local[2]), float(-local[0])],
            "habitat_position": [float(value) for value in position],
        }
        object_id = getattr(goal, "object_id", None)
        if object_id is not None:
            goal_info["object_id"] = str(object_id)
        goals.append(goal_info)
    return goals


def semantic_instances_for_masks(semantic, masks):
    """Per-instance pixel counts of the semantic IDs beneath each detector mask."""
    if semantic is None:
        return [None] * len(masks or [])
    semantic = np.asarray(semantic).squeeze()
    if semantic.ndim != 2:
        return [None] * len(masks or [])

    summaries = []
    for mask in masks or []:
        binary = np.asarray(mask).squeeze().astype(bool)
        if binary.shape != semantic.shape or not binary.any():
            summaries.append(None)
            continue
        values = semantic[binary]
        values = values[values > 0]
        if not len(values):
            summaries.append([])
            continue
        ids, counts = np.unique(values, return_counts=True)
        order = np.argsort(counts)[::-1]
        summaries.append([
            {"id": str(int(ids[index])), "pixels": int(counts[index])}
            for index in order
        ])
    return summaries
