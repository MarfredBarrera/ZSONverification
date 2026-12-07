"""
Habitat ObjectNav Evaluation Script for HM3D/MP3D Datasets (ROS1 ApexNav + the ZSON perception gate)

Upstream's evaluation loop (observations, ITM, detections, ACTION_FINISH handshake with the planner), extended with the
verification gate (nav.gate in ZSONverification, on PYTHONPATH). With verification.enabled false this is upstream's
behaviour: the gate, the recorder and the lockstep switch do nothing the planner can see.

Gate on: when the planner holds a target for verification (VerificationRequest) the loop answers it (gate.handle):
accept / reject, or insufficient -> the gate drives an approach itself (nav.gate.approach, MPPI) and then, with
NAV_SPLIT, the split navigator (nav.lastmile) replaces the planner's motion toward an accepted target.
Env GATE_STEP says how these phases are stepped:
    lockstep (default)  from the request until the planner explores again the simulator and planner strictly alternate:
                        one StepObservation per executed step, one StepAction per plan, a barrier at hand-back
                        (plan_env/lockstep.h). Exploration itself is upstream, asynchronous.
    async               nothing changes: the planner and the simulator keep running as upstream while the Verifier
                        works; the verdict and the approach act on whatever state they find.

Usage:
    python habitat_evaluation.py --dataset hm3dv2 test_epi_num=10 [verification.enabled=true ...]

Author: Zager-Zhang
"""

# Standard library imports
import argparse
import gzip
import json
import os
import signal
import time
from copy import deepcopy

# Third-party library imports
from hydra import initialize, compose
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from omegaconf import DictConfig, OmegaConf
from prettytable import PrettyTable
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Int32, Int32MultiArray, Float32MultiArray, Float64
import tqdm

# Habitat-related imports
import habitat
from habitat.config import read_write
from habitat.config.default import patch_config
from habitat.config.default_structured_configs import (
    CollisionsMeasurementConfig,
    FogOfWarConfig,
    HabitatSimSemanticSensorConfig,
    TopDownMapMeasurementConfig,
)
from habitat.sims.habitat_simulator.actions import HabitatSimActions

# ROS message imports
from plan_env.msg import MultipleMasksWithConfidence

# Local project imports
from basic_utils.eval.habitat_utils import (
    agent_world_pose,
    episode_goal_positions_in_planner_frame,
    semantic_instances_for_masks,
)
from basic_utils.failure_check.count_files import count_files_in_directory
from basic_utils.failure_check.failure_check import check_failure, is_on_same_floor
from basic_utils.object_point_cloud_utils.object_point_cloud import (
    get_object_point_cloud,
)
from basic_utils.record_episode.episode_recorder import EpisodeRecorder
from basic_utils.record_episode.read_record import read_record
from basic_utils.record_episode.write_record import write_record
from habitat2ros import habitat_publisher
from habitat2ros.eval_node import GateNode
from llm.answer_reader.answer_reader import read_answer
from params import HABITAT_STATE, ROS_STATE, ACTION, RESULT_TYPES, FINAL_RESULT, EXPL_RESULT, result_dirname
from vlm.Labels import MP3D_ID_TO_NAME
from vlm.utils.get_itm_message import get_itm_message_cosine
from vlm.utils.get_object_utils import get_object

ACTION_TO_HABITAT = {
    ACTION.MOVE_FORWARD: "move_forward",
    ACTION.TURN_LEFT: "turn_left",
    ACTION.TURN_RIGHT: "turn_right",
    ACTION.TURN_DOWN: "look_down",
    ACTION.TURN_UP: "look_up",
    ACTION.STOP: "stop",
}
PITCH_STEP = np.pi / 6.0   # camera pitch change of one look_up / look_down


def publish_int32(publisher, data):
    msg = Int32()
    msg.data = data
    publisher.publish(msg)


def publish_float64(publisher, data):
    msg = Float64()
    msg.data = data
    publisher.publish(msg)


def publish_int32_array(publisher, data_list):
    msg = Int32MultiArray()
    msg.data = data_list
    publisher.publish(msg)


def publish_float32_array(publisher, data_list):
    msg = Float32MultiArray()
    msg.data = data_list
    publisher.publish(msg)


def signal_handler(sig, frame):
    """Handle Ctrl+C signal for graceful shutdown"""
    print("Ctrl+C detected! Shutting down...")
    rospy.signal_shutdown("Manual shutdown")
    os._exit(0)


def publish_observations(event):
    """Timer callback to publish habitat observations and trigger messages"""
    global msg_observations, fusion_threshold
    global ros_pub, trigger_pub, confidence_threshold_pub
    tmp = deepcopy(msg_observations)
    ros_pub.habitat_publish_ros_topic(tmp)
    publish_float64(confidence_threshold_pub, fusion_threshold)
    trigger = PoseStamped()
    trigger_pub.publish(trigger)


def ros_action_callback(msg):
    global global_action
    global_action = msg.data


def ros_state_callback(msg):
    global ros_state
    ros_state = msg.data


def ros_final_state_callback(msg):
    global final_state
    final_state = msg.data


def ros_expl_result_callback(msg):
    global expl_result
    expl_result = msg.data


def _parse_dataset_arg():
    """Parse CLI to choose dataset and capture remaining Hydra overrides."""
    parser = argparse.ArgumentParser(
        description="Habitat ObjectNav Evaluation", add_help=True
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hm3dv1", "hm3dv2", "mp3d"],
        default="hm3dv2",
        help="Choose dataset: hm3dv1, hm3dv2 or mp3d (default: hm3dv2)",
    )
    # Keep unknown so users can still pass Hydra-style overrides (e.g., key=value)
    args, unknown = parser.parse_known_args()
    return args.dataset, unknown


# ---------------------------------------------------------------------------------------------------------------------
# Perception gate
# ---------------------------------------------------------------------------------------------------------------------

def habitat_agent_pose(sim):
    """Habitat agent position (x, y, z) and rotation quaternion (x, y, z, w), as the recorder logs it."""
    a = sim.get_agent_state()
    return {"position": [float(v) for v in a.position],
            "rotation": [float(a.rotation.x), float(a.rotation.y), float(a.rotation.z), float(a.rotation.w)]}


def build_verification_gate(cfg, video_output_path):
    """The perception gate, or None when verification.enabled is off. Raises when the Verifier is unreachable."""
    verification_cfg = cfg.get("verification", {})
    if not verification_cfg or not verification_cfg.get("enabled", False):
        return None
    from nav.gate.gate import VerificationGate

    rgb_sensor = OmegaConf.select(cfg, "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor")
    camera = OmegaConf.to_container(OmegaConf.create(
        {key: rgb_sensor.get(key) for key in ("hfov", "width", "height", "position")}), resolve=True)
    return VerificationGate(verification_cfg, video_output_path, camera=camera)


MIN_PLANNER_STEPS = 12   # the gate's planner gets at least this many actions after a native approach
# the planner's objects whose gate-undecided target the split navigator also drives to (final state SEARCH_OBJECT)
OBJECT_EXPLORATION = (EXPL_RESULT.SEARCH_BEST_OBJECT, EXPL_RESULT.SEARCH_OVER_DEPTH_OBJECT,
                      EXPL_RESULT.SEARCH_SUSPICIOUS_OBJECT, EXPL_RESULT.SEARCH_EXTREME)


def execute_step(env, gn, ctx, action, planned_action, count_steps, camera_pitch, label, room, llm_answer,
                 cld_with_score_msg, external_approach=False):
    """Execute one action and process its observation (ITM, detection, planner map, gate evidence, records), as
    upstream does per step. ``external_approach``: a step of an approach / level-off the gate drives itself (no
    ACTION_FINISH, no reopens). In lockstep (gn.lockstep) the planner's inputs go out as one StepObservation, in async
    as upstream's topics.
    Returns {observations, rgb, depth (m), target masks / centroids (label 0), pose, pass_object}."""
    global msg_observations
    gate = ctx["gate"]
    lockstep = gn.lockstep
    print(f"\n--------------Step: {count_steps}--------------")
    print(f"Finding [{label}]; Action: {action};")

    # Notify ROS system that action execution is starting
    publish_int32(ctx["state_pub"], HABITAT_STATE.ACTION_EXEC)

    observations = env.step(action)

    # Keep the untouched observation: get_object() below overwrites observations["rgb"] with the annotated image
    recorder = ctx["recorder"]
    rgb_raw = observations["rgb"].copy() if recorder.enabled and recorder.capture_rgb else None
    rgb_gate = (rgb_raw if rgb_raw is not None else observations["rgb"].copy()) if gate else None

    # Calculate ITM cosine similarity score
    cosine = get_itm_message_cosine(observations["rgb"], label, room)
    print(f"Target related room: {room}")
    print(f"ITM cosine similarity: {cosine:.3f}")
    if not lockstep:
        publish_float64(ctx["itm_score_pub"], cosine)

    # Detect objects in the current observation
    observations["rgb"], score_list, object_masks_list, label_list = get_object(
        label, observations["rgb"], ctx["detector_cfg"], llm_answer
    )
    detection_semantic_instances = semantic_instances_for_masks(observations.get("semantic"), object_masks_list)

    # Publish habitat observations to ROS
    observations["camera_pitch"] = camera_pitch
    msg_observations = deepcopy(observations)
    del observations["camera_pitch"]
    if not lockstep:
        ros_pub.habitat_publish_ros_topic(msg_observations)

    # Generate and publish object point clouds
    cld_with_score_msg.point_clouds, detection_world_centroids = get_object_point_cloud(
        ctx["cfg"], observations, object_masks_list, return_centroids=True)
    cld_with_score_msg.confidence_scores = score_list
    cld_with_score_msg.label_indices = label_list
    if not lockstep:
        ctx["cld_with_score_pub"].publish(cld_with_score_msg)
    step_pose = agent_world_pose(observations)

    # Keep target detections as verification evidence; a rejected cluster seen anew after the cooldown is reopened
    reopened = gate.observe(
        count_steps, rgb_gate, object_masks_list, label_list, score_list,
        detection_world_centroids, detection_semantic_instances, step_pose,
        camera_pitch, gn.object_fusion, external_approach=external_approach,
    ) if gate else []
    if ctx["nav_split"]:   # the split navigator's episode collision map, fed every step
        from nav.approach import scene
        pos_s, yaw_s, _ = scene.agent_pose(env.sim)
        ctx["collision_map"].update(
            np.asarray(observations["depth"], np.float32).squeeze() * ctx["max_depth"],
            action == HabitatSimActions.move_forward, pos_s, yaw_s)
    if lockstep:
        # The reopens ride with this step, so the planner applies them before it plans the next action
        gn.publish_step_observation(count_steps, msg_observations, itm=cosine, clouds=cld_with_score_msg,
                                    reopen=reopened)
    else:
        for cluster_id in reopened:
            gn.publish_verification_result(0, cluster_id, 0)

    info = env.get_metrics()

    recorder.log_step(
        step=count_steps,
        action=planned_action,
        pose=step_pose,
        camera_pitch=camera_pitch,
        rgb_raw=rgb_raw,
        rgb_annotated=observations["rgb"],
        score_list=score_list,
        label_list=label_list,
        itm=cosine,
        distance_to_goal=info["distance_to_goal"],
        final_state=final_state,
        expl_result=expl_result,
        object_fusion=gn.object_fusion,
        object_masks=object_masks_list,
        detection_world_centroids=detection_world_centroids,
        detection_semantic_instances=detection_semantic_instances,
        verification=gate.pop_events() if gate else None,
        habitat_pose=habitat_agent_pose(env.sim) if recorder.enabled else None,
    )

    # Track if agent has passed close to the target
    pass_object = 1 if info["distance_to_goal"] <= ctx["success_distance"] else 0

    target = [i for i, l in enumerate(label_list) if int(l) == 0]
    ctx["last_step"] = {
        "observations": observations, "rgb": rgb_gate,
        "depth": np.asarray(observations["depth"], np.float32).squeeze() * ctx["max_depth"],
        "masks": [object_masks_list[i] for i in target],
        "centroids": [detection_world_centroids[i] for i in target],
        "pose": step_pose, "pass_object": pass_object}

    # Notify ROS system that action execution is complete (not for a step of an approach the gate drives: the planner
    # is waiting for the verdict, and only integrates the step)
    if not external_approach:
        publish_int32(ctx["state_pub"], HABITAT_STATE.ACTION_FINISH)
        if lockstep:
            publish_int32(gn.action_finish_step_pub, count_steps)
    return ctx["last_step"]


def level_camera(env, gn, ctx, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg):
    """The gate's planners assume camera pitch 0 (ApexNav's pitch after its initial spin): look up / down until level.
    Returns (count_steps, camera_pitch, pass_object)."""
    passed = 0
    while abs(camera_pitch) > 1e-6 and count_steps < ctx["max_episode_steps"] - 1:
        planned = ACTION.TURN_UP if camera_pitch < 0 else ACTION.TURN_DOWN
        camera_pitch += PITCH_STEP if planned == ACTION.TURN_UP else -PITCH_STEP
        count_steps += 1
        out = execute_step(env, gn, ctx, getattr(HabitatSimActions, ACTION_TO_HABITAT[planned]), planned,
                           count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg,
                           external_approach=True)
        passed = max(passed, out["pass_object"])
    return count_steps, camera_pitch, passed


def run_split(env, gn, ctx, planned_action, count_steps):
    """NAV_SPLIT: while native heads for a gate-accepted target (or an object the gate has not decided), the split
    navigator's action (nav.lastmile.split) replaces its motion action."""
    from nav.lastmile.split import SplitNav
    gate = ctx["gate"]
    if ctx["split"] is None:
        ctx["split"] = SplitNav()
    native = ACTION_TO_HABITAT[planned_action]
    sa = gn.step_action
    target = {"cluster_id": sa["target_cluster_id"], "x": sa["target_x"], "y": sa["target_y"],
              "accepted": bool(sa["target_accepted"]),
              "heading_to_object": (sa["final_state"] == FINAL_RESULT.SEARCH_OBJECT
                                    and sa["expl_result"] in OBJECT_EXPLORATION),
              "log": {"final_state": int(sa["final_state"]), "expl_result": int(sa["expl_result"])}}
    override, info = ctx["split"].act(native, target, env.sim, ctx["last_step"]["pose"], gate,
                                      ctx["collision_map"].lmap)
    if gate.log_dir and info.get("scope"):
        os.makedirs(gate.log_dir, exist_ok=True)
        with open(os.path.join(gate.log_dir, "split.jsonl"), "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"step": count_steps, "native": native, "override": override, **info}, default=float) + "\n")
    if override is None:
        return planned_action
    return {v: k for k, v in ACTION_TO_HABITAT.items()}[override]


def run_gate_approach(env, gn, ctx, request, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg):
    """An approach driven by the gate (verification.approach_planner; nav.gate.approach): the planner is waiting for the
    verdict on ``request``. Each step goes through execute_step (detector, planner map, gate evidence, records) without
    ACTION_FINISH. Returns (state 1 / -1 / 2, count_steps, camera_pitch, pass_object, episode_over); 2 (deferred: the
    approach found no evidence) reaches the planner as a non-accept, so ApexNav drops the cluster and keeps exploring
    until the gate's re-check reopens it. After an accept ApexNav's own navigation goes on to the object."""
    from nav.gate.approach import LiveApproach
    gate = ctx["gate"]
    pending = gate.pending_approach(request["cluster_id"])
    run = gate.episode["run_index"]
    tag = f"epi{run}_c{request['cluster_id']}_s{count_steps}"
    log_dir = os.path.join(gate.log_dir, "approach", tag) if gate.log_dir else None
    start = time.time()
    count_steps, camera_pitch, passed = level_camera(env, gn, ctx, count_steps, camera_pitch, label, room,
                                                     llm_answer, cld_with_score_msg)
    native = int(request.get("approach_steps", 0) or 0) if int(request.get("approach_id", 0) or 0) else 0
    approach = LiveApproach(env.sim, gate.cfg["url"], gate.episode["target"], pending["object"],
                            min(max(pending["max_steps"] - native, MIN_PLANNER_STEPS),
                                ctx["max_episode_steps"] - 1 - count_steps),
                            gate.approach_planner, log_dir=log_dir, tag=tag,
                            bank=gate.approach_bank(request["cluster_id"]))
    last = ctx["last_step"]   # the request's frame: the last executed step
    frame = {"rgb": last["rgb"], "depth": last["depth"]}
    detections, pose = (last["masks"], last["centroids"]), last["pose"]
    while True:
        name = approach.step(frame["rgb"], frame["depth"], detections[0], detections[1], pose)
        if name is None:
            break
        planned = {"move_forward": ACTION.MOVE_FORWARD, "turn_left": ACTION.TURN_LEFT,
                   "turn_right": ACTION.TURN_RIGHT}[name]
        count_steps += 1
        out = execute_step(env, gn, ctx, getattr(HabitatSimActions, name), planned, count_steps, camera_pitch,
                           label, room, llm_answer, cld_with_score_msg, external_approach=True)
        passed = max(passed, out["pass_object"])
        frame = {"rgb": out["rgb"], "depth": out["depth"]}
        detections = (out["masks"], out["centroids"])
        pose = out["pose"]
        if env.episode_over:
            approach._forced("episode_over")
            break
    result = dict(approach.result, seconds=round(time.time() - start, 1))
    state = gate.finish_external_approach(request, count_steps, result, approach_log=log_dir)
    gate.remember_object(approach.object_points(), state)   # a later request for the same object inherits it
    print(f"[verification] gate approach ({gate.approach_planner}) cluster {request['cluster_id']}: "
          f"{result['status']} by {result['by']} after {result['actions']} actions")
    approach.close()
    return state, count_steps, camera_pitch, passed, env.episode_over


def request_frame(env, ctx):
    """The request frame for gate.same_as_decided: the last executed step's depth, target masks / centroids and the
    camera (sim frame)."""
    from nav.approach import scene
    last = ctx.get("last_step")
    if last is None:
        return None
    return {"depth": last["depth"], "masks": last["masks"], "centroids": last["centroids"],
            "cam": scene.camera(env.sim)}


def answer_request(env, gn, ctx, request, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg):
    """The gate's answer to a latched verification request: the verdict reaches the planner (it is held in
    WAIT_VERIFICATION). Returns (count_steps, camera_pitch, pass_object)."""
    gate = ctx["gate"]
    passed = 0
    gn.set_lockstep(True, count_steps)   # (GATE_STEP=lockstep: from the request through the verdict, approach, last mile)
    if gn.lockstep:
        gn.wait_for_fusion(request.get("fusion_seq", 0))
    handoff = gate.approach_handoff(request, ctx["last_step"])
    if handoff == "native":
        # a re-request of an approach ApexNav drives, object not yet close in view: keep approaching
        gn.publish_verification_result(request["seq"], request["cluster_id"], 3,
                                       gate.pending_approach(request["cluster_id"]))
        return count_steps, camera_pitch, passed
    if handoff == "planner":
        state = 3
    else:
        state = gate.handle(request, gn.object_fusion, count_steps, frame=request_frame(env, ctx))
        if state == 3 and not gate.approach_close(request, ctx["last_step"]):
            state = "native"   # far or out of view: ApexNav's object navigation gets close first
    if state == "native":
        gn.publish_verification_result(request["seq"], request["cluster_id"], 3,
                                       gate.pending_approach(request["cluster_id"]))
    elif state == 3:
        # the gate drives the approach itself and answers the request with its verdict; the planner integrates the
        # approach steps (lockstep) and replans from the new pose
        state, count_steps, camera_pitch, passed, stopped = run_gate_approach(
            env, gn, ctx, request, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg)
        if not stopped:
            gn.publish_verification_result(request["seq"], request["cluster_id"], state,
                                           resume_step=max(count_steps, 1))
    else:
        gn.publish_verification_result(request["seq"], request["cluster_id"], state)
    return count_steps, camera_pitch, passed


def check_planner_config(cfg, gate_on, step_mode):
    """The planner's launch flags (rosparam of exploration_node) must match this process's: both halves of the gate
    agree, or the planner never asks / waits for answers that never come. Returns the config for the records."""
    ns = "/exploration_node/"
    planner = {
        "object.fusion_type": rospy.get_param(ns + "object/fusion_type"),
        "object.min_observation_num": rospy.get_param(ns + "object/min_observation_num"),
        "object.use_observation": rospy.get_param(ns + "object/use_observation"),
        "verification.enabled": rospy.get_param(ns + "verification/enabled"),
        "verification.approach": rospy.get_param(ns + "verification/approach"),
        "gate_lockstep": rospy.get_param(ns + "gate_lockstep"),
    }
    want = {"verification.enabled": gate_on,
            "verification.approach": bool(gate_on and cfg.verification.approach),
            "gate_lockstep": gate_on and step_mode == "lockstep"}
    for key, value in want.items():
        if bool(planner[key]) != value:
            raise RuntimeError(f"{key} is {value} here but {planner[key]} in the planner (launch args)")
    planner["multiview_fusion"] = bool(
        planner["object.fusion_type"] == 1 and planner["object.use_observation"]
        and (planner["object.min_observation_num"] or 0) > 1)
    return planner


def main(cfg: DictConfig) -> None:
    global msg_observations, global_action, ros_state, fusion_threshold
    global ros_pub, trigger_pub, confidence_threshold_pub
    global final_state, expl_result

    # Load MP3D validation data for object category mapping
    with gzip.open(
        "data/datasets/objectnav/mp3d/v1/val/val.json.gz", "rt", encoding="utf-8"
    ) as f:
        val_data = json.load(f)
    category_to_coco = val_data.get("category_to_mp3d_category_id", {})
    id_to_name = {
        category_to_coco[cat]: MP3D_ID_TO_NAME[idx]
        for idx, cat in enumerate(category_to_coco)
    }

    start_time = time.time()

    final_state = 0
    expl_result = 0
    result_list = [0] * len(RESULT_TYPES)

    cfg = patch_config(cfg)

    # Extract configuration parameters
    video_output_path = cfg.video_output_path.format(split=cfg.habitat.dataset.split)
    if cfg.need_video:
        raise ValueError("need_video is not supported by the gate's evaluation (the recorder stores the run)")
    record_file_path = os.path.join(video_output_path, cfg.record_file_name)
    continue_path = os.path.join(video_output_path, cfg.continue_file_name)
    max_episode_steps = cfg.habitat.environment.max_episode_steps
    success_distance = cfg.habitat.task.measurements.success.success_distance

    detector_cfg = cfg.detector

    llm_cfg = cfg.llm
    llm_client = llm_cfg.llm_client
    llm_answer_path = llm_cfg.llm_answer_path
    llm_response_path = llm_cfg.llm_response_path

    # Single test parameters
    env_num_once = cfg.test_epi_num  # Which episode to test for single run
    flag_once = env_num_once != -1  # Whether to run single test

    # Create directories if they don't exist
    os.makedirs(os.path.dirname(llm_answer_path), exist_ok=True)
    os.makedirs(video_output_path, exist_ok=True)

    # Add top_down_map and collisions visualization
    with habitat.config.read_write(cfg):
        cfg.habitat.task.measurements.update(
            {
                "top_down_map": TopDownMapMeasurementConfig(
                    map_padding=3,
                    map_resolution=256,
                    draw_source=True,
                    draw_border=True,
                    draw_shortest_path=True,
                    draw_view_points=True,
                    draw_goal_positions=True,
                    draw_goal_aabbs=False,
                    fog_of_war=FogOfWarConfig(
                        draw=True,
                        visibility_dist=5.0,
                        fov=79,
                    ),
                ),
                "collisions": CollisionsMeasurementConfig(),
            }
        )
        # Instance IDs under the detector masks tell the recorder (and nav.eval.closer_attrib) whether a detection is the
        # goal object; the extra sensor does not touch the agent's observations
        cfg.habitat.simulator.agents.main_agent.sim_sensors.update(
            {"semantic_sensor": HabitatSimSemanticSensorConfig(height=480, width=640, position=[0.0, 0.88, 0.0], hfov=79)}
        )

    # Perception gate (None: gate off = upstream) and its stepping
    if cfg.get("verification", {}).get("enabled", False):
        with read_write(cfg):
            cfg.verification.max_consecutive_errors = 1   # a verification error aborts: never fail open
    gate = build_verification_gate(cfg, video_output_path)
    step_mode = os.environ.get("GATE_STEP", "lockstep")
    if step_mode not in ("lockstep", "async"):
        raise ValueError(f"GATE_STEP must be lockstep or async, not {step_mode}")
    nav_split = os.environ.get("NAV_SPLIT", "false").strip().lower() == "true"
    if nav_split and (gate is None or gate.approach_planner != "mppi_v15"):
        raise ValueError("NAV_SPLIT requires the perception gate with approach_planner=mppi_v15")
    if nav_split and cfg.habitat.simulator.habitat_sim_v0.allow_sliding:
        raise ValueError("NAV_SPLIT experiments require sliding disabled")
    recorder = EpisodeRecorder(cfg.get("record", {}), video_output_path)
    recorder.set_context(dataset="hm3dv2")

    env = habitat.Env(cfg)
    print("Environment creation successful")
    number_of_episodes = env.number_of_episodes

    # Read previous records and set initial values
    (
        num_total,
        num_success,
        spl_all,
        soft_spl_all,
        distance_to_goal_all,
        distance_to_goal_reward_all,
        last_time,
    ) = read_record(continue_path, flag_once)

    if num_total >= number_of_episodes:
        raise ValueError("Already finished all episodes.")

    pbar = tqdm.tqdm(total=env.number_of_episodes)

    env_count = num_total if not flag_once else env_num_once
    while env_count:
        pbar.update()
        env.current_episode = next(env.episode_iterator)
        env_count -= 1

    # Initialize ROS publishers, subscribers, and timers
    ros_pub = habitat_publisher.ROSPublisher()
    rospy.Subscriber("/habitat/plan_action", Int32, ros_action_callback, queue_size=10)
    rospy.Subscriber("/ros/state", Int32, ros_state_callback, queue_size=10)
    rospy.Subscriber("/ros/expl_state", Int32, ros_final_state_callback, queue_size=10)
    rospy.Subscriber("/ros/expl_result", Int32, ros_expl_result_callback, queue_size=10)
    state_pub = rospy.Publisher("/habitat/state", Int32, queue_size=10)
    trigger_pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
    itm_score_pub = rospy.Publisher("/blip2/cosine_score", Float64, queue_size=10)
    confidence_threshold_pub = rospy.Publisher(
        "/detector/confidence_threshold", Float64, queue_size=10
    )
    cld_with_score_pub = rospy.Publisher(
        "/detector/clouds_with_scores", MultipleMasksWithConfidence, queue_size=10
    )
    progress_pub = rospy.Publisher("/habitat/progress", Int32MultiArray, queue_size=10)
    record_pub = rospy.Publisher("/habitat/record", Float32MultiArray, queue_size=10)
    gn = GateNode(ros_pub, lockstep_gate=gate is not None and step_mode == "lockstep")

    ctx = {
        "cfg": cfg, "detector_cfg": detector_cfg, "recorder": recorder, "gate": gate, "nav_split": nav_split,
        "state_pub": state_pub, "itm_score_pub": itm_score_pub, "cld_with_score_pub": cld_with_score_pub,
        "max_episode_steps": max_episode_steps, "success_distance": success_distance,
        "sync_stall_timeout_s": float(cfg.get("sync_stall_timeout_s", 600.0)),
        "max_depth": float(cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth),
        "split": None, "collision_map": None, "last_step": None,
    }
    detector_cfg_plain = OmegaConf.to_container(cfg.detector, resolve=True)
    planner_cfg_read = False

    for epi in range(number_of_episodes - num_total):
        # Publish progress information
        publish_int32_array(progress_pub, [num_total, number_of_episodes])

        if flag_once:
            while env_count:
                env.current_episode = next(env.episode_iterator)
                env_count -= 1

        # Initialize episode variables
        pass_object = 0.0
        near_object = 0.0
        global_action = None
        gn.start_episode()
        cld_with_score_msg = MultipleMasksWithConfidence()
        count_steps = 0

        camera_pitch = 0.0
        observations = env.reset()
        ctx["split"] = None
        ctx["last_step"] = None
        if nav_split:
            from nav.approach import scene
            from nav.lastmile.collision_map import EpisodeCollisionMap
            ctx["collision_map"] = EpisodeCollisionMap(env.sim)
            pos_s, yaw_s, _ = scene.agent_pose(env.sim)
            ctx["collision_map"].update(np.asarray(observations["depth"], np.float32).squeeze() * ctx["max_depth"],
                                        False, pos_s, yaw_s)
        observations["camera_pitch"] = camera_pitch
        msg_observations = deepcopy(observations)
        del observations["camera_pitch"]
        label = env.current_episode.object_category

        # Convert object category to coco name format
        if label in category_to_coco:
            coco_id = category_to_coco[label]
            label = id_to_name.get(coco_id, label)

        # Get LLM answer and fusion threshold for the target object
        llm_answer, room, fusion_threshold = read_answer(
            llm_answer_path, llm_response_path, label, llm_client
        )
        # Opt-in: lower every per-class target confidence cutoff (min_confidence_ of object_map2d.cpp) by this much
        fusion_threshold -= float(os.environ.get("FUSION_THRESHOLD_DELTA", 0.0))

        run_index = env_num_once if flag_once else num_total
        recorder.start(
            scene_id=env.current_episode.scene_id,
            episode_id=env.current_episode.episode_id,
            run_index=run_index,
            label=label,
            llm_answer=llm_answer,
            room=room,
            fusion_threshold=fusion_threshold,
            detector_cfg=detector_cfg_plain,
            start_pose=agent_world_pose(observations),
            ground_truth_goals=episode_goal_positions_in_planner_frame(env.current_episode),
            start_rgb=observations["rgb"],
        )
        if gate:
            gate.start_episode(
                run_index=run_index,
                scene=env.current_episode.scene_id,
                episode_id=env.current_episode.episode_id,
                label=label,
                goal_object_ids=[getattr(goal, "object_id", None) for goal in env.current_episode.goals],
                max_episode_steps=max_episode_steps,
            )

        # Start publishing basic information and trigger messages
        pub_timer = rospy.Timer(rospy.Duration(0.25), publish_observations)

        print("Agent is waiting in the environment!!!")

        # Wait for ROS system to be ready
        rate = rospy.Rate(10)
        ros_state = ROS_STATE.INIT
        while ros_state == ROS_STATE.INIT or ros_state == ROS_STATE.WAIT_TRIGGER:
            if ros_state == ROS_STATE.INIT:
                print("Waiting for ROS to get odometry...")
            elif ros_state == ROS_STATE.WAIT_TRIGGER:
                print("Waiting for ROS trigger...")
            rate.sleep()

        # Stop timer publishing when starting action execution
        pub_timer.shutdown()
        gn.start_verification_episode()   # requests latched before the planner reset belong to the last episode

        if not planner_cfg_read:
            planner_cfg = check_planner_config(cfg, gate is not None, step_mode)
            if not gate:
                planner_cfg.pop("verification.approach")
            recorder.set_context(planner_cfg=planner_cfg)
            planner_cfg_read = True

        print("Agent is ready to go!!!!")

        rate = rospy.Rate(10)
        last_progress = time.time()
        while not rospy.is_shutdown() and not env.episode_over:
            # Perception gate: the planner holds its action until the cluster it selected is verified. Answer the
            # latched request; the loop takes no step meanwhile
            if gn.verification_request is not None:
                request, gn.verification_request = gn.verification_request, None
                count_steps, camera_pitch, passed = answer_request(
                    env, gn, ctx, request, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg)
                pass_object = max(pass_object, passed)
                last_progress = time.time()
                continue

            # Skip episode if target is not on the same floor
            is_feasible = 0
            for goal in env.current_episode.goals:
                height = goal.position[1]
                is_feasible += is_on_same_floor(
                    height=height, episode=env.current_episode
                )
            if not is_feasible:
                break

            # The planner's action: upstream's /habitat/plan_action, or with the gate its StepAction
            if gate:
                global_action = gn.global_action
                gn.global_action = None
            action = None
            if global_action is not None:
                if gate and gn.lockstep:
                    planned = gn.step_action
                    if planned["step"] != count_steps:
                        raise RuntimeError(
                            f"[lockstep] action planned from step {planned['step']}, expected {count_steps}")
                    gn.wait_for_fusion(planned["fusion_seq"])
                    # The FSM verdict the action was published with (-1: none yet)
                    if planned["final_state"] >= 0:
                        final_state = planned["final_state"]
                    if planned["expl_result"] >= 0:
                        expl_result = planned["expl_result"]
                    # hand-back: the gate is done with the target (the plan explores again). The planner planned from
                    # step ``count_steps``, so it has integrated every lockstep step: switch it back to async and
                    # execute this action asynchronously. After an accept there is no hand-back: the rest of the
                    # episode stays in lockstep, so the split navigator keeps acting even if the plan flickers
                    if planned["final_state"] == FINAL_RESULT.EXPLORE and not gn.accepted:
                        gn.set_lockstep(False, count_steps)
                last_progress = time.time()
                if count_steps == max_episode_steps - 1:
                    global_action = ACTION.STOP
                if (nav_split and gn.lockstep and count_steps != max_episode_steps - 1
                        and global_action in (ACTION.MOVE_FORWARD, ACTION.TURN_LEFT, ACTION.TURN_RIGHT)):
                    global_action = run_split(env, gn, ctx, global_action, count_steps)
                planned_action = global_action

                if global_action == ACTION.MOVE_FORWARD:
                    action = HabitatSimActions.move_forward
                elif global_action == ACTION.TURN_LEFT:
                    action = HabitatSimActions.turn_left
                elif global_action == ACTION.TURN_RIGHT:
                    action = HabitatSimActions.turn_right
                elif global_action == ACTION.TURN_DOWN:
                    action = HabitatSimActions.look_down
                    camera_pitch = camera_pitch - PITCH_STEP
                elif global_action == ACTION.TURN_UP:
                    action = HabitatSimActions.look_up
                    camera_pitch = camera_pitch + PITCH_STEP
                elif global_action == ACTION.STOP:
                    action = HabitatSimActions.stop

                global_action = None

            if action is None:
                if gn.lockstep and time.time() - last_progress > ctx["sync_stall_timeout_s"]:
                    raise RuntimeError(f"[lockstep] no action for step {count_steps + 1}: planner stalled")
                time.sleep(0.002)
                continue

            count_steps += 1
            out = execute_step(env, gn, ctx, action, planned_action, count_steps, camera_pitch, label, room,
                               llm_answer, cld_with_score_msg)
            pass_object = max(pass_object, out["pass_object"])
            if not gn.lockstep:
                rate.sleep()   # upstream's 10 Hz step pacing (the asynchronous phases only)

        # The planner must have integrated the last lockstep step before it resets (the barrier)
        gn.set_lockstep(False, count_steps)

        # Notify ROS system that current episode evaluation is complete
        publish_int32(state_pub, HABITAT_STATE.EPISODE_FINISH)

        # Collect evaluation metrics
        info = env.get_metrics()
        spl = info["spl"]
        soft_spl = info["soft_spl"]
        distance_to_goal = info["distance_to_goal"]
        distance_to_goal_reward = info["distance_to_goal_reward"]
        success = info["success"]

        # Check if agent got close to the target object
        if distance_to_goal <= success_distance:
            near_object = 1

        # Determine episode result
        if success == 1:
            num_success += 1
            result_text = "success"
        else:
            result_text = check_failure(
                env.current_episode,
                final_state,
                expl_result,
                count_steps,
                max_episode_steps,
                pass_object,
                near_object,
            )

        # Flush the buffered episode (before the flag_once break below: single-episode runs also produce a record)
        record_dir = recorder.finish(
            result_text,
            {
                "success": success,
                "spl": spl,
                "soft_spl": soft_spl,
                "distance_to_goal": distance_to_goal,
                "distance_to_goal_reward": distance_to_goal_reward,
                "pass_object": pass_object,
                "near_object": near_object,
                "final_state": final_state,
                "expl_result": expl_result,
                "task_number": num_total + 1,
                **({"verification": gate.finish_episode()} if gate else {}),
            },
        )
        if record_dir:
            print(f"Episode artifacts written to {record_dir}")

        # Update cumulative statistics
        num_total += 1
        spl_all += spl
        soft_spl_all += soft_spl
        distance_to_goal_all += distance_to_goal
        distance_to_goal_reward_all += distance_to_goal_reward

        scene_id = env.current_episode.scene_id
        episode_id = env.current_episode.episode_id
        time_spend = time.time() - start_time + last_time

        # Display average performance metrics
        table1 = PrettyTable(["Metric", "Average"])
        table1.add_row(["Average Success", f"{num_success/num_total * 100:.2f}%"])
        table1.add_row(["Average SPL", f"{spl_all/num_total * 100:.2f}%"])
        table1.add_row(["Average Soft SPL", f"{soft_spl_all/num_total * 100:.2f}%"])
        table1.add_row(
            ["Average Distance to Goal", f"{distance_to_goal_all/num_total:.4f}"]
        )
        print(table1)
        print(f"Episode {num_total} data written to {record_file_path}")
        print(f"Result: {result_text}")

        # Display total performance metrics
        table2 = PrettyTable(["Metric", "Total"])
        table2.add_row(["Total Success", f"{num_success}"])
        table2.add_row(["Total SPL", f"{spl_all:.2f}"])
        table2.add_row(["Total Soft SPL", f"{soft_spl_all:.2f}"])
        table2.add_row(["Total Distance to Goal", f"{distance_to_goal_all:.4f}"])

        if flag_once:
            break

        # Write results to record file
        write_record(
            scene_id,
            episode_id,
            table1,
            result_text,
            label,
            num_total,
            time_spend,
            record_file_path,
        )

        # Write results to continue file
        write_record(
            scene_id,
            episode_id,
            table2,
            result_text,
            label,
            num_total,
            time_spend,
            continue_path,
        )

        # Count files in each result category folder
        for i in range(len(RESULT_TYPES)):
            folder = result_dirname(RESULT_TYPES[i])  # Get current category (folder name)
            folder_path = os.path.join(video_output_path, folder)  # Build folder path
            file_count = count_files_in_directory(folder_path)  # Count files in folder
            result_list[i] = file_count

        # Publish comprehensive record data
        record_data = [
            num_success / num_total * 100,
            spl_all / num_total * 100,
            soft_spl_all / num_total * 100,
            distance_to_goal_all / num_total,
        ]
        record_data.extend(result_list)
        publish_float32_array(record_pub, record_data)

        pbar.update()
        env.current_episode = next(env.episode_iterator)
        rospy.sleep(0.1)  # wait a moment

    env.close()
    pbar.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    rospy.init_node("habitat_eval_node", anonymous=True)

    try:
        dataset, overrides = _parse_dataset_arg()
        cfg_name = f"habitat_eval_{dataset}"
        # Compose the chosen config and pass through extra Hydra overrides
        with initialize(version_base=None, config_path="config"):
            cfg = compose(config_name=cfg_name, overrides=overrides)
        main(cfg)
    except Exception as e:
        # (upstream prints only the message; the traceback tells where a gate error came from)
        import traceback
        traceback.print_exc()
        print(f"Unexpected error occurred: {e}")
        rospy.signal_shutdown("Shutdown due to error")
        os._exit(1)
