"""Habitat ObjectNav evaluation of ApexNav (ROS1) on HM3D-v2 with the optional verification gate.

Author: Zager-Zhang"""


# Standard library imports
import gzip
import json
import os
import signal
import sys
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
from std_msgs.msg import Int32, Float64

# Habitat-related imports
import habitat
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
from basic_utils.failure_check.failure_check import check_failure, is_on_same_floor
from basic_utils.object_point_cloud_utils.object_point_cloud import (
    get_object_point_cloud,
)
from basic_utils.record_episode.episode_recorder import EpisodeRecorder
from habitat2ros import habitat_publisher
from habitat2ros.eval_node import GateNode
from llm.answer_reader.answer_reader import read_answer
from params import HABITAT_STATE, ROS_STATE, ACTION, FINAL_RESULT, EXPL_RESULT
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
PITCH_STEP = np.pi / 6.0


def publish_int32(publisher, data):
    msg = Int32()
    msg.data = data
    publisher.publish(msg)


def publish_float64(publisher, data):
    msg = Float64()
    msg.data = data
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


MIN_PLANNER_STEPS = 12
OBJECT_EXPLORATION = (EXPL_RESULT.SEARCH_BEST_OBJECT, EXPL_RESULT.SEARCH_OVER_DEPTH_OBJECT,
                      EXPL_RESULT.SEARCH_SUSPICIOUS_OBJECT, EXPL_RESULT.SEARCH_EXTREME)


def execute_step(env, gn, ctx, action, planned_action, count_steps, camera_pitch, label, room, llm_answer,
                 cld_with_score_msg, external_approach=False):
    """Execute one action and process its observation; returns the step's frame, detections and pose."""
    global msg_observations
    gate = ctx["gate"]
    lockstep = gn.lockstep
    print(f"\n--------------Step: {count_steps}--------------")
    print(f"Finding [{label}]; Action: {action};")

    # Notify ROS system that action execution is starting
    publish_int32(ctx["state_pub"], HABITAT_STATE.ACTION_EXEC)

    observations = env.step(action)

    recorder = ctx["recorder"]
    rgb_raw = observations["rgb"].copy()
    rgb_gate = rgb_raw if gate else None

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
        ctx["cfg"], observations, object_masks_list)
    cld_with_score_msg.confidence_scores = score_list
    cld_with_score_msg.label_indices = label_list
    if not lockstep:
        ctx["cld_with_score_pub"].publish(cld_with_score_msg)
    step_pose = agent_world_pose(observations)

    reopened = gate.observe(
        count_steps, rgb_gate, object_masks_list, label_list, score_list,
        detection_world_centroids, detection_semantic_instances, step_pose,
        camera_pitch, gn.object_fusion, external_approach=external_approach,
    ) if gate else []
    if ctx["nav_split"]:
        from nav.approach import scene
        pos_s, yaw_s, _ = scene.agent_pose(env.sim)
        ctx["collision_map"].update(
            np.asarray(observations["depth"], np.float32).squeeze() * ctx["max_depth"],
            action == HabitatSimActions.move_forward, pos_s, yaw_s)
    if lockstep:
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
        habitat_pose=habitat_agent_pose(env.sim),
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

    # Notify ROS system that action execution is complete
    if not external_approach:
        publish_int32(ctx["state_pub"], HABITAT_STATE.ACTION_FINISH)
        if lockstep:
            publish_int32(gn.action_finish_step_pub, count_steps)
    return ctx["last_step"]


def level_camera(env, gn, ctx, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg):
    """Look up / down until the camera is level. Returns (count_steps, camera_pitch, pass_object)."""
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
    """NAV_SPLIT: the split navigator's action (nav.lastmile.split) replaces the planner's motion action."""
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
    """Drive the gate's approach for ``request`` while the planner waits for the verdict."""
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
    last = ctx["last_step"]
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
    gate.remember_object(approach.object_points(), state)
    print(f"[verification] gate approach ({gate.approach_planner}) cluster {request['cluster_id']}: "
          f"{result['status']} by {result['by']} after {result['actions']} actions")
    approach.close()
    return state, count_steps, camera_pitch, passed, env.episode_over


def request_frame(env, ctx):
    """The last executed step's depth, target masks / centroids and camera, for gate.same_as_decided."""
    from nav.approach import scene
    last = ctx.get("last_step")
    if last is None:
        return None
    return {"depth": last["depth"], "masks": last["masks"], "centroids": last["centroids"],
            "cam": scene.camera(env.sim)}


def answer_request(env, gn, ctx, request, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg):
    """Answer a latched verification request. Returns (count_steps, camera_pitch, pass_object)."""
    gate = ctx["gate"]
    passed = 0
    gn.set_lockstep(True, count_steps)
    gn.wait_for_fusion(request.get("fusion_seq", 0))
    handoff = gate.approach_handoff(request, ctx["last_step"])
    if handoff == "native":
        gn.publish_verification_result(request["seq"], request["cluster_id"], 3,
                                       gate.pending_approach(request["cluster_id"]))
        return count_steps, camera_pitch, passed
    if handoff == "planner":
        state = 3
    else:
        state = gate.handle(request, gn.object_fusion, count_steps, frame=request_frame(env, ctx))
        if state == 3 and not gate.approach_close(request, ctx["last_step"]):
            state = "native"
    if state == "native":
        gn.publish_verification_result(request["seq"], request["cluster_id"], 3,
                                       gate.pending_approach(request["cluster_id"]))
    elif state == 3:
        state, count_steps, camera_pitch, passed, stopped = run_gate_approach(
            env, gn, ctx, request, count_steps, camera_pitch, label, room, llm_answer, cld_with_score_msg)
        if not stopped:
            gn.publish_verification_result(request["seq"], request["cluster_id"], state,
                                           resume_step=max(count_steps, 1))
    else:
        gn.publish_verification_result(request["seq"], request["cluster_id"], state)
    return count_steps, camera_pitch, passed


def check_planner_config(gate_on):
    """Raise unless the planner's launch flags match this process's. Returns the planner config for the records."""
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
            "verification.approach": gate_on,
            "gate_lockstep": gate_on}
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

    final_state = 0
    expl_result = 0

    cfg = patch_config(cfg)

    # Extract configuration parameters
    video_output_path = cfg.video_output_path
    max_episode_steps = cfg.habitat.environment.max_episode_steps
    success_distance = cfg.habitat.task.measurements.success.success_distance

    detector_cfg = cfg.detector

    llm_answer_path = cfg.llm.llm_answer_path

    # Create directories if they don't exist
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
        cfg.habitat.simulator.agents.main_agent.sim_sensors.update(
            {"semantic_sensor": HabitatSimSemanticSensorConfig(height=480, width=640, position=[0.0, 0.88, 0.0], hfov=79)}
        )

    gate = build_verification_gate(cfg, video_output_path)
    nav_split = os.environ.get("NAV_SPLIT", "false").strip().lower() == "true"
    if nav_split and (gate is None or gate.approach_planner != "mppi_v15"):
        raise ValueError("NAV_SPLIT requires the perception gate with approach_planner=mppi_v15")
    if nav_split and cfg.habitat.simulator.habitat_sim_v0.allow_sliding:
        raise ValueError("NAV_SPLIT experiments require sliding disabled")
    recorder = EpisodeRecorder(video_output_path)

    env = habitat.Env(cfg)
    print("Environment creation successful")
    for _ in range(cfg.test_epi_num):
        env.current_episode = next(env.episode_iterator)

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
    gn = GateNode(ros_pub, lockstep_gate=gate is not None)

    ctx = {
        "cfg": cfg, "detector_cfg": detector_cfg, "recorder": recorder, "gate": gate, "nav_split": nav_split,
        "state_pub": state_pub, "itm_score_pub": itm_score_pub, "cld_with_score_pub": cld_with_score_pub,
        "max_episode_steps": max_episode_steps, "success_distance": success_distance,
        "sync_stall_timeout_s": float(cfg.get("sync_stall_timeout_s", 600.0)),
        "max_depth": float(cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth),
        "split": None, "collision_map": None, "last_step": None,
    }
    detector_cfg_plain = OmegaConf.to_container(cfg.detector, resolve=True)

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
    llm_answer, room, fusion_threshold = read_answer(llm_answer_path, label)

    run_index = cfg.test_epi_num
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
    gn.start_verification_episode()

    planner_cfg = check_planner_config(gate is not None)
    if not gate:
        planner_cfg.pop("verification.approach")
    recorder.set_planner_cfg(planner_cfg)

    print("Agent is ready to go!!!!")

    rate = rospy.Rate(10)
    last_progress = time.time()
    while not rospy.is_shutdown() and not env.episode_over:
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
                if planned["final_state"] >= 0:
                    final_state = planned["final_state"]
                if planned["expl_result"] >= 0:
                    expl_result = planned["expl_result"]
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
            rate.sleep()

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
    num_success = 0
    if success == 1:
        num_success = 1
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
            **({"verification": gate.finish_episode()} if gate else {}),
        },
    )
    if record_dir:
        print(f"Episode artifacts written to {record_dir}")

    table = PrettyTable(["Metric", "Average"])
    table.add_row(["Average Success", f"{num_success * 100:.2f}%"])
    table.add_row(["Average SPL", f"{spl * 100:.2f}%"])
    table.add_row(["Average Soft SPL", f"{soft_spl * 100:.2f}%"])
    table.add_row(["Average Distance to Goal", f"{distance_to_goal:.4f}"])
    print(table)
    print(f"Result: {result_text}")

    env.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    rospy.init_node("habitat_eval_node", anonymous=True)

    try:
        with initialize(version_base=None, config_path="config"):
            cfg = compose(config_name="habitat_eval_hm3dv2", overrides=sys.argv[1:])
        main(cfg)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Unexpected error occurred: {e}")
        rospy.signal_shutdown("Shutdown due to error")
        os._exit(1)
