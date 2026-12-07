"""
ROS 1 interface of the gate's evaluation loop (habitat_evaluation.py).

Owns every topic the perception gate adds on the simulator side: the planner's fusion snapshots, verification
requests / results, StepActions, and the lockstep switch (plan_env/lockstep.h). The upstream handshake with the
planner (/habitat/state, /ros/state, observations) stays in habitat_evaluation.py as upstream wrote it.
"""

import time
from copy import deepcopy

import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import Int32

from plan_env.msg import (
    LockstepSwitch,
    ObjectFusionState,
    StepAction,
    StepObservation,
    VerificationRequest,
    VerificationResult,
)

from habitat2ros.habitat_publisher import make_step_messages
from params import FINAL_RESULT, EXPL_RESULT


class GateNode:
    def __init__(self, ros_pub, lockstep_gate):
        """ros_pub: habitat_publisher.ROSPublisher (its cv bridge builds the step messages). lockstep_gate: the gate's
        phases run in lockstep (GATE_STEP=lockstep); the planner was launched with gate_lockstep to match."""
        self.ros_pub = ros_pub
        self.lockstep_gate = lockstep_gate
        self.lockstep = False      # live: StepObservations instead of the async topics
        self.accepted = False      # a verdict accepted something this episode (lockstep then stays on to the end)
        self.object_fusion = None  # latest /object/fusion_state snapshot (dict)
        self.verification_request = None
        self.last_verification_seq = 0
        self.verification_seq_floor = 0
        self.step_action = None    # latest /habitat/step_action (dict)
        self.global_action = None  # its action, taken by the loop
        self.lockstep_ack = None
        self.verification_result_pub = rospy.Publisher("/object/verification_result", VerificationResult, queue_size=10)
        rospy.Subscriber("/object/fusion_state", ObjectFusionState, self.object_fusion_callback, queue_size=10)
        rospy.Subscriber("/object/verification_request", VerificationRequest, self.verification_request_callback, queue_size=10)
        rospy.Subscriber("/habitat/step_action", StepAction, self.step_action_callback, queue_size=10)
        if lockstep_gate:
            self.step_obs_pub = rospy.Publisher("/habitat/step_observation", StepObservation, queue_size=100)
            self.action_finish_step_pub = rospy.Publisher("/habitat/action_finish_step", Int32, queue_size=10)
            self.lockstep_pub = rospy.Publisher("/habitat/lockstep", LockstepSwitch, queue_size=10)
            rospy.Subscriber("/ros/lockstep_ack", LockstepSwitch, self.lockstep_ack_callback, queue_size=10)

    def start_episode(self):
        self.object_fusion = None
        self.verification_request = None
        self.step_action = None
        self.global_action = None
        self.lockstep = False
        self.accepted = False

    def object_fusion_callback(self, msg):
        self.object_fusion = {
            "update_seq": int(msg.update_seq),
            "min_confidence": float(msg.min_confidence),
            "min_observation_num": int(msg.min_observation_num),
            "clusters": [
                {
                    "id": int(msg.ids[i]),
                    "best_label": int(msg.best_labels[i]),
                    "confidence": float(msg.confidences[i]),
                    "observation_num": int(msg.observation_nums[i]),
                    "centroid": [float(msg.centroids_x[i]), float(msg.centroids_y[i])],
                    "is_confident": bool(msg.is_confident[i]),
                    "verification": int(msg.verification[i]) if i < len(msg.verification) else 0,
                }
                for i in range(len(msg.ids))
            ],
        }

    def verification_request_callback(self, msg):
        """Latch the planner's request. Its seq never resets, so one from before this episode is dropped."""
        if msg.seq <= self.verification_seq_floor:
            print(f"[verification] dropping stale request seq={msg.seq}")
            return
        self.last_verification_seq = max(self.last_verification_seq, int(msg.seq))
        self.verification_request = {
            "seq": int(msg.seq),
            "cluster_id": int(msg.cluster_id),
            "centroid_x": float(msg.centroid_x),
            "centroid_y": float(msg.centroid_y),
            "confidence": float(msg.confidence),
            "observation_num": int(msg.observation_num),
            "expl_result": int(msg.expl_result),
            "at_stop": bool(msg.at_stop),
            "fusion_seq": int(msg.fusion_seq),
            # an approach re-request (perception gate state 3; 0: ordinary request)
            "approach_id": int(msg.approach_id),
            "viewpoint_status": int(msg.viewpoint_status),
            "viewpoint_x": float(msg.viewpoint_x),
            "viewpoint_y": float(msg.viewpoint_y),
            "approach_steps": int(msg.approach_steps),
        }

    def start_verification_episode(self):
        """Forget requests from earlier episodes (call once the planner is ready)."""
        self.verification_request = None
        self.verification_seq_floor = self.last_verification_seq

    def step_action_callback(self, msg):
        self.step_action = {
            "action": int(msg.action),
            "step": int(msg.step),
            "fusion_seq": int(msg.fusion_seq),
            "final_state": int(msg.final_state),
            "expl_result": int(msg.expl_result),
            "target_cluster_id": int(msg.target_cluster_id),
            "target_x": float(msg.target_x),
            "target_y": float(msg.target_y),
            "target_accepted": bool(msg.target_accepted),
        }
        self.global_action = int(msg.action)

    # ------------------------------------------------------------------ lockstep (plan_env/lockstep.h)

    def lockstep_ack_callback(self, msg):
        self.lockstep_ack = (bool(msg.lockstep), int(msg.step))

    def set_lockstep(self, on, step, timeout=60.0):
        """Switch the planner into lockstep (it adopts ``step`` as its last integrated step) or back to async (barrier:
        it must have integrated ``step``, its last lockstep step), and return once it has echoed the switch. No-op
        for GATE_STEP=async or when already there."""
        if not self.lockstep_gate or on == self.lockstep:
            return
        self.lockstep_ack = None
        self.lockstep_pub.publish(LockstepSwitch(lockstep=on, step=int(step)))
        deadline = time.time() + timeout
        while self.lockstep_ack != (on, int(step)):
            if time.time() > deadline:
                raise RuntimeError(f"[lockstep] planner did not confirm lockstep={on} at step {step} in {timeout:.0f} s")
            time.sleep(0.01)
        self.lockstep = on

    def publish_step_observation(self, step, observations, itm=None, clouds=None, reopen=()):
        """Everything the planner's map needs from one executed step, in one message."""
        msg = StepObservation()
        msg.step = int(step)
        msg.depth, msg.odom, msg.camera_pose = make_step_messages(self.ros_pub.bridge, rospy.Time.now(), observations)
        msg.has_itm = itm is not None
        msg.itm_score = float(itm) if itm is not None else -1.0
        msg.has_clouds = clouds is not None
        if clouds is not None:
            msg.clouds = clouds
        msg.reopen_cluster_ids = [int(c) for c in reopen]
        self.step_obs_pub.publish(msg)

    def wait_for_fusion(self, seq, timeout=60.0):
        """Wait until the planner's fusion snapshot numbered ``seq`` has arrived, so the gate and the recorder see the
        snapshot the planner acted on."""
        deadline = time.time() + timeout
        while seq > 0 and (self.object_fusion is None or self.object_fusion["update_seq"] < seq):
            if time.time() > deadline:
                raise RuntimeError(f"[lockstep] fusion snapshot {seq} did not arrive in {timeout:.0f} s")
            time.sleep(0.01)

    def publish_verification_result(self, seq, cluster_id, state, approach=None, resume_step=0):
        """Answer a request (state 1 accept, -1 reject, 2 defer, 3 approach ``approach``:
        ``VerificationGate.pending_approach``) or reopen a cluster (state 0). ``resume_step``: the verdict comes after an
        approach the gate drove itself, ending at that step."""
        if int(state) == 1:
            self.accepted = True   # after an accept the episode stays in lockstep (no hand-back)
        msg = VerificationResult()
        msg.seq = int(seq)
        msg.cluster_id = int(cluster_id)
        msg.state = int(state)
        if approach is not None:
            msg.approach_id = int(approach["approach_id"])
            msg.object_x = float(approach["object"][0])
            msg.object_y = float(approach["object"][1])
            msg.camera_x = float(approach["camera"][0])
            msg.camera_y = float(approach["camera"][1])
            msg.max_steps = int(approach["max_steps"])
        msg.resume_step = int(resume_step)
        self.verification_result_pub.publish(msg)
