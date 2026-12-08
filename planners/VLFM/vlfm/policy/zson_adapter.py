"""Verification gate adapter for VLFM (hooks observe, act, final in BaseObjectNavPolicy.act)."""
import json
import math
import os
import time
from typing import Any, Optional

import numpy as np
import torch

from vlfm.policy.habitat_policies import TorchActionIDs

ACTIONS = {"move_forward": TorchActionIDs.MOVE_FORWARD, "turn_left": TorchActionIDs.TURN_LEFT,
           "turn_right": TorchActionIDs.TURN_RIGHT}
NAMES = {1: "move_forward", 2: "turn_left", 3: "turn_right"}
MAX_EPISODE_STEPS = 500
MIN_PLANNER_STEPS = 12
MAX_CANDIDATES = 64
HIDDEN = object()
GATE_CFG = {"enabled": True}


class ZSONAdapter:
    def __init__(self, policy: Any) -> None:
        self.policy = policy
        self.url = os.environ["ZSON_VERIFIER_URL"]
        self.split_on = os.environ.get("NAV_SPLIT", "true").strip().lower() == "true"
        self.log_dir = os.path.join(os.environ["ZSOS_LOG_DIR"], "zson")
        self.gate = None
        self.sim = None
        self.started = True

    def reset(self) -> None:
        self.started = False

    @property
    def clusters(self):
        return self.policy._rec.clusters

    @property
    def last(self) -> dict:
        return self.policy._rec.last

    def _start(self, rgb: np.ndarray) -> None:
        from nav.approach import scene
        from nav.gate.gate import VerificationGate
        from nav.lastmile.collision_map import EpisodeCollisionMap
        p = self.policy
        if self.gate is None:
            camera = {"hfov": math.degrees(p._camera_fov), "width": rgb.shape[1], "height": rgb.shape[0]}
            self.gate = VerificationGate({**GATE_CFG, "url": self.url, "log_dir": self.log_dir}, camera=camera)
        rec = p._rec
        ep = rec.episode
        self.run_index = rec.run_index
        self.gate.log_dir = os.path.join(rec.dir, "verification")
        self.gate.start_episode(self.run_index, ep.scene_id, ep.episode_id, p._target_object, rec.goal_ids, MAX_EPISODE_STEPS)
        self.collision_map = EpisodeCollisionMap(self.sim) if self.split_on else None
        self.split_nav = None
        self.native: Optional[dict] = None
        self.live = None
        self.seq = 0
        self.accepted_candidate = False
        self.prev_action = None
        self.scene = scene
        self.started = True

    def finish(self) -> dict:
        """Commit a running approach and return the gate's counts."""
        if self.live is not None:
            self.live["approach"]._forced("episode_over")
            self._finish_live(self.policy._num_steps)
        return self.gate.finish_episode()

    def observe(self) -> None:
        p, last = self.policy, self.last
        if not self.started:
            self._start(last["rgb"])
        ids = self.gate.observe(p._num_steps, last["rgb"], last["masks"], [0] * len(last["masks"]), last["scores"],
                                last["centroids"], last["semantic"], last["pose"], 0.0, self.clusters.fusion(),
                                external_approach=self.live is not None)
        if self.collision_map is not None:
            pos_s, yaw_s, _ = self.scene.agent_pose(self.sim)
            self.collision_map.update(last["depth"], self.prev_action == "move_forward", pos_s, yaw_s)
        self.new_views = set(ids)
        self._filter_object_map()

    def _hidden(self) -> set:
        from nav.gate.gate import DEFERRED, REJECTED
        return {c for c, s in self.gate.clusters.items() if s["state"] in (REJECTED, DEFERRED)}

    def _filter_object_map(self) -> None:
        """Drop the points of rejected / deferred clusters from the target cloud."""
        om, target = self.policy._object_map, self.policy._target_object
        hidden = self._hidden()
        if not hidden or not om.has_object(target) or not self.clusters.sums:
            return
        cloud = om.clouds[target]
        centres = np.array([self.clusters.centroid(i) for i in range(len(self.clusters.sums))])
        d = np.linalg.norm(cloud[:, None, :2] - centres[None], axis=2)
        keep = ~np.isin(d.argmin(1), list(hidden))
        if not keep.all():
            om.clouds[target] = cloud[keep]
            om.last_target_coord = None

    def act(self):
        """(action replacing VLFM's or None, VLFM's goal)."""
        p = self.policy
        self.accepted_candidate = False
        for _ in range(MAX_CANDIDATES):
            goal = p._get_target_object_location(p._observations_cache["robot_xy"])
            outcome = self._decide(goal)
            if outcome is not HIDDEN:
                return outcome, goal
        raise RuntimeError(f"more than {MAX_CANDIDATES} candidates hidden in one step")

    def _request(self, cid: int, **approach) -> dict:
        self.seq += 1
        return self.clusters.request(cid, self.seq, **approach)

    def _frame(self) -> dict:
        from nav.approach import scene
        return {"depth": self.last["depth"], "masks": self.last["masks"], "centroids": self.last["centroids"],
                "cam": scene.camera(self.sim)}

    def _verdict(self, request: dict):
        """"native" or the gate's state (3: LiveApproach drives)."""
        gate, last = self.gate, self.last
        handoff = gate.approach_handoff(request, last)
        if handoff == "native":
            return "native"
        if handoff == "planner":
            return 3
        state = gate.handle(request, self.clusters.fusion(), self.policy._num_steps, frame=self._frame())
        if state == 3 and not gate.approach_close(request, last):
            return "native"
        return state

    def _decide(self, goal: Optional[np.ndarray]):
        p, gate, n = self.policy, self.gate, self.policy._num_steps
        from nav.gate.gate import ACCEPTED, ARRIVED, ABORTED, DEFERRED, EARLY, REJECTED, UNVERIFIED
        if self.live is not None:
            return self._live_step(n)
        if self.native is not None:
            nat = self.native
            pending = gate.pending_approach(nat["cluster"])
            if nat["cluster"] in self.new_views:
                status = EARLY
            elif math.hypot(pending["object"][0] - self.last["pose"][0],
                            pending["object"][1] - self.last["pose"][1]) <= p._pointnav_stop_radius:
                status = ARRIVED
            elif n - nat["start"] >= pending["max_steps"]:
                status = ABORTED
            else:
                return p._pointnav(np.asarray(pending["object"]), stop=False)
            request = self._request(nat["cluster"], approach_id=pending["approach_id"], viewpoint_status=status,
                                    viewpoint_x=self.last["pose"][0], viewpoint_y=self.last["pose"][1],
                                    approach_steps=n - nat["start"])
            return self._after(nat["cluster"], request, self._verdict(request))
        if goal is None:
            return None
        cid = self.clusters.nearest(goal[:2])
        if cid is None:
            raise RuntimeError(f"VLFM has a target point cloud at {goal[:2]} but the gate has no cluster")
        state = gate.clusters.get(cid, {}).get("state", UNVERIFIED)
        if state == ACCEPTED:
            self.accepted_candidate = True
            return None
        if state in (REJECTED, DEFERRED):
            return self._hide()
        request = self._request(cid)
        return self._after(cid, request, self._verdict(request))

    def _hide(self):
        self._filter_object_map()
        return HIDDEN

    def _after(self, cid: int, request: dict, state):
        """Act on the verdict: native approach, LiveApproach, accept, or hide."""
        from nav.gate.gate import ACCEPTED
        n = self.policy._num_steps
        if state == "native":
            if self.native is None:
                self.native = {"cluster": cid, "start": n}
            pending = self.gate.pending_approach(cid)
            return self.policy._pointnav(np.asarray(pending["object"]), stop=False)
        self.native = None
        if state == 3:
            return self._live_start(cid, request, n)
        if state == ACCEPTED:
            self.accepted_candidate = True
            return None
        return self._hide()

    def _live_start(self, cid: int, request: dict, n: int):
        from nav.gate.approach import LiveApproach
        gate = self.gate
        pending = gate.pending_approach(cid)
        tag = f"epi{self.run_index}_c{cid}_s{n}"
        log_dir = os.path.join(gate.log_dir, "approach", tag)
        native = int(request.get("approach_steps", 0) or 0) if int(request.get("approach_id", 0) or 0) else 0
        approach = LiveApproach(self.sim, self.url, gate.episode["target"], pending["object"],
                                min(max(pending["max_steps"] - native, MIN_PLANNER_STEPS), MAX_EPISODE_STEPS - 1 - n),
                                gate.approach_planner, log_dir=log_dir, tag=tag, bank=gate.approach_bank(cid))
        self.live = {"approach": approach, "request": request, "start": time.time(), "log_dir": log_dir}
        return self._live_step(n)

    def _live_step(self, n: int):
        """The next LiveApproach action, or the outcome once it commits."""
        last = self.last
        name = self.live["approach"].step(last["rgb"], last["depth"], last["masks"], last["centroids"], last["pose"])
        if name is not None:
            return ACTIONS[name]
        from nav.gate.gate import ACCEPTED
        if self._finish_live(n) == ACCEPTED:
            self.accepted_candidate = True
            return None
        return self._hide()

    def _finish_live(self, n: int) -> int:
        live, gate = self.live, self.gate
        approach, request = live["approach"], live["request"]
        result = dict(approach.result, seconds=round(time.time() - live["start"], 1))
        state = gate.finish_external_approach(request, n, result, approach_log=live["log_dir"])
        gate.remember_object(approach.object_points(), state)
        print(f"[verification] gate approach ({gate.approach_planner}) cluster {request['cluster_id']}: "
              f"{result['status']} by {result['by']} after {result['actions']} actions")
        approach.close()
        self.live = None
        return state

    def final(self, action: torch.Tensor, goal: Optional[np.ndarray]) -> torch.Tensor:
        """Let the split navigator replace VLFM's motion action toward an accepted object."""
        native = NAMES.get(int(action.flatten()[0]))
        if self.split_on and goal is not None and self.accepted_candidate and native is not None:
            from nav.lastmile.split import SplitNav
            if self.split_nav is None:
                self.split_nav = SplitNav()
            cid = self.clusters.nearest(goal[:2])
            target = {"cluster_id": cid, "x": float(goal[0]), "y": float(goal[1]), "accepted": True,
                      "heading_to_object": False, "log": {}}
            override, info = self.split_nav.act(native, target, self.sim, self.last["pose"], self.gate,
                                                self.collision_map.lmap)
            with open(os.path.join(self.log_dir, "split.jsonl"), "a") as f:
                f.write(json.dumps({"run_index": self.run_index, "step": self.policy._num_steps, "native": native,
                                    "override": override, **info}, default=float) + "\n")
            if override is not None:
                action = ACTIONS[override]
        self.prev_action = NAMES.get(int(action.flatten()[0]))
        return action
