"""Python half of the perception gate (no ROS): judges a target cluster with the Verifier before the planner stops at it."""
import json
import math
import os
import time

import cv2
import numpy as np

from nav.gate import client
from nav.gate.ground_truth import semantic_goal_overlap, slugify_label
from nav.gate.evidence import MATCH_DISTANCE_M, EvidenceStore, mask_touches_border, view_quality

DEFAULTS = {"enabled": False, "url": None, "max_consecutive_errors": 3, "log_dir": "{video_output_path}/verification"}
TIMEOUT_S, PING_TIMEOUT_S = 120.0, 60.0
MAX_CHECKS, RECHECK_COOLDOWN_STEPS = 3, 25
RECHECK_MIN_DISTANCE_M, RECHECK_MIN_ANGLE_DEG = 1.0, 45.0
EVIDENCE_PER_CELL, MAX_EVIDENCE = 8, 256
GROUND_TRUTH_OVERLAP = 0.5
APPROACH_MAX_PER_CLUSTER, APPROACH_MAX_STEPS, APPROACH_EPISODE_STEPS = 2, 40, 120
APPROACH_MIN_CLOSER_M, APPROACH_MIN_ANGLE_DEG = 0.5, 30.0
MULTIVIEW_BANK, MULTIVIEW_SIBLING_M = 24, 0.5
APPROACH_PLANNER = "mppi_v15"
ACCEPTED, UNVERIFIED, REJECTED, DEFERRED, APPROACH = 1, 0, -1, 2, 3
NAMES = {ACCEPTED: "ACCEPTED", REJECTED: "REJECTED", DEFERRED: "DEFERRED", APPROACH: "APPROACH"}
ARRIVED, UNREACHABLE, ABORTED, EARLY = 1, 2, 3, 4
HANDOFF_M, HANDOFF_MATCH_M, HANDOFF_PX = 3.0, 1.0, 200
HANDOFF_SEEN_M = 1.0
STATUS_NAMES = {ARRIVED: "arrived", UNREACHABLE: "unreachable", ABORTED: "aborted", EARLY: "early"}
TRI_STATES = ("correct", "wrong", "insufficient")


def target_name(label):
    """The Verifier category of an ApexNav label ("table | desk" -> "table")."""
    return str(label).split("|")[0].strip().replace("_", " ")


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _bearing(camera, point):
    return math.atan2(point[1] - camera[1], point[0] - camera[0])


def _angle_between(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


class VerificationGate:
    """``cfg`` takes enabled, url, max_consecutive_errors, log_dir; ``camera`` ({hfov, width, height}) is logged per decision."""

    approach_planner = APPROACH_PLANNER

    def __init__(self, cfg=None, video_output_path=".", verify=None, ping=None, camera=None):
        unknown = set(cfg or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown verification settings: {sorted(unknown)}")
        self.cfg = {**DEFAULTS, **{k: v for k, v in dict(cfg or {}).items() if v is not None}}
        if not self.cfg["url"] and ping is None:
            raise ValueError("verification.url is required")
        self.log_dir = str(self.cfg["log_dir"]).format(video_output_path=video_output_path)
        self.camera = camera
        self._verify = verify or client.verify
        self.consecutive_errors = 0
        self.start_episode(-1, "", "", "")
        self.server = (ping or client.ping)(self.cfg["url"], timeout=PING_TIMEOUT_S)
        settings = self.server.get("settings") or {}
        self.selector = settings.get("selector")
        if self.selector != "jev_sam3":
            raise ValueError(f"the perception server must run --selector jev_sam3, not {self.selector!r}")
        os.makedirs(self.log_dir, exist_ok=True)
        print(f"[verification] gate ON: {self.cfg['url']} {json.dumps(self.server.get('settings'))}")


    def start_episode(self, run_index, scene, episode_id, label, goal_object_ids=(), max_episode_steps=None):
        self.max_episode_steps = None if max_episode_steps is None else int(max_episode_steps)
        self.episode = {"run_index": int(run_index), "scene": str(scene), "episode_id": str(episode_id),
                        "label": str(label), "target": target_name(label),
                        "goal_object_ids": [str(i) for i in goal_object_ids if i is not None]}
        self.evidence = EvidenceStore(MATCH_DISTANCE_M, EVIDENCE_PER_CELL, MAX_EVIDENCE)
        self.clusters, self.verdicts, self.events = {}, {}, []
        self.counts = {"requests": 0, "accepted": 0, "rejected": 0, "deferred": 0, "errors": 0}
        self.approach_steps_used = 0
        self.decided_objects = []

    def finish_episode(self):
        """The episode's decision counts."""
        return dict(self.counts)

    def pop_events(self):
        """Decisions and reopens since the last call, for the step record."""
        events, self.events = self.events, []
        return events or None


    def observe(self, step, rgb, masks, labels, scores, centroids, semantic_instances, pose,
                camera_pitch, fusion=None, external_approach=False):
        """Store this step's target detections; returns the cluster ids to reopen."""
        snapshot = {int(c["id"]): tuple(c["centroid"]) for c in (fusion or {}).get("clusters", [])}
        new = []
        for index, label in enumerate(labels or []):
            if int(label) != 0 or index >= len(masks) or centroids is None or index >= len(centroids):
                continue
            if centroids[index] is None:
                continue
            mask = (np.asarray(masks[index]).squeeze() > 0).astype(np.uint8)
            area = int(mask.sum())
            if not area:
                continue
            score = float(scores[index]) if scores is not None and index < len(scores) else None
            item = {"step": int(step), "index": index, "rgb": rgb, "mask": mask, "score": score,
                    "area_fraction": area / float(mask.size),
                    "quality": view_quality(score, area / float(mask.size), mask_touches_border(mask)),
                    "centroid": (float(centroids[index][0]), float(centroids[index][1])),
                    "camera": (float(pose[0]), float(pose[1])), "pitch": float(camera_pitch),
                    "semantic_instances": (semantic_instances[index] if semantic_instances is not None
                                           and index < len(semantic_instances) else None),
                    "clusters": snapshot}
            new.append(item)
            self.evidence.add(item)
        self._bank_views(new)
        if external_approach:
            return []
        return self._reopen(step, new, snapshot) + self._approach_views(step, new)

    def _novel(self, item, used):
        """True when ``item`` views its object from far enough or a different enough direction than every used view."""
        bearing = _bearing(item["camera"], item["centroid"])
        return all(_distance(item["camera"], u["camera"]) >= RECHECK_MIN_DISTANCE_M
                   or math.degrees(_angle_between(bearing, u["bearing"])) >= RECHECK_MIN_ANGLE_DEG
                   for u in used)

    def _reference(self, item, cluster_id, centroid, by_position=False):
        """Where ``item`` places the cluster: its centroid at the item's step, else ``centroid``."""
        if cluster_id < 0 or by_position:
            return centroid
        return item["clusters"].get(cluster_id, centroid)

    def _closer_to_other(self, item, cluster_id, distance):
        """True when another cluster (as of the item's step) is nearer the item than ``distance``."""
        return any(other != cluster_id and _distance(item["centroid"], c) < distance
                   for other, c in item["clusters"].items())

    def _reopen(self, step, new, snapshot):
        reopened = []
        for cluster_id, state in self.clusters.items():
            if (state["state"] not in (REJECTED, DEFERRED) or state["checks"] >= MAX_CHECKS
                    or step - state["last_step"] < RECHECK_COOLDOWN_STEPS):
                continue
            centroid = snapshot.get(cluster_id, state["centroid"])
            if any(_distance(item["centroid"], self._reference(item, cluster_id, centroid))
                   <= MATCH_DISTANCE_M and self._novel(item, state["used"]) for item in new):
                state["state"] = UNVERIFIED
                reopened.append(cluster_id)
                self.events.append({"event": "reopen", "cluster_id": cluster_id, "step": int(step)})
                print(f"[verification] cluster {cluster_id} reopened at step {step} (new view)")
        return reopened

    def select_evidence(self, cluster_id, centroid, by_position=False):
        """(evidence, match distance): the most readable view within the match distance, else the nearest within twice it."""
        used = self.clusters.get(cluster_id, {}).get("used", [])
        pool = list(self.evidence)
        if used:
            pool = [e for e in pool if self._novel(e, used)] or pool

        def distance(item):
            return _distance(item["centroid"], self._reference(item, cluster_id, centroid, by_position))

        if cluster_id >= 0 and not by_position:
            pool = [e for e in pool if not self._closer_to_other(e, cluster_id, distance(e))]
        matched = [e for e in pool if distance(e) <= MATCH_DISTANCE_M]
        if matched:
            best = max(matched, key=lambda e: (e["quality"], -distance(e)))
            return best, distance(best)
        near = [e for e in pool if distance(e) <= 2 * MATCH_DISTANCE_M]
        if near:
            best = min(near, key=distance)
            return best, distance(best)
        return None, None


    def remember_object(self, points, state):
        """Keep a decided object's points with its verdict so a later request for it inherits the verdict."""
        if state in (ACCEPTED, REJECTED) and points is not None and len(points) >= 3:
            self.decided_objects.append((np.asarray(points, np.float32), state))

    def same_as_decided(self, centroid, frame):
        """(state, IoU) of the most recent decided object whose outline matches a mask near ``centroid``, else None."""
        if not self.decided_objects or frame is None:
            return None
        from nav.approach.local_nav import track_mask
        from nav.gate.approach import associate
        c = np.asarray(centroid, float)
        masks = [np.asarray(m).squeeze() > 0 for m, p in zip(frame["masks"], frame["centroids"])
                 if p is not None and np.hypot(*(np.asarray(p[:2], float) - c)) <= HANDOFF_MATCH_M]
        if not masks:
            return None
        for points, state in reversed(self.decided_objects):
            outline = track_mask(points, frame["depth"], *frame["cam"])
            if not outline.any():
                continue
            best, ious = associate(masks, outline)
            if best is not None:
                return state, ious[best]
        return None

    def handle(self, request, fusion=None, step=0, frame=None):
        """Verify the requested cluster: 1 accept, -1 reject, 2 defer or 3 approach (``pending_approach`` has it)."""
        cluster_id = int(request["cluster_id"])
        centroid = (float(request["centroid_x"]), float(request["centroid_y"]))
        approach_id = int(request.get("approach_id", 0) or 0)
        self.counts["requests"] += 1
        record = {**{k: self.episode.get(k) for k in ("run_index", "scene", "episode_id", "label", "target")},
                  "step": int(step), "seq": int(request.get("seq", 0)),
                  "cluster": {"id": cluster_id, "centroid": list(centroid),
                              "confidence": float(request.get("confidence", 0.0)),
                              "observation_num": int(request.get("observation_num", 0))},
                  "expl_result": int(request.get("expl_result", -1)),
                  "at_stop": bool(request.get("at_stop", False)),
                  "server": self.server.get("settings"),
                  "camera": self.camera, "evidence": None, "verdict": None, "latency_s": None,
                  "error": None, "policy": None, "source": "server", "ground_truth": None}
        record.update(status=None, model=None, approach=None)
        state = None
        at_stop = bool(request.get("at_stop", False))
        if cluster_id >= 0:
            state = self.clusters.get(cluster_id)
            if state is None:
                state = self.clusters[cluster_id] = {"state": UNVERIFIED, "checks": 0, "last_step": int(step),
                                                     "used": [], "centroid": centroid, "approaches": 0,
                                                     "approach": None}
            state.update(checks=state["checks"] + (0 if approach_id else 1), last_step=int(step),
                         centroid=centroid)
            record["cluster"]["check"] = state["checks"]

        if approach_id:
            return self._approach_mismatch(record, request, state, approach_id)
        if state is not None and state.get("approach") is not None:
            print(f"[verification] cluster {cluster_id}: stale approach {state['approach']['id']} dropped")
            state["approach"] = None

        same = self.same_as_decided(centroid, frame)
        if same is not None:
            decided, iou = same
            record["policy"] = "same_as_accepted" if decided == ACCEPTED else "same_as_rejected"
            record["same_iou"] = round(float(iou), 3)
            return self._decide(record, decided, None, state)
        evidence, match = self.select_evidence(cluster_id, centroid, by_position=at_stop)
        if evidence is None:
            record["policy"] = "on_no_evidence=defer"
            return self._decide(record, REJECTED if at_stop else DEFERRED, None, state)
        return self._judge(record, evidence, match, state, step, at_stop)

    def _judge(self, record, evidence, match, state, step, at_stop):
        """Judge ``evidence`` with the server (or reuse the verdict of this exact view) and decide."""
        cluster_id = record["cluster"]["id"]
        record["evidence"] = {"step": evidence["step"], "index": evidence["index"], "score": evidence["score"],
                              "area_fraction": round(evidence["area_fraction"], 5),
                              "match_distance_m": round(match, 3), "camera": list(evidence["camera"]),
                              "centroid": list(evidence["centroid"]), "pitch": evidence["pitch"]}
        record["ground_truth"] = semantic_goal_overlap(
            evidence["semantic_instances"], self.episode.get("goal_object_ids", []),
            GROUND_TRUTH_OVERLAP)
        if state is not None:
            state["used"].append({"camera": evidence["camera"],
                                  "bearing": _bearing(evidence["camera"], evidence["centroid"]),
                                  "range": _distance(evidence["camera"], evidence["centroid"])})
        key = (evidence["step"], evidence["index"])
        if key in self.verdicts:
            record.update(source="cached", verdict=self.verdicts[key])
            return self._decide_three_way(record, record["verdict"], evidence, state, at_stop)

        start = time.time()
        try:
            reply = self._verify(self.cfg["url"], evidence["rgb"], evidence["mask"], self.episode["target"],
                                 request_id=f"epi{self.episode.get('run_index')}_c{cluster_id}_s{step}",
                                 timeout=TIMEOUT_S)
            verdict = reply["verdict"]
        except Exception as error:
            self.consecutive_errors += 1
            self.counts["errors"] += 1
            record.update(error=f"{type(error).__name__}: {error}",
                          policy=(f"{record['policy']}," if record["policy"] else "") + "on_error=reject",
                          latency_s=round(time.time() - start, 3))
            decided = self._decide(record, REJECTED, evidence, state)
            if self.consecutive_errors >= self.cfg["max_consecutive_errors"]:
                raise RuntimeError(f"perception server failed {self.consecutive_errors} times in a row "
                                   f"(last: {record['error']}); aborting rather than running ungated")
            return decided
        self.consecutive_errors = 0
        record.update(verdict=verdict, latency_s=round(time.time() - start, 3))
        self.verdicts[key] = verdict
        return self._decide_three_way(record, verdict, evidence, state, at_stop)

    def _decide_three_way(self, record, verdict, evidence, state, at_stop):
        """correct -> accept, wrong -> reject, insufficient -> approach (budget permitting), else reject."""
        status = verdict.get("status")
        if status not in TRI_STATES:
            raise RuntimeError(f"verdict without a three-way status: {status!r}")
        record.update(status=status, model=verdict.get("source"))
        if status == "correct":
            return self._decide(record, ACCEPTED, evidence, state)
        if status == "wrong":
            return self._decide(record, REJECTED, evidence, state)
        blocked = self._approach_blocked(record, state, at_stop)
        if blocked is not None:
            record["policy"] = f"insufficient,{blocked}"
            return self._decide(record, REJECTED, evidence, state)
        self._issue_approach(record, state, evidence)
        return self._decide(record, APPROACH, evidence, state)

    def _approach_remaining(self):
        return APPROACH_EPISODE_STEPS - self.approach_steps_used

    def _approach_steps_allowed(self, step):
        """Actions the next approach may take: its own, the episode's and the episode limit's remainder."""
        allowed = min(APPROACH_MAX_STEPS, self._approach_remaining())
        if self.max_episode_steps is not None:
            allowed = min(allowed, self.max_episode_steps - int(step) - 1)
        return allowed

    def _approach_blocked(self, record, state, at_stop):
        """Why an insufficient view cannot be approached (None: it can)."""
        if record["cluster"]["id"] < 0 or state is None:
            return "position"
        if at_stop:
            return "at_stop"
        if state["approaches"] >= APPROACH_MAX_PER_CLUSTER:
            return "cluster_budget"
        if min(APPROACH_MAX_STEPS, self._approach_remaining()) <= 0:
            return "episode_budget"
        if self._approach_steps_allowed(record["step"]) <= 0:
            return "episode_end"
        return None

    def _issue_approach(self, record, state, evidence):
        state["approaches"] += 1
        pending = {"id": state["approaches"], "issued_step": int(record["step"]),
                   "object": tuple(evidence["centroid"]), "camera": tuple(evidence["camera"]),
                   "max_steps": self._approach_steps_allowed(record["step"]), "early": None}
        state["approach"] = pending
        for item in sorted(self.evidence, key=lambda e: e["step"]):
            if self._bank_match(item, record["cluster"]["id"], pending) is not None:
                self._bank_add(state, item)
        record["approach"] = {"id": pending["id"], "issued": True, "object": list(pending["object"]),
                              "camera": list(pending["camera"]), "max_steps": pending["max_steps"]}
        self.events.append({"event": "approach", "cluster_id": record["cluster"]["id"], "approach": pending["id"],
                            "object": list(pending["object"]), "camera": list(pending["camera"]),
                            "max_steps": pending["max_steps"]})

    def pending_approach(self, cluster_id):
        """{approach_id, object, camera, max_steps} of the approach issued for ``cluster_id``, or None."""
        pending = self.clusters.get(int(cluster_id), {}).get("approach")
        if pending is None:
            return None
        return {"approach_id": pending["id"], "object": pending["object"], "camera": pending["camera"],
                "max_steps": pending["max_steps"]}

    def approach_close(self, request, last):
        """True when the gate's planner can take over the pending approach of the requested cluster now."""
        pending = self.clusters.get(int(request["cluster_id"]), {}).get("approach")
        if pending is None or last is None:
            return False
        obj = np.asarray(pending["object"], float)
        here = np.asarray(last["pose"][:2], float)
        if np.hypot(*(obj - here)) > HANDOFF_M:
            return False
        if np.hypot(*(np.asarray(pending["camera"], float) - here)) <= HANDOFF_SEEN_M:
            return True
        return any(c is not None and np.hypot(*(np.asarray(c[:2], float) - obj)) <= HANDOFF_MATCH_M
                   and int((np.asarray(m).squeeze() > 0).sum()) >= HANDOFF_PX
                   for m, c in zip(last["masks"], last["centroids"]))

    def approach_handoff(self, request, last):
        """For a re-request of the pending approach: "planner", "native" (keep approaching) or None (not such a re-request)."""
        approach_id = int(request.get("approach_id", 0) or 0)
        pending = self.clusters.get(int(request["cluster_id"]), {}).get("approach")
        if not approach_id or pending is None or pending["id"] != approach_id:
            return None
        status = int(request.get("viewpoint_status", 0))
        if status == EARLY and not self.approach_close(request, last):
            pending["early"] = None
            return "native"
        steps = int(request.get("approach_steps", 0) or 0)
        self.approach_steps_used += steps
        print(f"[verification] cluster {request['cluster_id']}: native approach {approach_id} "
              f"{STATUS_NAMES.get(status, status)} after {steps} steps -> {self.approach_planner}")
        return "planner"

    def approach_bank(self, cluster_id):
        """Every stored detection of the pending approach's object, to seed the gate's planner."""
        return list(self.clusters.get(int(cluster_id), {}).get("bank", []))

    def finish_external_approach(self, request, step, result, approach_log):
        """Log and apply the verdict of an approach the gate drove itself: ACCEPTED, REJECTED or DEFERRED."""
        cluster_id = int(request["cluster_id"])
        state = self.clusters.get(cluster_id)
        pending = state.get("approach") if state is not None else None
        steps = int(result.get("actions", 0))
        self.approach_steps_used += steps
        accept = bool(result.get("accept"))
        decided = ACCEPTED if accept else DEFERRED if result.get("status") == "undecided" or \
            result.get("end") == "stuck" else REJECTED
        verb = {ACCEPTED: "accept", REJECTED: "reject", DEFERRED: "defer"}[decided]
        if state is not None:
            state.update(approach=None, last_step=int(step))
        record = {**{k: self.episode.get(k) for k in ("run_index", "scene", "episode_id", "label", "target")},
                  "step": int(step), "seq": int(request.get("seq", 0)),
                  "cluster": {"id": cluster_id, "centroid": [float(request["centroid_x"]), float(request["centroid_y"])],
                              "confidence": float(request.get("confidence", 0.0)),
                              "observation_num": int(request.get("observation_num", 0))},
                  "expl_result": int(request.get("expl_result", -1)), "at_stop": bool(request.get("at_stop", False)),
                  "server": self.server.get("settings"), "camera": self.camera,
                  "evidence": None, "verdict": {"status": result.get("status"), "label": None},
                  "latency_s": result.get("seconds"), "error": None, "source": "server", "ground_truth": None,
                  "status": result.get("status"), "model": "sam3",
                  "policy": f"approach_planner,{result.get('by')},{verb}",
                  "approach": {"id": None if pending is None else pending["id"], "planner": self.approach_planner,
                               "status": result.get("end") or result.get("by"), "steps": steps,
                               "views": result.get("views"), "counted": result.get("counted"),
                               "object": None if pending is None else list(pending["object"]),
                               "issued_step": None if pending is None else pending["issued_step"],
                               "log": approach_log, "episode_steps_used": self.approach_steps_used}}
        return self._decide(record, decided, None, state)

    def _approach_view(self, item, cluster_id, pending, used):
        """Match distance when ``item`` is a new view of the approached object, else None."""
        if item["step"] < pending["issued_step"]:
            return None
        distance = _distance(item["centroid"], pending["object"])
        if cluster_id in item["clusters"]:
            distance = min(distance, _distance(item["centroid"], item["clusters"][cluster_id]))
        if distance > MATCH_DISTANCE_M or self._closer_to_other(item, cluster_id, distance):
            return None
        rng = _distance(item["camera"], item["centroid"])
        bearing = _bearing(item["camera"], item["centroid"])
        closer, angle = APPROACH_MIN_CLOSER_M, math.radians(APPROACH_MIN_ANGLE_DEG)
        if all(rng <= u.get("range", _distance(u["camera"], pending["object"])) - closer
               or _angle_between(bearing, u["bearing"]) >= angle for u in used):
            return distance
        return None

    def _approach_views(self, step, new):
        """Clusters under approach with a new view this step (once until judged)."""
        ready = []
        for cluster_id, state in self.clusters.items():
            pending = state.get("approach")
            if pending is None or pending["early"] is not None:
                continue
            views = [(item, d) for item in new
                     for d in [self._approach_view(item, cluster_id, pending, state["used"])] if d is not None]
            if views:
                pending["early"] = max(views, key=lambda v: (v[0]["quality"], -v[1]))
                ready.append(cluster_id)
                self.events.append({"event": "approach_view", "cluster_id": cluster_id, "step": int(step),
                                    "approach": pending["id"]})
                print(f"[verification] cluster {cluster_id}: new view at step {step} during approach {pending['id']}")
        return ready

    def _approach_mismatch(self, record, request, state, approach_id):
        """A re-request of an approach that is not the pending one: reject."""
        status = int(request.get("viewpoint_status", 0))
        steps = max(int(request.get("approach_steps", 0)), 0)
        self.approach_steps_used += steps
        pending = state.get("approach") if state is not None else None
        record["approach"] = {"id": approach_id, "status": STATUS_NAMES.get(status, str(status)), "steps": steps,
                              "agent": [float(request.get("viewpoint_x", 0.0)), float(request.get("viewpoint_y", 0.0))],
                              "episode_steps_used": self.approach_steps_used}
        if state is not None:
            state["approach"] = None
        record["error"] = f"approach {approach_id} re-request, pending {None if pending is None else pending['id']}"
        print(f"[verification] cluster {record['cluster']['id']}: {record['error']}")
        record["policy"] = "approach_mismatch"
        return self._decide(record, REJECTED, None, state)

    def _bank_match(self, item, cluster_id, pending):
        """Match distance when ``item`` is a view of the approached object for the bank, else None."""
        reference = item["clusters"].get(cluster_id)
        distance = _distance(item["centroid"], pending["object"])
        if reference is not None:
            distance = min(distance, _distance(item["centroid"], reference))
        if distance > MATCH_DISTANCE_M:
            return None
        reference = pending["object"] if reference is None else reference
        sibling = MULTIVIEW_SIBLING_M
        if any(other != cluster_id and _distance(item["centroid"], c) < distance and _distance(c, reference) > sibling
               for other, c in item["clusters"].items()):
            return None
        return distance

    def _bank_add(self, state, item):
        """Add ``item`` to the cluster's bank once; past MULTIVIEW_BANK views drop the least readable, never the newest."""
        bank = state.setdefault("bank", [])
        if any((b["step"], b["index"]) == (item["step"], item["index"]) for b in bank):
            return
        bank.append(item)
        while len(bank) > MULTIVIEW_BANK:
            newest = max(bank, key=lambda b: (b["step"], b["index"]))
            bank.remove(min((b for b in bank if b is not newest), key=lambda b: (b["quality"], b["step"])))

    def _bank_views(self, new):
        """Bank this step's views of every object under approach (no novelty thresholds)."""
        for cluster_id, state in self.clusters.items():
            pending = state.get("approach")
            if pending is None:
                continue
            for item in new:
                if item["step"] >= pending["issued_step"] and self._bank_match(item, cluster_id, pending) is not None:
                    self._bank_add(state, item)

    def _decide(self, record, decided, evidence, state):
        if state is not None:
            state["state"] = decided
        record["state"] = decided
        if decided != APPROACH:
            self.counts[NAMES[decided].lower()] += 1
        self._log(record, evidence)
        label = (record["verdict"] or {}).get("label")
        self.events.append({"event": "decision", "cluster_id": record["cluster"]["id"], "state": decided,
                            "label": label, "source": record["source"], "error": record["error"]})
        print(f"[verification] {'position' if record['cluster']['id'] < 0 else 'cluster'} "
              f"{record['cluster']['id']} {NAMES[decided]}: label {label!r} "
              f"for {self.episode.get('target')!r} ({record['policy'] or record['source']}, "
              f"{record['latency_s'] or 0.0:.1f} s)")
        return decided

    def _log(self, record, evidence):
        os.makedirs(self.log_dir, exist_ok=True)
        with open(os.path.join(self.log_dir, "decisions.jsonl"), "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        if evidence is None:
            return
        folder = os.path.join(self.log_dir, f"epi{record['run_index']}_{slugify_label(record['label'])}",
                              f"c{record['cluster']['id']}_s{record['step']}")
        os.makedirs(folder, exist_ok=True)
        cv2.imwrite(os.path.join(folder, "input.jpg"), cv2.cvtColor(evidence["rgb"], cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(folder, "mask.png"), evidence["mask"] * 255)
        with open(os.path.join(folder, "decision.json"), "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=1)
