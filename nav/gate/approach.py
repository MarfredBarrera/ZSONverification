"""Closed-loop approach the gate drives itself: ``LiveApproach.step`` returns actions until it commits a verdict.
Object identity is the IoU between detector masks and the fused object cloud projected into the frame."""
import json
import math
import os

import cv2
import numpy as np

PLANNERS = ("mppi_v15",)
SEED_M = 1.0
ASSOC_MIN = 0.3
ERODE_PX = 3
VOXEL_M, CLOUD_MAX = 0.05, 20000
FACE_TURNS = 12
GOTO_M, GOTO_SLACK = 1.0, 0.3
GOTO_LOOK, GOTO_ALIGN, GOTO_STALL = 0.5, 20.0, 3
JUDGE_PX, SAM3_PX, FACE_DEG = 200, 400, 20.0
STUCK_STEPS = 3


def _replay(frame):
    """A named frame as the decision flow reads it, for approach.jsonl."""
    jev = frame["jev"]
    return {"step": frame["step"], "pose": frame["pose"], "mask": frame["mask"],
            "jev": {"probabilities": {k: round(float(v), 5) for k, v in jev["probabilities"].items()},
                    "sam3": {"scores": {k: round(float(v), 4)
                                        for k, v in ((jev.get("sam3") or {}).get("scores") or {}).items()}}}}


def _seed_pick(distances):
    """Index of the smallest distance (None: unknown) within SEED_M, else None."""
    near = [(d, i) for i, d in enumerate(distances) if d is not None and d <= SEED_M]
    return min(near)[1] if near else None


def associate(masks, reference, det_scores=None):
    """(index of the mask with the best IoU against ``reference`` when it is >= ASSOC_MIN else None, IoU per mask)."""
    ref = np.asarray(reference, bool)
    t = int(ref.sum())
    ious = []
    for m in masks:
        m = np.asarray(m, bool)
        inter, n = int(np.logical_and(m, ref).sum()), int(m.sum())
        union = n + t - inter
        ious.append(inter / union if union else 0.0)
    if not ious:
        return None, ious
    det = [0.0] * len(ious) if det_scores is None else [float(d) for d in det_scores]
    best = min(range(len(ious)), key=lambda i: (-ious[i], -det[i], i))
    return (best if ious[best] >= ASSOC_MIN else None), ious


class LiveApproach:
    def __init__(self, sim, url, target, object_pf, budget, planner, log_dir=None, tag="", bank=None):
        from nav.approach import decide as D
        from nav.approach import geom as G
        from nav.approach import local_nav as L
        from nav.approach import scene as S
        from nav.approach import size_opinion as SZ
        if planner not in PLANNERS:
            raise ValueError(f"approach_planner must be one of {PLANNERS}, not {planner!r}")
        self.D, self.G, self.L, self.S, self.SZ = D, G, L, S, SZ
        self.sim, self.url, self.target = sim, url, target
        self.object_pf = np.asarray(object_pf, float)
        self.budget, self.tag = int(budget), tag
        position, yaw, _ = S.agent_pose(sim)
        self.floor_y = float(position[1])
        self.hmap = G.HeightMap(position[[0, 2]], self.floor_y)
        self.lmap = L.LocalMap(self.hmap)
        self.pf = L.LocalPathfinder(self.lmap)
        self.pf.refresh(position)
        self.cloud = np.zeros((0, 3))
        self.judged = []
        self.meta = {"target": target}
        from nav.approach.mppi import MppiV15
        self.policy = MppiV15()
        self.goto, self.goto_stall = True, 0
        self.policy.reset(sim)
        self.P = dict(D.DEFAULTS)
        self.bank, self.seeded = list(bank or []), False
        self.counted, self.belief, self.seen = [], None, []
        self.size_views, self.size_info = [], {}
        self.view_pts = {}
        self.actions = self.flow_step = self.stuck = self.face_turns = 0
        self.started, self.last_action, self.last_pos = False, None, None
        self.result = None
        self.log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_dir = log_dir
            self.log = open(os.path.join(log_dir, "approach.jsonl"), "a", encoding="utf-8")

    def _reference(self, depth, masks, centroids):
        """This frame's reference outline: the object cloud projected, or the nearest planner mask before the cloud exists."""
        if len(self.cloud):
            return self.L.track_mask(self.cloud, depth, *self.S.camera(self.sim)), "reproj"
        best = _seed_pick([None if c is None else math.hypot(c[0] - self.object_pf[0], c[1] - self.object_pf[1])
                           for c in centroids or []])
        if best is not None:
            return np.asarray(masks[best]).squeeze() > 0, "seed"
        return np.zeros(depth.shape, bool), "none"

    def _grow(self, depth, mask):
        """Add an accepted detector mask, eroded by ERODE_PX, to the object cloud O (VOXEL_M voxels)."""
        new = self._mask_points(depth, mask)
        if len(new):
            merged = np.concatenate([self.cloud, new]) if len(self.cloud) else new
            _, keep = np.unique(np.floor(merged / VOXEL_M).astype(np.int64), axis=0, return_index=True)
            self.cloud = merged[np.sort(keep)][-CLOUD_MAX:]
        return new

    def _mask_points(self, depth, mask):
        """A detector mask, eroded by ERODE_PX (depth-edge flying pixels), back-projected to world points."""
        k = np.ones((2 * ERODE_PX + 1, 2 * ERODE_PX + 1), np.uint8)
        core = cv2.erode(mask.astype(np.uint8), k) > 0
        return self.S.backproject(np.where(depth < self.G.DEPTH_MAX, depth, 0), core, *self.S.camera(self.sim))

    def _name(self, rgb, mask, sam3):
        from nav.gate.client import PROTOCOL, _call, encode_png
        payload = {"protocol": PROTOCOL, "request_id": f"ap_{self.tag}_n{self.flow_step}", "target": self.target,
                   "image": encode_png(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)),
                   "mask": encode_png(mask.astype(np.uint8) * 255), "sam3": bool(sam3), "words": "approach"}
        reply = _call(self.url, "/name", payload, timeout=120.0)
        if not reply.get("ok"):
            raise RuntimeError(f"perception server /name: {reply.get('error')}")
        out = {"options": reply["jev"]["options"], "probabilities": reply["jev"]["probabilities"]}
        scores = reply.get("sam3_scores")
        if scores is not None:
            out["sam3"] = {"scores": scores}
        return out

    def _detect(self, rgb, reference, depth, seed_xz):
        """POST /detect: the SAM3 instance associated with ``reference`` (the seed rule while the object cloud is empty), or None."""
        import base64
        from nav.gate.client import _call, encode_png
        payload = {"request_id": f"det_{self.tag}_{self.actions}", "target": self.target,
                   "image": encode_png(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))}
        reply = _call(self.url, "/detect", payload, timeout=120.0)
        if not reply.get("ok"):
            raise RuntimeError(f"perception server /detect: {reply.get('error')}")
        cand = reply["candidates"]
        masks = [cv2.imdecode(np.frombuffer(base64.b64decode(c["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE) > 127
                 for c in cand]
        best, _ = associate(masks, reference, det_scores=[c["score"] for c in cand])
        if not reference.any() and not len(self.cloud):
            cam, d = self.S.camera(self.sim), np.where(depth < self.G.DEPTH_MAX, depth, 0)
            dist = []
            for m in masks:
                pts = self.S.backproject(d, m, *cam)
                dist.append(float(np.hypot(*(np.median(pts[:, [0, 2]], 0) - seed_xz))) if len(pts) else None)
            best = _seed_pick(dist)
        if best is None:
            return None
        c = cand[best]
        return {"mask": masks[best], "word": c["word"], "score": c["score"], "scores": c["scores"]}

    def _size(self):
        """The tracked object's width for the size opinion (longer robust footprint side) and whether it is complete."""
        if len(self.cloud) < 3:
            return {"W": None, "complete": False}
        model = self.G.ObjectModel(self.cloud, self.floor_y)
        robust = model.robust_extent()
        width = float(max(robust))
        return {"W": round(width, 3), "complete": self.SZ.complete(self.size_views, width),
                "extent_robust": [round(float(x), 3) for x in robust],
                "extent": [round(float(x), 3) for x in model.extent]}

    def _verify(self):
        """decide.verify over every usable view, with the size opinion (its details in self.size_info)."""
        self.size_info = {}
        return self.D.verify(self.seen, self.target, self.P, size=self._size(), info=self.size_info)

    def _commit(self, status, by, end=None):
        self.result = {"accept": status == "correct", "status": status, "by": by, "end": end,
                       "actions": self.actions, "counted": len(self.counted),
                       "views": [f["step"] for f in self.counted]}
        self.result["size"] = {**self._size(), "switch": bool(self.P.get("SIZE")), **self.size_info,
                               "views": self.size_views}
        if self.log and len(self.cloud):
            np.savez_compressed(os.path.join(self.log_dir, "object_cloud.npz"),
                                cloud=self.cloud.astype(np.float32), floor_y=np.float32(self.floor_y))
        self._write({"event": "commit", **self.result})
        return None

    def close(self):
        if self.log:
            self.log.close()
            self.log = None

    def _forced(self, end):
        target = self.target
        if not self.counted:
            return self._commit("undecided", "empty", end)
        if self.belief is None or target not in self.belief.options:
            return self._commit("wrong", "forced", end)
        return self._commit(self._verify(), "forced", end)

    def _write(self, row):
        if self.log:
            self.log.write(json.dumps(row, default=float) + "\n")
            self.log.flush()

    def step(self, rgb, depth, masks, centroids, pose_pf):
        """The next action name for this frame, or None once the approach has committed (``self.result``)."""
        G, S = self.G, self.S
        if self.result is not None:
            return None
        position, yaw, pitch = S.agent_pose(self.sim)
        if abs(pitch) > 1e-3:
            raise RuntimeError(f"gate approach needs camera pitch 0, got {math.degrees(pitch):.0f} deg")
        self.blocked = False
        if self.last_action == "move_forward" and self.last_pos is not None:
            moved = float(np.hypot(*(position - self.last_pos)[[0, 2]]))
            self.stuck = self.stuck + 1 if moved < 0.02 else 0
            self.blocked = self.lmap.forward_feedback(self.last_pos, self.last_yaw, position)
        depth = np.asarray(depth, np.float32)
        reference, ref_source = self._reference(depth, masks, centroids)
        apex = [np.asarray(m).squeeze() > 0 for m in masks or []]
        best, _ = associate(apex, reference)
        if best is not None:
            mask, source = apex[best], "detector"
        else:
            mask, source = reference, ("reproj" if ref_source == "reproj" else "none")
        det = None
        ref = G.ObjectModel(self.cloud, self.floor_y).center if len(self.cloud) else \
            self._object_xz(position, yaw, pose_pf)
        here = position[[0, 2]]
        facing = math.degrees(abs(G.wrap(yaw - G.bearing_yaw(here, ref)))) <= FACE_DEG
        big = not self.started or int(reference.sum()) >= SAM3_PX
        if facing and big:
            det = self._detect(rgb, reference, depth, ref)
        if det is not None:
            mask, source = det["mask"], "sam3"
        new = self._grow(depth, mask) if source in ("sam3", "detector") else np.zeros((0, 3))
        cam = S.camera(self.sim)
        self.hmap.update(depth, mask, *cam)
        self.lmap.set_object(self.cloud)
        self.pf.refresh(position)
        row = {"step": self.actions, "position": [round(float(x), 3) for x in position], "yaw": round(yaw, 4)}
        if len(self.cloud) and len(new) > 2:
            self.size_views.append({"step": self.actions,
                                    "span": round(float(max(G.ObjectModel(new, self.floor_y).robust_extent())), 3),
                                    **self.SZ.side_flags(mask, depth)})
        if not self.seeded:
            self.seeded = True
            self._seed(position, yaw, pose_pf)

        if not self.started:
            if mask.sum() >= JUDGE_PX and len(self.cloud):
                self.started = True
            elif self.face_turns >= FACE_TURNS or self.actions >= self.budget:
                self._write({**row, "event": "not_found"})
                return self._commit("undecided", "not_found", "not_found")
            else:
                obj = G.ObjectModel(self.cloud, self.floor_y).center if len(self.cloud) else \
                    self._object_xz(position, yaw, pose_pf)
                dist = float(np.hypot(*(obj - here)))
                if self.goto and dist > GOTO_M + GOTO_SLACK:
                    action = self._goto(position, yaw, obj + (here - obj) / dist * GOTO_M)
                    if action is not None:
                        return self._act(action, {**row, "event": "goto"}, position, yaw)
                    self.goto = False
                diff = G.wrap(G.bearing_yaw(here, obj) - yaw)
                if math.degrees(abs(diff)) <= FACE_DEG:
                    self._write({**row, "event": "not_found"})
                    return self._commit("undecided", "not_found", "facing")
                self.face_turns += 1
                return self._act("turn_left" if diff > 0 else "turn_right", {**row, "event": "find"}, position, yaw)

        center = G.ObjectModel(self.cloud, self.floor_y).center if len(self.cloud) else None
        here = position[[0, 2]]
        offset = math.degrees(abs(G.wrap(yaw - G.bearing_yaw(here, center)))) if center is not None else 180.0
        px = int(mask.sum())
        judgeable = px >= JUDGE_PX and offset <= FACE_DEG
        first = not self.counted and self.belief is None
        commit = None
        if center is not None and (source == "sam3" or (first and source == "detector")) \
                and (first or (judgeable and px >= SAM3_PX)):
            if source == "sam3":
                jev = self._name(rgb, mask, sam3=False)
                if judgeable and px >= SAM3_PX:
                    jev["sam3"] = {"scores": det["scores"]}
            else:
                jev = self._name(rgb, mask, sam3=judgeable and px >= SAM3_PX)
            frame = {"step": 0 if first else self.flow_step, "jev": jev,
                     "pose": {"judgeable": judgeable, "distance": float(np.hypot(*(here - center))),
                              "bearing": float(math.atan2(*(here - center)[::-1]))},
                     "mask": {"area": float(mask.mean()), "top": bool(mask[0].any()), "bottom": bool(mask[-1].any()),
                              "left": bool(mask[:, 0].any()), "right": bool(mask[:, -1].any())}}
            row["frame"] = _replay(frame)
            commit = self._flow(frame)
            if source == "sam3" and len(new) >= 3:
                self.view_pts[frame["step"]] = new
            self._save(rgb, mask, frame["step"])
        self.flow_step += 1
        if commit is not None:
            self._write({**row, "event": "belief"})
            return self._commit(commit, "belief")

        if self.actions >= self.budget:
            return self._forced("budget")
        if self.stuck >= STUCK_STEPS:
            return self._forced("stuck")
        if judgeable and first:
            clip = {"top": bool(mask[0].any()), "bottom": bool(mask[-1].any()),
                    "left": bool(mask[:, 0].any()), "right": bool(mask[:, -1].any())}
            self.judged.append({"camera": (float(here[0]), float(here[1])), "yaw": yaw, "clip": clip})
        from nav.approach.closer import Observation
        o = Observation(position, yaw, depth, mask, self.cloud, self.pf, self.floor_y, self.judged,
                        self.budget - self.actions, False, self._meta())
        action = self.policy.act(o)
        if action is None:
            self._write({**row, "event": "planner_done"})
            return self._forced("planner_done")
        return self._act(action, row, position, yaw)

    def object_points(self):
        """The decided object's points: the deciding view's SAM3 instance if kept, else the fused cloud."""
        if self.seen:
            for f in self.D.chosen_views(self.seen, self.P):
                pts = self.view_pts.get(f["step"])
                if pts is not None:
                    return pts
        return self.cloud

    def _meta(self):
        """The planner's Observation.meta: the target and the belief's P(consistent)."""
        p = 0.0 if self.belief is None else float(self.D.p_consistent(self.belief))
        return {**self.meta, "p_consistent": p}

    def _seed(self, position, yaw, pose_pf):
        """Name the view bank's frames and count them in the belief without committing."""
        bank = sorted(self.bank, key=lambda b: (b["step"], b.get("index", 0)))
        for k, item in enumerate(bank):
            mask = np.asarray(item["mask"]).squeeze() > 0
            px = int(mask.sum())
            if px < SAM3_PX:
                continue
            here = self._to_xz(item["camera"], position, yaw, pose_pf)
            center = self._to_xz(item["centroid"], position, yaw, pose_pf)
            jev = self._name(item["rgb"], mask, sam3=True)
            step = k - len(bank)
            frame = {"step": step, "jev": jev,
                     "pose": {"judgeable": True, "distance": float(np.hypot(*(here - center))),
                              "bearing": float(math.atan2(*(here - center)[::-1]))},
                     "mask": {"area": float(mask.mean()), "top": bool(mask[0].any()), "bottom": bool(mask[-1].any()),
                              "left": bool(mask[:, 0].any()), "right": bool(mask[:, -1].any())}}
            self._flow(frame, commit=False)
            self._save(item["rgb"], mask, step)
            self._write({"event": "seed", "bank_step": int(item["step"]), "step": step, "mask_px": px,
                         "frame": _replay(frame)})

    def _flow(self, frame, commit=True):
        """Admit one frame to the belief; the verdict once the belief is sure (never with ``commit`` False), else None."""
        D, P, target = self.D, self.P, self.target
        if not D.usable(frame):
            return None
        g = {**frame, "jev": {**frame["jev"], "probabilities": dict(frame["jev"]["probabilities"])}}
        self.seen.append(g)
        self.counted, changed = D.admit(g, self.counted, P)
        if not changed:
            return None
        self.belief = D.build_belief(self.counted, target)
        if not commit or frame["step"] == 0 or len(self.counted) < P["N_MIN"] or target not in self.belief.options:
            return None
        if D.sure(self.belief, P):
            return self._verify()
        return None

    def _goto(self, position, yaw, goal):
        """Pure pursuit along the local map's cheapest path to ``goal``; None without a path or after repeated blocks."""
        G, lm, pf = self.G, self.lmap, self.pf
        here = np.asarray(position, float)[[0, 2]]
        if self.last_action == "move_forward" and self.last_pos is not None:
            self.goto_stall = self.goto_stall + 1 if self.blocked else 0
        if self.goto_stall >= GOTO_STALL:
            return None
        cells = pf.path_cells(here, goal)
        if cells is None or len(cells) < 2:
            return None
        pts = np.array([lm.center(c) for c in cells])
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        target = pts[min(int(np.searchsorted(along, GOTO_LOOK)), len(pts) - 1)]
        diff = G.wrap(G.bearing_yaw(here, target) - yaw)
        if abs(diff) > math.radians(GOTO_ALIGN):
            return "turn_left" if diff > 0 else "turn_right"
        return "move_forward"

    def _object_xz(self, position, yaw, pose_pf):
        """The object point (planner frame) in the sim's (x, z) (``_to_xz``)."""
        return self._to_xz(self.object_pf, position, yaw, pose_pf)

    def _to_xz(self, point_pf, position, yaw, pose_pf):
        """A planner-frame point in the sim's (x, z), through the agent's pose in both frames."""
        d = np.asarray(point_pf, float)[:2] - np.asarray(pose_pf[:2], float)
        psi = float(pose_pf[2])
        ahead = d[0] * math.cos(psi) + d[1] * math.sin(psi)
        left = -d[0] * math.sin(psi) + d[1] * math.cos(psi)
        G = self.G
        return np.asarray(position, float)[[0, 2]] + ahead * G.forward(yaw) + left * G.forward(yaw + math.pi / 2)

    def _act(self, action, row, position, yaw):
        self.actions += 1
        self.last_action, self.last_pos, self.last_yaw = action, position.copy(), yaw
        self._write({**row, "action": action})
        return action

    def _save(self, rgb, mask, step):
        if not self.log:
            return
        folder = os.path.join(self.log_dir, "frames")
        os.makedirs(folder, exist_ok=True)
        img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR).copy()
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 255, 0), 2)
        cv2.imwrite(os.path.join(folder, f"f{step:03d}_a{self.actions:03d}.jpg"), cv2.resize(img, (320, 240)),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
        stem = os.path.join(folder, f"f{step:03d}_a{self.actions:03d}")
        cv2.imwrite(stem+"_mask.png", np.asarray(mask, np.uint8)*255)
        if step >= 0:
            p, yaw, pitch = self.S.agent_pose(self.sim)
            with open(stem+"_pose.json", "w", encoding="utf-8") as stream:
                json.dump({"position": np.asarray(p).tolist(), "yaw": yaw, "pitch": pitch}, stream)
