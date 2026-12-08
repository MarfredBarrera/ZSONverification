"""Split navigation: while the planner heads for an accepted object, MedialNav's action replaces its motion action."""
import math

import numpy as np

from nav.gate import gate as G
from nav.approach import scene
from nav.lastmile.medial import MedialNav, STEP_M

MOTIONS = ("move_forward", "turn_left", "turn_right")
MATCH_M = 1.0
FREEZE_M = 0.30
STOP_M = 0.45
BLOCKED_M = STEP_M - 0.02
SPECK_LINK_M, SPECK_PTS = 0.12, 10


def solid(pts):
    """``pts`` without connected parts of fewer than SPECK_PTS points (all of ``pts`` if none is that large)."""
    pts = np.asarray(pts)
    if len(pts) < SPECK_PTS:
        return pts
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(pts).query_pairs(SPECK_LINK_M, output_type="ndarray")
    n = len(pts)
    lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                               directed=False)[1]
    keep = np.bincount(lab)[lab] >= SPECK_PTS
    return pts[keep] if keep.any() else pts


def pf_to_world_xz(point_pf, position, yaw, pose_pf):
    """A planner-frame (x, y) point in the sim's (x, z), through the agent's pose in both frames."""
    d = np.asarray(point_pf, float)[:2] - np.asarray(pose_pf[:2], float)
    psi = float(pose_pf[2])
    ahead = d[0] * math.cos(psi) + d[1] * math.sin(psi)
    left = -d[0] * math.sin(psi) + d[1] * math.cos(psi)
    f = np.array([-math.sin(yaw), -math.cos(yaw)])
    l = np.array([-math.sin(yaw + math.pi / 2), -math.cos(yaw + math.pi / 2)])
    return np.asarray(position, float)[[0, 2]] + ahead * f + left * l


def scope(target):
    """"accepted" (the planner heads for a gate-accepted target), "object" (it navigates to an unaccepted object) or None."""
    if target["accepted"]:
        return "accepted"
    return "object" if target["heading_to_object"] else None


class SplitNav:
    def __init__(self):
        self.ident = None
        self.nav = None
        self.point_ident = None
        self.point = None

    def goal(self, target_xz, accepted_objects, cluster_id):
        """(identity, goal points (N, 2), source) for the planner's target point. ``accepted_objects``: [(index, points (M, 3))]."""
        best, best_d = None, None
        for index, pts in accepted_objects:
            d = float(np.min(np.linalg.norm(np.asarray(pts, float)[:, [0, 2]] - target_xz, axis=1)))
            if best_d is None or d < best_d:
                best, best_d = (index, pts), d
        if best is not None and best_d <= MATCH_M:
            pts = np.asarray(solid(best[1]))
            return best[0], pts[:, [0, 2]], "accepted_object"
        ident = ("point", int(cluster_id))
        if self.point_ident != ident or self.point is None or np.linalg.norm(target_xz - self.point) > FREEZE_M:
            self.point, self.point_ident = np.asarray(target_xz, float).copy(), ident
        return ident, self.point[None, :], "point"

    def act(self, native_name, target, sim, pose_pf, gate, body_map):
        sc = scope(target)
        info = {"target_cluster_id": int(target["cluster_id"]), "target_accepted": bool(target["accepted"]),
                "scope": sc, **target.get("log", {})}
        if native_name not in MOTIONS or sc is None:
            if sc is None:
                self.ident = self.nav = None
            return None, info
        position, yaw, _ = scene.agent_pose(sim)
        target_xz = pf_to_world_xz((target["x"], target["y"]), position, yaw, pose_pf)
        accepted = [(i, p) for i, (p, s) in enumerate(gate.decided_objects) if s == G.ACCEPTED] if sc == "accepted" else []
        ident, goal_xz, source = self.goal(target_xz, accepted, target["cluster_id"])
        if ident != self.ident or self.nav is None:
            self.ident, self.nav = ident, MedialNav(STOP_M, BLOCKED_M)
        action, ninfo = self.nav.act(position, yaw, body_map, goal_xz)
        info.update(source=source, n_goal=int(len(goal_xz)), **ninfo)
        return (None if action == "stop" else action), info
