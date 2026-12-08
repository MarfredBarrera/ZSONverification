"""Local map, pathfinder and controller built from the agent's own depth, odometry and collision feedback."""
import math

import numpy as np

from nav.approach import geom as G
from nav.approach import scene as S

CELL = 0.10
OBST_LO = 0.12
INFLATE = S.AGENT_RADIUS + CELL / math.sqrt(2)
BUMP_TOL = 0.02
UNKNOWN_COST = 1.0
GOAL_RADIUS, FACE_TOLERANCE_DEG = 0.25, 15.0
LEASH_RATIO, LEASH_M = 2.0, 1.0
VIEW_COST = 2.0
PATH_TOL, TRACK_TOL, TRACK_GROW = 0.6, 0.12, 6


class LocalMap:
    def __init__(self, hmap, obstacle_low=OBST_LO):
        self.hmap = hmap
        self.obstacle_low = float(obstacle_low)
        self.k = int(round(CELL / G.CELL))
        self.n = hmap.n // self.k
        self.origin = hmap.origin
        self.bumps = np.zeros((self.n, self.n), bool)
        self.object = np.zeros((self.n, self.n), bool)

    def cell(self, xz):
        ij = np.floor((np.asarray(xz, float) - self.origin) / CELL).astype(int)
        return tuple(np.clip(ij, 0, self.n - 1))

    def center(self, ij):
        return self.origin + (np.asarray(ij, float) + 0.5) * CELL

    def set_object(self, cloud):
        self.object[:] = False
        if len(cloud):
            ij = np.floor((cloud[:, [0, 2]] - self.origin) / CELL).astype(int)
            ok = (ij >= 0).all(1) & (ij < self.n).all(1)
            self.object[ij[ok, 0], ij[ok, 1]] = True

    def forward_feedback(self, start, yaw, end):
        """Marks the cells ahead as occupied when a move_forward ended short; True when it did."""
        moved = float(np.hypot(*(np.asarray(end, float) - np.asarray(start, float))[[0, 2]]))
        if moved >= S.FORWARD_M - BUMP_TOL:
            return False
        self.bump(end, yaw)
        return True

    def bump(self, position, yaw):
        """The base at ``position`` touches something along ``yaw``: the cells ahead are occupied."""
        f = G.forward(yaw)
        side = np.array([-f[1], f[0]])
        for t in (-0.1, 0.0, 0.1):
            ahead = np.asarray(position)[[0, 2]] + (S.AGENT_RADIUS + 0.12) * f + t * side
            self.bumps[self.cell(ahead)] = True

    def grids(self):
        """(occupied, free, unknown) on the 10 cm grid."""
        k, n = self.k, self.n
        low = self.hmap.low[: n * k, : n * k]
        seen = self.hmap.seen[: n * k, : n * k].reshape(n, k, n, k).any((1, 3))
        hit = (low > self.obstacle_low).reshape(n, k, n, k)
        occupied = (hit.sum((1, 3)) >= 2) | self.bumps | self.object
        free = seen & ~occupied
        return occupied, free, ~seen & ~occupied

    def cost_grid(self, position_xz):
        from scipy.ndimage import binary_dilation
        occupied, free, unknown = self.grids()
        r = int(math.ceil(INFLATE / CELL))
        disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) * CELL <= INFLATE + 1e-6
        blocked = binary_dilation(occupied, structure=disk)
        cost = np.where(unknown, UNKNOWN_COST, 1.0)
        cost[blocked] = np.inf
        here = self.cell(position_xz)
        sl = (slice(max(0, here[0] - 1), here[0] + 2), slice(max(0, here[1] - 1), here[1] + 2))
        cost[sl] = np.where(np.isfinite(cost[sl]), cost[sl], 5.0)
        return cost



def path_length(path):
    if not path or len(path) < 2:
        return 0.0
    p = np.asarray(path, float)
    return float(np.hypot(*np.diff(p, axis=0).T).sum() * CELL)


class LocalController:
    """Follows the local map's path to a viewpoint; ``action`` is None once within GOAL_RADIUS facing it."""
    def __init__(self, sim, lmap, pathfinder):
        self.sim, self.lmap, self.pf = sim, lmap, pathfinder
        self.last = None
        self.vp_key, self.vp_spent, self.vp_budget = None, 0, None
        self.gave_up = None
        self.center = None

    def _face(self, obs, position, yaw):
        if obs is None or not len(obs.cloud):
            return None
        diff = G.wrap(G.bearing_yaw(np.asarray(position)[[0, 2]], obs.cloud[:, [0, 2]].mean(0)) - yaw)
        if abs(math.degrees(diff)) > FACE_TOLERANCE_DEG:
            return "turn_left" if diff > 0 else "turn_right"
        return None

    def _lattice(self, here, yaw, end):
        """Best of the 12 headings by turns, free forward steps and cost-to-go; the current heading wins ties."""
        lm, pf = self.lmap, self.pf
        n = lm.n
        dist, _ = pf._tree(end)
        togo = lambda xz: dist[lm.cell(xz)[0] * n + lm.cell(xz)[1]] * CELL / S.FORWARD_M
        best = (math.inf, 0, None)
        for k in range(-6, 7):
            if k == -6:
                continue
            turns = abs(k)
            h = yaw + k * G.LATTICE
            f = G.forward(h)
            p = here
            for j in range(1, 7):
                mid, nxt = p + 0.5 * S.FORWARD_M * f, p + S.FORWARD_M * f
                if not (np.isfinite(pf.cost[lm.cell(mid)]) and np.isfinite(pf.cost[lm.cell(nxt)])):
                    break
                p = nxt
                c = turns + j + togo(p) + 1e-3 * turns
                if self.center is not None:
                    off = abs(G.wrap(G.bearing_yaw(p, self.center) - h))
                    c += VIEW_COST * j * (off > math.radians(30))
                if c < best[0] - 1e-6:
                    best = (c, k, j)
        if best[2] is None:
            return None
        k = best[1]
        if k == 0:
            return "move_forward"
        return "turn_left" if k > 0 else "turn_right"

    def _bump_check(self, position):
        if self.last is not None and self.last[2] == "move_forward":
            self.lmap.forward_feedback(self.last[0], self.last[1], position)

    def action(self, viewpoint, obs):
        """The next action toward ``viewpoint``; an unreachable or too costly one is given up by facing the object."""
        position, yaw, _ = S.agent_pose(self.sim)
        self._bump_check(position)
        self.center = obs.cloud[:, [0, 2]].mean(0) if obs is not None and len(obs.cloud) else None
        if self.gave_up is not None and np.hypot(*(np.asarray(viewpoint.position)[[0, 2]] - self.gave_up)) < 0.3:
            act = self._face(obs, position, yaw)
        else:
            self.gave_up = None
            try:
                act = self._action(viewpoint, position, yaw)
            except RuntimeError:
                self.gave_up = np.asarray(viewpoint.position)[[0, 2]]
                act = self._face(obs, position, yaw)
        self.last = (position.copy(), yaw, act)
        return act

    def _action(self, viewpoint, position, yaw):
        here = np.asarray(position)[[0, 2]]
        goal = np.asarray(viewpoint.position)[[0, 2]]
        if np.hypot(*(goal - here)) > GOAL_RADIUS:
            lm = self.lmap
            pf = self.pf
            pf.refresh(position)
            cells = pf.path_cells(here, goal)
            if cells is None:
                raise RuntimeError("no path on the local map")
            end = cells[-1]
            snapped = np.hypot(*(lm.center(end) - goal)) > GOAL_RADIUS
            if snapped and np.hypot(*(goal - here)) <= 0.6:
                cells = [lm.cell(here)]
                end = cells[0]
            length = path_length(cells)
            straight = float(np.hypot(*(goal - here)))
            key = tuple(np.round(goal, 1))
            if self.vp_key is None or np.hypot(*(np.asarray(key) - self.vp_key)) > 0.3:
                self.vp_key, self.vp_spent = np.asarray(key), 0
                self.vp_budget = 2 * (length / S.FORWARD_M + 3) + 4
            self.vp_spent += 1
            if length > LEASH_RATIO * straight + LEASH_M or self.vp_spent > self.vp_budget:
                self.vp_key = None
                raise RuntimeError(f"viewpoint too costly (path {length:.1f} m, straight {straight:.1f} m, "
                                   f"spent {self.vp_spent})")
            if len(cells) > 1 and np.hypot(*(lm.center(end) - here)) > GOAL_RADIUS * 0.6:
                act = self._lattice(here, yaw, end)
                if act is not None:
                    return act
        diff = G.wrap(viewpoint.yaw - yaw)
        if abs(math.degrees(diff)) > FACE_TOLERANCE_DEG:
            return "turn_left" if diff > 0 else "turn_right"
        return None


class LocalPathfinder:
    """Dijkstra paths on the local map's inflated cost grid (unknown cells navigable); ``refresh`` once per step."""
    def __init__(self, lmap):
        self.lmap = lmap
        self.cost = None

    def refresh(self, position):
        self.cost = self.lmap.cost_grid(np.asarray(position)[[0, 2]])
        self._trees, self._graph = {}, None

    def _tree(self, start):
        """Dijkstra from cell ``start`` over the whole grid (scipy, cached per start until refresh)."""
        if start not in self._trees:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import dijkstra
            n = self.lmap.n
            if self._graph is None:
                idx = np.arange(n * n).reshape(n, n)
                rows, cols, w = [], [], []
                for di, dj, length in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.414), (1, -1, 1.414)):
                    a = idx[max(0, -di): n - max(0, di), max(0, -dj): n - max(0, dj)]
                    b = idx[max(0, di): n - max(0, -di) or None, max(0, dj): n - max(0, -dj) or None]
                    ca = self.cost.ravel()[a.ravel()]
                    cb = self.cost.ravel()[b.ravel()]
                    ok = np.isfinite(ca) & np.isfinite(cb)
                    c = length * 0.5 * (ca + cb)
                    rows += [a.ravel()[ok], b.ravel()[ok]]
                    cols += [b.ravel()[ok], a.ravel()[ok]]
                    w += [c[ok], c[ok]]
                self._graph = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                                         shape=(n * n, n * n)).tocsr()
            dist, pred = dijkstra(self._graph, indices=start[0] * n + start[1], return_predecessors=True)
            if len(self._trees) > 8:
                self._trees.clear()
            self._trees[start] = (dist, pred)
        return self._trees[start]

    def path_cells(self, a_xz, b_xz):
        """Cells of the cheapest path a -> b (to the reachable cell nearest b within PATH_TOL), or None."""
        n = self.lmap.n
        start = self.lmap.cell(a_xz)
        goal = self.lmap.cell(b_xz)
        dist, pred = self._tree(start)
        g = goal[0] * n + goal[1]
        if not np.isfinite(dist[g]):
            r = int(math.ceil(PATH_TOL / CELL))
            i0, j0 = goal
            ii, jj = np.mgrid[max(0, i0 - r): min(n, i0 + r + 1), max(0, j0 - r): min(n, j0 + r + 1)]
            d2 = (ii - i0) ** 2 + (jj - j0) ** 2
            ok = np.isfinite(dist[(ii * n + jj).ravel()]).reshape(ii.shape) & (d2 <= r * r)
            if not ok.any():
                return None
            k = np.argmin(np.where(ok, d2, np.inf))
            g = int(ii.ravel()[k] * n + jj.ravel()[k])
        cells = [g]
        while cells[-1] != start[0] * n + start[1] and pred[cells[-1]] >= 0:
            cells.append(pred[cells[-1]])
        return [(c // n, c % n) for c in cells[::-1]]



def track_mask(cloud, depth, cam_pos, cam_rot):
    """The object cloud splatted into the frame, kept where the measured depth agrees; empty when out of view."""
    import cv2
    mask = np.zeros(depth.shape, bool)
    if not len(cloud):
        return mask
    u, v, z = S.project(cloud, cam_pos, cam_rot)
    ok = (z > 0.1) & (u >= 0) & (u < S.WIDTH) & (v >= 0) & (v < S.HEIGHT)
    if not ok.any():
        return mask
    zbuf = np.full(depth.shape, np.inf, np.float32)
    np.minimum.at(zbuf, (v[ok].astype(int), u[ok].astype(int)), z[ok].astype(np.float32))
    k = np.ones((2 * TRACK_GROW + 1, 2 * TRACK_GROW + 1), np.uint8)
    near = cv2.erode(np.where(np.isfinite(zbuf), zbuf, 1e3).astype(np.float32), k)
    far = cv2.dilate(np.where(np.isfinite(zbuf), zbuf, -1e3).astype(np.float32), k)
    covered = near < 1e3
    d = np.asarray(depth, np.float32)
    return covered & (d > near - TRACK_TOL) & (d < far + TRACK_TOL)
