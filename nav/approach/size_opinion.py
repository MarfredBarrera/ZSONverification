"""Metric-size opinion: a one-sided veto against look-alikes SAM3 cannot separate (armchair vs couch)."""
import math

import numpy as np

SIG, PI, RHO = 0.12, 0.25, 0.10
COMPLETE_FRAC = 0.9
CLIP_PX = 2
OCC_BAND = (2, 8)
OCC_EDGE_PX = 3
OCC_MARGIN = 0.10
OCC_FRAC = 0.2
DEPTH_MIN, DEPTH_MAX = 0.05, 4.99


def _ln(m, s, w):
    """Log-normal density of w with median m and log-sd s."""
    return math.exp(-0.5 * ((math.log(w) - math.log(m)) / s) ** 2) / (w * s * math.sqrt(2 * math.pi))


SIZE_PRIORS = {"chair": ((0.5, 0.85, 0.15), (0.5, 0.50, 0.15)),
               "couch": ((0.3, 1.50, 0.10), (0.5, 2.10, 0.10), (0.2, 2.90, 0.15)),
               "bed": ((1.0, 2.05, 0.05),)}
SIZE_TARGETS = frozenset({"couch"})
SMALL_BELOW = {cls: min(m for _, m, _ in comps) for cls, comps in SIZE_PRIORS.items()}

_GRID = [0.1 * math.exp(k * 0.01) for k in range(int(math.log(60) / 0.01))]


def _measurement(w_obs, w):
    """p(W_obs | true width w)."""
    p = (1 - PI - RHO) * _ln(w, SIG, w_obs)
    if 0.3 * w <= w_obs <= w:
        p += PI / (0.7 * w)
    if w <= w_obs <= 2 * w:
        p += RHO / w
    return p


def class_likelihood(cls, w_obs):
    """p(W_obs | cls): the measurement model integrated over the class's width prior."""
    comps = SIZE_PRIORS.get(cls)
    if comps is None:
        return 1.0 / (w_obs * math.log(40)) if 0.1 <= w_obs <= 4 else 1e-6
    dlog = 0.01
    return sum(sum(a * _ln(m, s, w) for a, m, s in comps) * w * dlog * _measurement(w_obs, w) for w in _GRID)


def likelihood(width, complete, target, classes):
    """{class: likelihood} that vetoes classes only when the target's width is complete and too small, else all 1."""
    if (not complete or width is None or not width > 0 or target not in SIZE_TARGETS
            or not float(width) < SMALL_BELOW[target]):
        return {c: 1.0 for c in classes}
    w = float(width)
    own = class_likelihood(target, w)
    return {c: 1.0 if c == target else max(1.0, class_likelihood(c, w) / own) for c in classes}


def update(belief, lik):
    """belief x likelihood, renormalised over the classes (unchanged when the product vanishes)."""
    post = {c: b * lik.get(c, 1.0) for c, b in belief.items()}
    total = sum(post.values())
    return {c: v / total for c, v in post.items()} if total > 0 else dict(belief)


def top(belief, target):
    """The top class (a tie goes to the target, as select.fuse_views)."""
    return max(belief, key=lambda c: (belief[c], c == target))



def side_flags(mask, depth):
    """{clip_left, clip_right, occ_left, occ_right} of one view's object mask."""
    mask = np.asarray(mask, bool)
    depth = np.asarray(depth, np.float32)
    h, w = mask.shape
    cols = np.flatnonzero(mask.any(0))
    out = {"clip_left": False, "clip_right": False, "occ_left": False, "occ_right": False}
    if not len(cols):
        return out
    out["clip_left"], out["clip_right"] = bool(cols[0] < CLIP_PX), bool(cols[-1] >= w - CLIP_PX)
    valid = (depth > DEPTH_MIN) & (depth < DEPTH_MAX)
    inside = depth[mask & valid]
    if not len(inside):
        return out
    mean = float(inside.mean())
    a, b = OCC_BAND
    votes = {"left": [0, 0], "right": [0, 0]}
    for r in np.flatnonzero(mask.any(1)):
        row, ok = depth[r], valid[r]
        xs = np.flatnonzero(mask[r])
        for side, edge, band in (("left", xs[0], slice(max(xs[0] - b, 0), max(xs[0] - a, 0))),
                                 ("right", xs[-1], slice(min(xs[-1] + a + 1, w), min(xs[-1] + b + 1, w)))):
            near = slice(edge, edge + OCC_EDGE_PX) if side == "left" else slice(max(edge - OCC_EDGE_PX + 1, 0), edge + 1)
            e = row[near][ok[near] & mask[r, near]]
            o = row[band][ok[band]]
            if not len(o) or not len(e):
                continue
            votes[side][1] += 1
            votes[side][0] += float(np.median(o)) < min(mean, float(np.median(e))) - OCC_MARGIN
    for side, (k, n) in votes.items():
        out[f"occ_{side}"] = bool(n and k / n >= OCC_FRAC)
    return out


def complete(views, width):
    """True when some view is neither side-clipped nor side-occluded and spans at least COMPLETE_FRAC x ``width``."""
    if width is None or not width > 0:
        return False
    return any(v.get("span") is not None and v["span"] >= COMPLETE_FRAC * width
               and not any(v.get(k) for k in ("clip_left", "clip_right", "occ_left", "occ_right")) for v in views)
