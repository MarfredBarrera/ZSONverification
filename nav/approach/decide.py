"""Decision flow of the approach: JEV names each frame, a Dirichlet belief decides when to ask SAM3 for the verdict."""
import math

import numpy as np

from nav.approach import size_opinion as SZ
from perception import jev as J, select as SEL

MAX_VIEWS = 6
PRIOR_MASS = 2.0
DEFAULTS = {"DIST_M": 0.5, "ANGLE_DEG": 20.0, "N_MIN": 2, "P_STAR": 0.8, "REL_AREA": 0.1,
            "SIZE": True}


class Belief:
    """Dirichlet belief over JEV's naming options, with a uniform prior plus the counted frames' naming distributions."""

    def __init__(self, target):
        self.target, self.options, self.alpha0, self.evidence = target, None, None, []

    def add(self, frame):
        folded = J.fold(frame["jev"]["probabilities"], self.target)
        if self.options is None:
            self.options = list(folded)
            self.alpha0 = np.full(len(self.options), PRIOR_MASS / len(self.options))
        self.evidence.append(np.array([folded[o] for o in self.options]))

    @property
    def alpha(self):
        return self.alpha0 + sum(self.evidence)


def usable(frame):
    """The start frame, or a judgeable frame whose segment SAM3 scored."""
    if frame["step"] == 0:
        return True
    return frame["pose"]["judgeable"] and bool((frame["jev"].get("sam3") or {}).get("scores"))


def same_view(frame, other, P):
    """The pose gate's duplicate test: not DIST_M closer and within ANGLE_DEG of ``other``."""
    db = abs((frame["pose"]["bearing"] - other["pose"]["bearing"] + math.pi) % (2 * math.pi) - math.pi)
    return not (frame["pose"]["distance"] <= other["pose"]["distance"] - P["DIST_M"]
                or math.degrees(db) >= P["ANGLE_DEG"])


def admit(frame, counted, P):
    """The diversity gate: (new counted list, changed). Only new viewpoints count."""
    if any(same_view(frame, g, P) for g in counted):
        return counted, False
    return counted + [frame], True


def build_belief(counted, target):
    belief = Belief(target)
    for g in counted:
        belief.add(g)
    return belief


def chosen_views(counted, P):
    """The (<= MAX_VIEWS) nearest counted views, without those whose mask area is below REL_AREA x the largest."""
    top = max(f["mask"]["area"] for f in counted)
    counted = [f for f in counted if f["mask"]["area"] >= P["REL_AREA"] * top]
    return sorted(counted, key=lambda f: (f["pose"]["distance"], f["step"]))[:MAX_VIEWS]


def fused_accept(per_view, target, P, size=None, info=None):
    """The fused SAM3 verdict with the size opinion as a veto; fills ``info`` with both verdicts when given."""
    fused = SEL.fuse_views(per_view, target)
    accept, before = fused["accept"], fused["belief"]
    lik = after = None
    if P.get("SIZE") and size is not None and before:
        lik = SZ.likelihood(size.get("W"), size.get("complete"), target, list(before))
        after = SZ.update(before, lik)
        accept = SZ.top(after, target) == target
    if info is not None:
        def r6(d):
            return None if d is None else {c: round(v, 6) for c, v in d.items()}
        info.update({"applied": bool(lik) and any(v != 1.0 for v in lik.values()),
                     "accept_before": fused["accept"], "accept_after": accept,
                     "belief_before": before, "likelihood": r6(lik), "belief_after": r6(after)})
    return accept


def verify(counted, target, P, size=None, info=None):
    """"correct" or "wrong" from SAM3 fused over the chosen views; "wrong" when no view carries SAM3 scores."""
    views = chosen_views(counted, P)
    per_view = [{"scores": (f["jev"].get("sam3") or {}).get("scores")} for f in views]
    if not any(SEL.matched(v) and f["mask"]["area"] > 0 for v, f in zip(per_view, views)):
        return "wrong"
    return "correct" if fused_accept(per_view, target, P, size, info) else "wrong"


def p_consistent(belief):
    """P(JEV's top name outweighs its runner-up) under the Dirichlet belief, whatever the names (target-free)."""
    from scipy.special import betainc
    a = np.sort(np.asarray(belief.alpha, float))[::-1]
    return 1 - betainc(a[0], a[1], 0.5)


def sure(belief, P):
    """The trigger: JEV names the object the same way across the counted views."""
    return p_consistent(belief) >= P["P_STAR"]
