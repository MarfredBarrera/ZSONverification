"""Accept/reject rules from SAM3 scores: competing vocabulary, top-1, and the multi-view decision ``fuse_views``."""

PARTS = {"couch": ("cushion",), "chair": ("cushion",), "bed": ("cushion",)}
ALIASES = {
    "cushion": ("pillow",),
    "picture": ("photo", "photo mount"),
    "potted plant": ("flowerpot", "decorative plant"),
    "chest of drawers": ("dresser", "nightstand"),
    "cabinet": ("nightstand",),
    "table": ("nightstand",),
    "counter": ("island",),
    "window": ("window glass",),
    "shower": ("shower glass",),
    "stool": ("ottoman", "footrest", "footstool"),
    "bed": ("bedframe",),
    "exercise equipment": ("exercise bike",),
    "appliance": ("refrigerator", "freezer", "microwave", "dishwasher", "coffee machine", "boiler"),
}


def same_object(a, b):
    """True when names ``a`` and ``b`` denote the same object (equal, trailing-word head noun, or alias)."""
    a, b = a.lower().strip(), b.lower().strip()
    return (a == b or a.endswith(" " + b) or b.endswith(" " + a)
            or b in ALIASES.get(a, ()) or a in ALIASES.get(b, ()))


def competitors(vocabulary, target):
    """``vocabulary`` plus ``target``, without the target's parts and other names of it."""
    return [c for c in dict.fromkeys([*vocabulary, target])
            if c == target or (c not in PARTS.get(target, ()) and not same_object(c, target))]


def top1(scores):
    """The highest-scoring category; ties keep vocabulary order."""
    return max(scores, key=scores.get)


FUSE_SCALE = 2.0


def matched(view):
    """True when SAM3 scored something above 0 in ``view`` (``{scores}``)."""
    return bool(view.get("scores")) and any(s > 0 for s in view["scores"].values())


def fuse_views(per_view, target):
    """Fuse per-view SAM3 scores as evidential opinions; accept iff the target has the highest belief."""
    used = [v for v in per_view if matched(v)]
    if not used:
        return {"accept": False, "label": None, "belief": None, "uncertainty": None, "n_used": 0}
    categories = sorted({c for v in used for c in v["scores"]})
    K = len(categories)
    b = u = None
    for view in used:
        e = [FUSE_SCALE * max(float(view["scores"].get(c, 0.0)), 0.0) for c in categories]
        S = sum(e) + K
        b2, u2 = [x / S for x in e], K / S
        if b is None:
            b, u = b2, u2
            continue
        conflict = sum(b) * sum(b2) - sum(x * y for x, y in zip(b, b2))
        z = max(1.0 - conflict, 1e-12)
        b, u = [(x * y + x * u2 + y * u) / z for x, y in zip(b, b2)], u * u2 / z
    belief = dict(zip(categories, b))
    label = max(categories, key=lambda c: (belief[c], c == target))
    return {"accept": label == target, "label": label, "belief": {c: round(v, 6) for c, v in belief.items()},
            "uncertainty": round(u, 6), "n_used": len(used)}

