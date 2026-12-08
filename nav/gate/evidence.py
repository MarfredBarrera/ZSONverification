"""Target detections stored per world cell and ranked by readability."""
import math

MATCH_DISTANCE_M = 0.75
FULL_VIEW_AREA_FRACTION = 0.10


def view_quality(score, area_fraction, clipped=False):
    """Readability of a view: mask area up to a readable size times detector score, down-weighted when clipped."""
    readable = min(1.0, area_fraction / FULL_VIEW_AREA_FRACTION)
    quality = readable * max(float(score) if score is not None else 0.0, 0.05)
    return quality * (0.7 if clipped else 1.0)


def mask_touches_border(mask):
    """True when a mask runs off the frame, so the object is only partly shown."""
    binary = mask > 0
    return bool(
        binary[0].any() or binary[-1].any() or binary[:, 0].any() or binary[:, -1].any()
    )


class EvidenceStore:
    """Detections bucketed by world cell; each cell keeps its most readable views plus its newest."""

    def __init__(self, cell_m=MATCH_DISTANCE_M, per_cell=8, max_total=256):
        self.cell_m, self.per_cell, self.max_total = cell_m, per_cell, max_total
        self.cells = {}

    def __iter__(self):
        for items in self.cells.values():
            yield from items

    def __len__(self):
        return sum(len(items) for items in self.cells.values())

    def add(self, item):
        """``item`` needs "centroid" (x, y), "quality" and "step"."""
        key = (math.floor(item["centroid"][0] / self.cell_m), math.floor(item["centroid"][1] / self.cell_m))
        items = self.cells.setdefault(key, [])
        items.append(item)
        if len(items) > self.per_cell + 1:
            self._drop_worst(items)
        while len(self) > self.max_total:
            crowded = max(self.cells.values(), key=len)
            if len(crowded) < 2:
                break
            self._drop_worst(crowded)

    @staticmethod
    def _drop_worst(items):
        newest = max(items, key=lambda e: e["step"])
        items.remove(min((e for e in items if e is not newest), key=lambda e: e["quality"]))
