"""Self-trigger arm: the verification pipeline is the planner's target perception.

The planner only explores and navigates. Every step SAM3 (``client.detect(url, rgb, gate.episode["target"])``, score >= 0.3
as in the approach) finds the target, the detections get stable ids (``Clusters``) and go to ``gate.observe`` as the
target detections (label 0). A cluster the gate has not decided is judged at once (``gate.handle`` with a synthesized
request: accept / reject / defer / approach), and the planner receives target masks only for accepted clusters; what the planner would have taken from a cluster's earlier sightings is held (the
last ``HELD_MAX`` per cluster) and handed over when the cluster is accepted (``route``). A request the planner then sends for an accepted object is answered by mapping it
to our cluster (``accepted_cluster``): no second judgement.

    trigger = SelfTrigger(gate)                         # per episode, after gate.start_episode
    ids = trigger.assign(centroids)                     # cluster id per detection (None without a centroid)
    accepted, released = trigger.route(ids, payloads)   # what the planner gets from this step's detections
    gate.observe(..., fusion=trigger.clusters.fusion())
    for cid in trigger.undecided(): state = gate.handle(trigger.request(cid), trigger.clusters.fusion(), step)
"""
from nav.gate.clusters import Clusters
from nav.gate.evidence import MATCH_DISTANCE_M
from nav.gate.gate import ACCEPTED, UNVERIFIED

HELD_MAX = 8   # sightings kept per undecided cluster


class SelfTrigger:
    def __init__(self, gate, clusters=None):
        """``clusters``: the planner adapter's own Clusters when it keeps one (VLFM's recorder), else a new one."""
        self.gate = gate
        self.clusters = clusters if clusters is not None else Clusters(MATCH_DISTANCE_M)
        self.seq = 0
        self.held = {}   # cluster id -> payloads of its sightings the planner has not been given

    def assign(self, centroids):
        """Cluster id of each detection's world centroid (x, y); None for a detection without one."""
        return [None if c is None else self.clusters.add(c) for c in centroids]

    def state(self, cid):
        return self.gate.clusters.get(cid, {}).get("state", UNVERIFIED)

    def undecided(self):
        """Clusters the gate has not decided (new, or reopened by a new view)."""
        return [cid for cid in range(len(self.clusters.sums)) if self.state(cid) == UNVERIFIED]

    def request(self, cid, **approach):
        """The VerificationRequest the planner would have sent for cluster ``cid`` (``approach``: a re-request's fields)."""
        self.seq += 1
        return self.clusters.request(cid, self.seq, **approach)

    def accepted_cluster(self, request):
        """Our accepted cluster nearest the planner's request (its cluster or stop position); raises when there is none:
        the planner only knows accepted objects."""
        xy = (request["centroid_x"], request["centroid_y"])
        cid = self.clusters.nearest(xy, 2 * MATCH_DISTANCE_M)
        if cid is None or self.state(cid) != ACCEPTED:
            raise RuntimeError(f"planner request {request} matches no accepted cluster (nearest {cid}, state "
                               f"{None if cid is None else self.state(cid)})")
        return cid

    def route(self, ids, payloads):
        """What the planner gets after this step's decisions. ``ids``: ``assign``'s cluster id per detection, ``payloads``:
        what the planner takes from each detection (a point cloud, a mask with its depth). -> (indices into ``ids`` of the
        detections of accepted clusters, the held payloads of clusters accepted since the last call). The others are held."""
        accepted = [i for i, cid in enumerate(ids) if cid is not None and self.state(cid) == ACCEPTED]
        for i, cid in enumerate(ids):
            if cid is not None and i not in accepted:
                self.held.setdefault(cid, []).append(payloads[i])
                del self.held[cid][:-HELD_MAX]
        return accepted, [p for cid in [c for c in self.held if self.state(c) == ACCEPTED] for p in self.held.pop(cid)]
