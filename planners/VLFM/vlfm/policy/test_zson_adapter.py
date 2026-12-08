"""No GPU: python -m unittest vlfm.policy.test_zson_adapter (vlfm container)."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("ZSON_VERIFIER_URL", "http://unused")
os.environ.setdefault("ZSOS_LOG_DIR", "/tmp/zson_adapter_test")

from vlfm.policy import zson_adapter as Z  # noqa: E402
from nav.gate.clusters import Clusters  # noqa: E402


class FakeGate:
    """Records requests; answers with the queued states / handoffs."""

    def __init__(self, states, handoffs=()):
        self.clusters, self.requests = {}, []
        self.states, self.handoffs = list(states), list(handoffs)
        self.pending = {"approach_id": 1, "object": (5.0, 0.0), "camera": (0.0, 0.0), "max_steps": 40}

    def approach_handoff(self, request, last):
        return self.handoffs.pop(0) if request.get("approach_id") else None

    def handle(self, request, fusion, step, frame=None):
        self.requests.append(request)
        state = self.states.pop(0)
        self.clusters[request["cluster_id"]] = {"state": state if state != 3 else 0}
        return state

    def approach_close(self, request, last):
        return False

    def pending_approach(self, cluster_id):
        return self.pending


def adapter(gate):
    policy = SimpleNamespace(_num_steps=10, _pointnav_stop_radius=0.9, _target_object="chair",
                             _object_map=SimpleNamespace(has_object=lambda t: False),
                             _pointnav=lambda point, stop: ("pointnav", tuple(point), stop))
    policy._rec = SimpleNamespace(clusters=Clusters(0.75),
                                  last={"pose": (0.0, 0.0, 0.0), "masks": [], "centroids": [], "rgb": None, "depth": None})
    a = Z.ZSONAdapter(policy)
    a.gate, a.native, a.live, a.seq = gate, None, None, 0
    a.new_views = set()
    a.clusters.add((2.0, 0.0))
    a.clusters.add((8.0, 8.0))
    return a


class ClustersTest(unittest.TestCase):
    def test_ids_are_stable_and_centroids_are_means(self):
        c = Clusters(0.75)
        self.assertEqual([c.add((0, 0)), c.add((5, 5)), c.add((0.5, 0)), c.add((5, 5.6))], [0, 1, 0, 1])
        self.assertEqual(c.add((0, 3)), 2)
        np.testing.assert_allclose(c.centroid(0), (0.25, 0))
        self.assertEqual(c.nearest((4, 4)), 1)
        self.assertIsNone(c.nearest((50, 50), within=2.0))
        self.assertEqual([x["id"] for x in c.fusion()["clusters"]], [0, 1, 2])


class PlumbingTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(Z.ZSONAdapter, "_frame", return_value=None)
        patch.start()
        self.addCleanup(patch.stop)

    def test_accept_then_no_second_request(self):
        a = adapter(FakeGate([1]))
        self.assertIsNone(a._decide(np.array([2.1, 0.0])))
        self.assertTrue(a.accepted_candidate)
        self.assertIsNone(a._decide(np.array([2.1, 0.0])))
        self.assertEqual([r["cluster_id"] for r in a.gate.requests], [0])

    def test_reject_hides(self):
        a = adapter(FakeGate([-1]))
        self.assertIs(a._decide(np.array([8.0, 8.1])), Z.HIDDEN)
        self.assertEqual(a.gate.requests[0]["cluster_id"], 1)
        self.assertIs(a._decide(np.array([8.0, 8.1])), Z.HIDDEN)
        self.assertEqual(len(a.gate.requests), 1)

    def test_native_approach_then_rereq_then_live(self):
        a = adapter(FakeGate([3, 3], ["planner"]))
        a.gate.states = [3]
        with mock.patch.object(Z.ZSONAdapter, "_live_start", return_value="live") as live:
            self.assertEqual(a._decide(np.array([2.0, 0.0])), ("pointnav", (5.0, 0.0), False))
            self.assertEqual(a.native, {"cluster": 0, "start": 10})
            a.policy._num_steps = 15
            self.assertEqual(a._decide(None), ("pointnav", (5.0, 0.0), False))
            self.assertEqual(len(a.gate.requests), 1)
            a.last["pose"] = (4.5, 0.0, 0.0)
            self.assertEqual(a._decide(None), "live")
        r = a.gate.requests[0]
        self.assertEqual(live.call_args.args[0], 0)
        self.assertEqual(live.call_args.args[1]["approach_id"], 1)
        self.assertEqual(live.call_args.args[1]["viewpoint_status"], 1)
        self.assertEqual(live.call_args.args[1]["approach_steps"], 5)
        self.assertIsNone(a.native)
        self.assertEqual(r["cluster_id"], 0)

    def test_new_view_is_early_rerequest(self):
        a = adapter(FakeGate([3], ["native"]))
        a._decide(np.array([2.0, 0.0]))
        a.policy._num_steps = 12
        a.new_views = {0}
        self.assertEqual(a._decide(None), ("pointnav", (5.0, 0.0), False))
        self.assertEqual(a.gate.requests, [a.gate.requests[0]])


if __name__ == "__main__":
    unittest.main()
