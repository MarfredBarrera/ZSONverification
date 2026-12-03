"""SelfTrigger with a fake server (no GPU):

    python -m unittest nav.gate.test_self_trigger
"""
import math
import tempfile
import unittest

import numpy as np

from nav.gate.gate import ACCEPTED, REJECTED, UNVERIFIED, VerificationGate
from nav.gate.self_trigger import SelfTrigger

RGB = np.full((48, 64, 3), 120, dtype=np.uint8)
MASK = np.zeros((48, 64), np.uint8)
MASK[16:32, 24:40] = 1


class SelfTriggerTests(unittest.TestCase):
    def setUp(self):
        self.accept = False

        def verify(url, rgb, m, target, input_elevation=0.0, request_id=None, timeout=None):
            return {"ok": True, "view_image": None, "verdict": {"accepted": self.accept, "label": target}}

        self.gate = VerificationGate({"enabled": True, "log_dir": tempfile.mkdtemp()}, "v", verify=verify,
                                     ping=lambda url, timeout: {"ok": True, "settings": {"selector": "vqf"}})
        self.gate.start_episode(0, "scene", "ep", "potted_plant")
        self.trigger = SelfTrigger(self.gate)

    def see(self, step, centroid):
        """One step with one SAM3 detection at ``centroid``: the cluster id."""
        (cid,) = self.trigger.assign([centroid])
        self.gate.observe(step, RGB, [MASK], [0], [0.9], [centroid], None, (0.0, 0.0, 0.0), -math.radians(30),
                          self.trigger.clusters.fusion())
        return cid

    def test_judge_new_clusters_then_planner_request(self):
        a, b = self.see(1, (2.0, 0.0)), self.see(2, (6.0, 0.0))
        self.assertEqual(self.trigger.undecided(), [a, b])
        self.assertEqual(self.see(3, (2.1, 0.0)), a)   # the same object keeps its id
        self.assertEqual(self.gate.handle(self.trigger.request(a), self.trigger.clusters.fusion(), 3), REJECTED)
        self.accept = True
        self.assertEqual(self.gate.handle(self.trigger.request(b), self.trigger.clusters.fusion(), 3), ACCEPTED)
        self.assertEqual(self.trigger.undecided(), [])
        self.assertEqual(self.trigger.route([a, b, None], "xyz"), ([1], []))
        # the planner knows only b: its request maps to our cluster, a rejected object is an error
        planner = {"cluster_id": 0, "centroid_x": 6.3, "centroid_y": 0.1, "at_stop": False}
        self.assertEqual(self.trigger.accepted_cluster(planner), b)
        with self.assertRaises(RuntimeError):
            self.trigger.accepted_cluster({**planner, "centroid_x": 2.0, "centroid_y": 0.0})
        with self.assertRaises(RuntimeError):
            self.trigger.accepted_cluster({**planner, "centroid_x": 20.0})

    def test_sightings_are_held_until_the_cluster_is_accepted(self):
        a = self.see(1, (2.0, 0.0))
        self.assertEqual(self.trigger.route([a], ["far"]), ([], []))
        self.assertEqual(self.trigger.route([a], ["near"]), ([], []))
        self.accept = True
        self.gate.handle(self.trigger.request(a), self.trigger.clusters.fusion(), 3)
        self.assertEqual(self.trigger.route([None], ["lost"]), ([], ["far", "near"]))   # released at once, even unseen
        self.assertEqual(self.trigger.route([a], ["now"]), ([0], []))
        for k in range(20):   # an undecided cluster keeps its newest sightings only
            self.trigger.route([5], [k])
        self.assertEqual(self.trigger.held[5], list(range(12, 20)))

    def test_reopened_cluster_is_undecided_again(self):
        a = self.see(1, (2.0, 0.0))
        self.gate.handle(self.trigger.request(a), self.trigger.clusters.fusion(), 1)
        self.assertEqual(self.trigger.state(a), REJECTED)
        self.gate.clusters[a]["state"] = UNVERIFIED   # what gate.observe's re-check does
        self.assertEqual(self.trigger.undecided(), [a])


if __name__ == "__main__":
    unittest.main()
