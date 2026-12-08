"""VerificationGate logic with a fake server (no ROS, no GPU)."""
import json
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nav.gate.gate import DEFERRED, REJECTED, UNVERIFIED, VerificationGate, target_name

SETTINGS = {"selector": "jev_sam3", "multiview": True}
RGB = np.full((48, 64, 3), 120, dtype=np.uint8)


def mask(size):
    """A centred square target mask of side ``size`` px."""
    m = np.zeros((48, 64), dtype=np.uint8)
    m[24 - size // 2:24 + size // 2, 32 - size // 2:32 + size // 2] = 1
    return m


def request(cluster_id=3, centroid=(2.0, 0.0), seq=1, at_stop=False):
    return {"seq": seq, "cluster_id": cluster_id, "centroid_x": centroid[0], "centroid_y": centroid[1],
            "confidence": 0.6, "observation_num": 3, "expl_result": 1, "at_stop": at_stop}


class GateTests(unittest.TestCase):
    def setUp(self):
        self.calls, self.accept, self.server_down = [], False, False
        self.folder = tempfile.mkdtemp()

        def verify(url, rgb, m, target, request_id=None, timeout=None):
            self.calls.append({"target": target, "area": int(m.sum()), "request_id": request_id})
            if self.server_down:
                raise TimeoutError("timed out")
            return {"ok": True, "verdict": {"status": "correct" if self.accept else "wrong", "source": "sam3",
                                            "label": target if self.accept else "picture"}}

        self.gate = VerificationGate({"enabled": True, "log_dir": self.folder + "/{video_output_path}"}, "v",
                                     verify=verify, camera={"hfov": 79, "width": 64, "height": 48},
                                     ping=lambda url, timeout: {"ok": True, "settings": SETTINGS})
        self.gate.start_episode(7, "scene", "ep", "potted_plant", goal_object_ids=["42"])

    def observe(self, step, size, centroid, camera=(0.0, 0.0), instances=None, fusion=None):
        return self.gate.observe(step, RGB, [mask(size)], [0], [0.5], [centroid],
                                 [instances or [{"id": "42", "pixels": 10}]], (*camera, 0.0),
                                 -math.radians(30), fusion)

    def test_target_name(self):
        self.assertEqual(target_name("potted_plant"), "potted plant")
        self.assertEqual(target_name("table | dining table | desk"), "table")

    def test_evidence_matching(self):
        self.observe(1, 4, (2.1, 0.0))
        self.observe(2, 16, (2.2, 0.1))
        self.observe(3, 30, (5.0, 0.0))
        evidence, distance = self.gate.select_evidence(3, (2.0, 0.0))
        self.assertEqual(evidence["step"], 2)
        self.assertAlmostEqual(distance, math.hypot(0.2, 0.1), places=6)
        evidence, distance = self.gate.select_evidence(3, (4.0, 0.0))
        self.assertEqual(evidence["step"], 3)
        self.assertEqual(self.gate.select_evidence(3, (9.0, 9.0)), (None, None))
        self.observe(4, 20, (7.0, 0.0), fusion={"clusters": [{"id": 5, "centroid": [7.1, 0.0]}]})
        self.assertEqual(self.gate.select_evidence(5, (9.0, 0.0))[0]["step"], 4)

    def test_handle_and_logs(self):
        self.observe(1, 16, (2.0, 0.0))
        self.assertEqual(self.gate.handle(request(), step=1), REJECTED)
        self.assertEqual(self.calls[-1]["target"], "potted plant")
        self.accept = True
        self.observe(2, 16, (5.0, 0.0))
        self.assertEqual(self.gate.handle(request(cluster_id=4, centroid=(5.0, 0.0), seq=2), step=2), 1)
        lines = [json.loads(line) for line in open(os.path.join(self.folder, "v", "decisions.jsonl"))]
        self.assertEqual([line["state"] for line in lines], [-1, 1])
        self.assertTrue(lines[0]["ground_truth"]["is_correct_instance"])
        self.assertEqual(lines[0]["server"], SETTINGS)
        self.assertEqual(lines[0]["camera"], {"hfov": 79, "width": 64, "height": 48})
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "v", "epi7_potted_plant", "c3_s1", "input.jpg")))
        self.assertEqual(self.gate.finish_episode()["rejected"], 1)

    def test_errors_reject_and_no_evidence_defers(self):
        self.assertEqual(self.gate.handle(request(), step=1), DEFERRED)
        self.observe(2, 16, (2.0, 0.0))
        self.server_down = True
        self.assertEqual(self.gate.handle(request(cluster_id=4, seq=2), step=2), REJECTED)
        counts = self.gate.finish_episode()
        self.assertEqual((counts["errors"], counts["deferred"], counts["rejected"]), (1, 1, 1))

    def test_no_evidence_defer(self):
        """No view defers; the stop re-verifies by position and rejects without a view."""
        self.assertEqual(self.gate.handle(request(), step=1), DEFERRED)
        self.assertEqual(self.calls, [])
        self.observe(2, 16, (2.1, 0.0))
        self.accept = True
        self.assertEqual(self.gate.handle(request(seq=2, centroid=(2.1, 0.0), at_stop=True), step=3), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.gate.handle(request(cluster_id=8, centroid=(9.0, 9.0), seq=3, at_stop=True),
                                          step=4), REJECTED)
        lines = [json.loads(line) for line in open(os.path.join(self.folder, "v", "decisions.jsonl"))]
        self.assertEqual([(line["policy"], line["state"]) for line in lines],
                         [("on_no_evidence=defer", DEFERRED), (None, 1), ("on_no_evidence=defer", REJECTED)])
        counts = self.gate.finish_episode()
        self.assertEqual((counts["deferred"], counts["rejected"]), (1, 1))

    def test_recheck_cooldown(self):
        self.observe(1, 16, (2.0, 0.0), camera=(0.0, 0.0))
        self.assertEqual(self.gate.handle(request(), step=1), REJECTED)
        self.assertEqual(self.observe(10, 16, (2.0, 0.0), camera=(0.0, 3.0)), [])
        self.assertEqual(self.observe(30, 16, (2.0, 0.0), camera=(0.2, 0.0)), [])
        self.assertEqual(self.observe(31, 20, (2.0, 0.0), camera=(1.0, 1.0)), [3])
        self.assertEqual(self.gate.clusters[3]["state"], UNVERIFIED)
        self.gate.handle(request(seq=2), step=32)
        self.assertEqual(self.gate.clusters[3]["used"][-1]["camera"], (1.0, 1.0))
        patcher = patch("nav.gate.gate.MAX_CHECKS", 5)
        patcher.start()
        self.assertEqual(self.observe(60, 16, (2.0, 0.0), camera=(1.0, 1.5)), [])
        self.assertEqual(self.observe(61, 16, (2.0, 0.0), camera=(1.4, -0.3)), [3])
        self.gate.handle(request(seq=3), step=62)
        patcher.stop()
        self.assertEqual(self.observe(100, 16, (2.0, 0.0), camera=(3.0, -2.0)), [])

    def test_eviction_keeps_other_objects(self):
        for step in range(1, 70):
            self.observe(step, 16, (2.0 + 0.01 * (step % 5), 0.0))
        self.observe(70, 2, (6.0, 1.0))
        self.assertLessEqual(len(self.gate.evidence), 8 + 1 + 1)
        self.gate.handle(request(cluster_id=9, centroid=(6.0, 1.0)), step=71)
        self.assertEqual((len(self.calls), self.calls[-1]["area"]), (1, 4))
        self.observe(72, 2, (2.0, 0.0))
        self.assertIn(72, [e["step"] for e in self.gate.evidence])

    def test_evidence_bound(self):
        self.gate.evidence.max_total = 20
        for step in range(1, 200):
            self.observe(step, 16, (0.8 * (step % 40), 0.0))
        self.assertLessEqual(len(self.gate.evidence), 40)
        self.assertEqual(len(self.gate.evidence.cells), 40)

    def test_nearby_object_gets_its_own_check(self):
        self.observe(1, 16, (2.0, 0.0))
        self.assertEqual(self.gate.handle(request(cluster_id=3), step=1), REJECTED)
        self.observe(5, 16, (2.6, 0.0))
        self.accept = True
        self.assertEqual(self.gate.handle(request(cluster_id=4, centroid=(2.6, 0.0), seq=2), step=5), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.gate.clusters[4]["used"][0]["camera"], (0.0, 0.0))
        self.assertEqual(self.gate.clusters[4]["checks"], 1)

    def test_view_nearer_another_cluster_is_not_evidence(self):
        fusion = {"clusters": [{"id": 3, "centroid": [2.0, 0.0]}]}
        self.observe(1, 30, (2.0, 0.0), fusion=fusion)
        self.observe(2, 8, (2.6, 0.0), fusion=fusion)
        evidence, _ = self.gate.select_evidence(4, (2.6, 0.0))
        self.assertEqual(evidence["step"], 2)

    def test_cached_verdict_for_respawn(self):
        self.observe(1, 16, (2.0, 0.0))
        self.assertEqual(self.gate.handle(request(cluster_id=3), step=1), REJECTED)
        self.accept = True
        self.assertEqual(self.gate.handle(request(cluster_id=8, centroid=(2.1, 0.0), seq=2), step=3), REJECTED)
        self.assertEqual(len(self.calls), 1)

    def test_at_stop_matches_the_stop_position(self):
        self.observe(1, 16, (6.0, 0.0), fusion={"clusters": [{"id": 5, "centroid": [3.0, 0.0]}]})
        self.accept = True
        self.assertEqual(self.gate.handle(request(cluster_id=5, centroid=(6.1, 0.0), at_stop=True), step=2), 1)
        self.assertEqual(len(self.calls), 1)

    def test_position_request(self):
        self.observe(1, 16, (4.0, 4.0))
        self.accept = True
        self.assertEqual(self.gate.handle(request(cluster_id=-1, centroid=(4.2, 4.0), at_stop=True), step=2), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn(-1, self.gate.clusters)
        line = json.loads(open(os.path.join(self.folder, "v", "decisions.jsonl")).readline())
        self.assertTrue(line["at_stop"])

    def test_consecutive_errors_abort(self):
        self.server_down = True
        for step in range(1, 3):
            self.observe(step, 16, (2.0 * step, 0.0))
            self.assertEqual(self.gate.handle(request(cluster_id=step, centroid=(2.0 * step, 0.0)), step=step),
                             REJECTED)
        self.observe(3, 16, (6.0, 0.0))
        with self.assertRaises(RuntimeError):
            self.gate.handle(request(cluster_id=3, centroid=(6.0, 0.0)), step=3)
        self.gate.consecutive_errors = 0
        self.server_down = False
        self.observe(4, 16, (8.0, 0.0))
        self.gate.handle(request(cluster_id=4, centroid=(8.0, 0.0)), step=4)
        self.assertEqual(self.gate.consecutive_errors, 0)

    def test_unknown_setting_raises(self):
        with self.assertRaises(ValueError):
            VerificationGate({"on_error": "accept"}, "v")


if __name__ == "__main__":
    unittest.main()
