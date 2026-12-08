"""Gate approach logic with a fake server (no ROS, no GPU)."""
import json
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nav.gate.gate import ACCEPTED, APPROACH, DEFERRED, REJECTED, UNVERIFIED, VerificationGate

RGB = np.full((48, 64, 3), 120, dtype=np.uint8)
OBJECT = (2.0, 0.0)


def mask(size):
    m = np.zeros((48, 64), dtype=np.uint8)
    m[24 - size // 2:24 + size // 2, 32 - size // 2:32 + size // 2] = 1
    return m


def request(cluster_id=3, centroid=OBJECT, seq=1, at_stop=False, approach_id=0, status=0, steps=0):
    return {"seq": seq, "cluster_id": cluster_id, "centroid_x": centroid[0], "centroid_y": centroid[1],
            "confidence": 0.6, "observation_num": 3, "expl_result": 1, "at_stop": at_stop,
            "approach_id": approach_id, "viewpoint_status": status, "viewpoint_x": 0.0, "viewpoint_y": 0.0,
            "approach_steps": steps}


def decisions(folder):
    with open(os.path.join(folder, "v", "decisions.jsonl"), encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def jev_verdict(status):
    return {"accepted": status == "correct", "label": "potted plant" if status != "wrong" else "vase",
            "status": status, "source": "jev" if status == "insufficient" else "sam3"}


SETTINGS = {"selector": "jev_sam3"}


class ApproachTests(unittest.TestCase):
    def setUp(self):
        self.calls, self.statuses = [], []
        self.folder = tempfile.mkdtemp()

        def verify(url, rgb, m, target, request_id=None, timeout=None):
            self.calls.append(request_id)
            return {"ok": True, "verdict": jev_verdict(self.statuses.pop(0))}

        self.verify = verify
        self.gate = self.make_gate()

    def make_gate(self, settings=None, **cfg):
        gate = VerificationGate({"enabled": True, "log_dir": self.folder + "/{video_output_path}", **cfg}, "v",
                                verify=self.verify,
                                ping=lambda url, timeout: {"ok": True, "settings": settings or SETTINGS})
        gate.start_episode(7, "scene", "ep", "potted_plant", goal_object_ids=["42"], max_episode_steps=500)
        return gate

    def observe(self, step, camera, centroid=OBJECT, size=16, fusion=None):
        return self.gate.observe(step, RGB, [mask(size)], [0], [0.5], [centroid],
                                 [[{"id": "42", "pixels": 10}]], (*camera, 0.0), -math.radians(30), fusion)

    def insufficient_then(self, *statuses):
        self.statuses += ["insufficient", *statuses]

    def approach(self, cluster_id=3, centroid=OBJECT, step=1, camera=(0.0, 0.0)):
        self.observe(step, camera, centroid)
        self.statuses.append("insufficient")
        self.assertEqual(self.gate.handle(request(cluster_id, centroid), step=step), APPROACH)

    def bank(self, cluster_id=3):
        return [(b["step"], b["index"]) for b in self.gate.clusters[cluster_id].get("bank", [])]

    def test_verdict_mapping(self):
        for cluster_id, status, expected in ((3, "correct", ACCEPTED), (4, "wrong", REJECTED),
                                             (5, "insufficient", APPROACH)):
            centroid = (2.0 + 3 * cluster_id, 0.0)
            self.observe(cluster_id, (centroid[0] - 2.0, 0.0), centroid)
            self.statuses.append(status)
            self.assertEqual(self.gate.handle(request(cluster_id, centroid, seq=cluster_id), step=cluster_id),
                             expected)
        self.assertEqual(self.gate.pending_approach(5), {"approach_id": 1, "object": (17.0, 0.0),
                                                         "camera": (15.0, 0.0), "max_steps": 40})
        self.assertIsNone(self.gate.pending_approach(3))
        counts = self.gate.finish_episode()
        self.assertEqual((counts["accepted"], counts["rejected"]), (1, 1))
        line = decisions(self.folder)[-1]
        self.assertEqual((line["state"], line["status"], line["model"], line["approach"]["id"]),
                         (APPROACH, "insufficient", "jev", 1))

    def test_new_view_detection(self):
        self.approach()
        self.assertEqual(self.observe(2, (0.3, 0.0)), [])
        self.assertEqual(self.observe(3, (1.0, 0.0)), [3])
        self.assertEqual(self.observe(3, (1.05, 0.0)), [])
        self.approach(4, (6.0, 0.0), step=10, camera=(4.0, 0.0))
        self.assertEqual(self.observe(11, (4.5, 1.2), centroid=(6.0, 0.0)), [4])

    def test_mismatched_re_request_rejects(self):
        self.assertEqual(self.gate.handle(request(9, (40.0, 0.0), seq=40, approach_id=2, status=1), step=60),
                         REJECTED)
        self.assertEqual(decisions(self.folder)[-1]["policy"], "approach_mismatch")

    def test_cluster_budget(self):
        for n in (1, 2):
            self.observe(n, (0.0, 3.0 * n))
            self.insufficient_then()
            self.assertEqual(self.gate.handle(request(seq=n), step=n), APPROACH)
            self.assertEqual(self.gate.pending_approach(3)["approach_id"], n)
        self.observe(80, (-3.0, 0.0))
        self.insufficient_then()
        self.assertEqual(self.gate.handle(request(seq=3), step=80), REJECTED)
        self.assertEqual(decisions(self.folder)[-1]["policy"], "insufficient,cluster_budget")

    def test_episode_budget(self):
        self.gate.approach_steps_used = 100
        self.observe(1, (0.0, 0.0))
        self.insufficient_then()
        self.gate.handle(request(), step=1)
        self.assertEqual(self.gate.pending_approach(3)["max_steps"], 20)
        result = {"accept": False, "status": "wrong", "by": "belief", "end": None, "actions": 20, "counted": 1,
                  "views": [0], "seconds": 1.0}
        self.assertEqual(self.gate.finish_external_approach(request(), 21, result, "log"), REJECTED)
        self.observe(30, (6.0, 0.0), centroid=(8.0, 0.0))
        self.insufficient_then()
        self.assertEqual(self.gate.handle(request(4, (8.0, 0.0), seq=3), step=30), REJECTED)
        self.assertEqual(decisions(self.folder)[-1]["policy"], "insufficient,episode_budget")

    def test_max_steps_capped_by_episode_end(self):
        self.observe(480, (0.0, 0.0))
        self.insufficient_then()
        self.gate.handle(request(), step=480)
        self.assertEqual(self.gate.pending_approach(3)["max_steps"], 19)
        self.observe(499, (-1.0, 1.0), centroid=(5.0, 0.0))
        self.insufficient_then()
        self.assertEqual(self.gate.handle(request(4, (5.0, 0.0), seq=2), step=499), REJECTED)
        self.assertEqual(decisions(self.folder)[-1]["policy"], "insufficient,episode_end")

    def test_stop_never_stops_on_insufficient(self):
        self.observe(1, (0.0, 0.0))
        self.insufficient_then()
        self.assertEqual(self.gate.handle(request(at_stop=True), step=1), REJECTED)
        self.assertEqual(decisions(self.folder)[-1]["policy"], "insufficient,at_stop")
        self.observe(3, (4.0, 4.0), centroid=(6.0, 4.0))
        self.insufficient_then()
        self.assertEqual(self.gate.handle(request(-1, (6.0, 4.0), seq=3, at_stop=True), step=3), REJECTED)

    def test_stale_approach_dropped_by_ordinary_request(self):
        self.observe(1, (0.0, 0.0))
        self.statuses += ["insufficient", "correct"]
        self.gate.handle(request(), step=1)
        self.observe(2, (1.0, 0.0))
        self.assertEqual(self.gate.handle(request(seq=2), step=2), ACCEPTED)
        self.assertIsNone(self.gate.pending_approach(3))

    def test_sibling_fragments_banked_competitors_excluded(self):
        self.approach()
        self.assertEqual(self.bank(), [(1, 0)])
        siblings = {"clusters": [{"id": 3, "centroid": OBJECT}, {"id": 9, "centroid": (2.1, 0.25)}]}
        self.observe(2, (0.5, 0.0), centroid=(2.1, 0.3), fusion=siblings)
        self.assertEqual(self.bank(), [(1, 0), (2, 0)])
        other = {"clusters": [{"id": 3, "centroid": OBJECT}, {"id": 10, "centroid": (3.0, 0.3)}]}
        self.observe(3, (0.6, 0.0), centroid=(2.6, 0.3), fusion=other)
        self.assertEqual(self.bank(), [(1, 0), (2, 0)])
        self.assertIsNone(self.gate.clusters[3]["approach"]["early"])

    def test_bank_cap_keeps_newest(self):
        patch("nav.gate.gate.MULTIVIEW_BANK", 6).start()
        self.addCleanup(patch.stopall)
        self.approach()
        for step in range(2, 10):
            self.observe(step, (0.1 * step, 0.0), size=22 - 2 * step)
        self.observe(10, (1.2, 0.0), size=2)
        self.assertEqual(self.bank(), [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (10, 0)])

    def test_config_validation(self):
        with self.assertRaisesRegex(ValueError, "jev_sam3"):
            self.make_gate(settings={"selector": "d1"})
        for bad in ({"approach": True}, {"on_error": "accept"}):
            with self.assertRaises(ValueError):
                self.make_gate(**bad)

    def test_first_request_sam3_decides(self):
        self.observe(1, (0.0, 0.0))
        self.statuses.append("correct")
        self.assertEqual(self.gate.handle(request(), step=1), ACCEPTED)
        self.assertEqual(decisions(self.folder)[-1]["model"], "sam3")

    def test_external_approach(self):
        self.gate.approach_planner = "mppi"
        self.observe(1, (0.0, 0.0))
        self.statuses.append("insufficient")
        self.assertEqual(self.gate.handle(request(), step=1), APPROACH)
        self.assertEqual(self.gate.pending_approach(3)["approach_id"], 1)
        self.assertEqual(self.gate.observe(3, RGB, [mask(24)], [0], [0.5], [OBJECT], None, (1.0, 0.0, 0.0), 0.0,
                                           None, external_approach=True), [])
        result = {"accept": True, "status": "correct", "by": "belief", "end": None, "actions": 9, "counted": 3,
                  "views": [0, 4, 9], "seconds": 30.0}
        self.assertEqual(self.gate.finish_external_approach(request(), 10, result, "log"), ACCEPTED)
        line = decisions(self.folder)[-1]
        self.assertEqual(line["policy"], "approach_planner,belief,accept")
        self.assertEqual((line["approach"]["planner"], line["approach"]["steps"]), ("mppi", 9))
        self.assertIsNone(self.gate.pending_approach(3))
        self.assertEqual((self.gate.approach_steps_used, self.gate.finish_episode()["accepted"]), (9, 1))

    def test_approach_handoff(self):
        self.gate.approach_planner = "mppi"
        self.observe(1, (-3.0, 0.0))
        self.statuses.append("insufficient")
        self.assertEqual(self.gate.handle(request(), step=1), APPROACH)
        far = {"pose": (-3.0, 0.0, 0.0), "masks": [mask(24)], "centroids": [OBJECT]}
        near = {"pose": (0.5, 0.0, 0.0), "masks": [mask(24)], "centroids": [OBJECT]}
        hidden = {"pose": (0.5, 0.0, 0.0), "masks": [], "centroids": []}
        self.assertFalse(self.gate.approach_close(request(), far))
        self.assertFalse(self.gate.approach_close(request(), hidden))
        self.assertTrue(self.gate.approach_close(request(), near))
        seen_here = {"pose": (-3.0, 0.0, 0.0), "masks": [], "centroids": []}
        self.gate.clusters[3]["approach"]["object"] = (-1.0, 0.0)
        self.assertTrue(self.gate.approach_close(request(), seen_here))
        self.gate.clusters[3]["approach"]["object"] = OBJECT
        self.assertIsNone(self.gate.approach_handoff(request(), near))
        self.gate.clusters[3]["approach"]["early"] = 5
        self.assertEqual(self.gate.approach_handoff(request(seq=2, approach_id=1, status=4, steps=8), far), "native")
        self.assertIsNone(self.gate.clusters[3]["approach"]["early"])
        self.assertEqual(self.gate.approach_handoff(request(seq=3, approach_id=1, status=4, steps=12), near),
                         "planner")
        self.assertEqual(self.gate.approach_handoff(request(seq=4, approach_id=1, status=1, steps=20), far),
                         "planner")
        self.assertEqual(self.gate.approach_steps_used, 32)


class LiveFrameTest(unittest.TestCase):
    """LiveApproach._object_xz: planner-frame object point -> sim (x, z), whatever the two frames' offset."""

    def test_object_xz(self):
        from nav.approach import geom as G
        from nav.gate.approach import LiveApproach
        live = LiveApproach.__new__(LiveApproach)
        live.G = G
        rng = np.random.default_rng(0)
        for _ in range(20):
            psi, yaw = rng.uniform(-math.pi, math.pi, 2)
            pose_pf = np.array([*rng.uniform(-5, 5, 2), psi])
            position = np.array([rng.uniform(-5, 5), 0.1, rng.uniform(-5, 5)])
            ahead, left = rng.uniform(-3, 3, 2)
            live.object_pf = pose_pf[:2] + ahead * np.array([math.cos(psi), math.sin(psi)]) \
                + left * np.array([-math.sin(psi), math.cos(psi)])
            want = position[[0, 2]] + ahead * G.forward(yaw) + left * G.forward(yaw + math.pi / 2)
            np.testing.assert_allclose(live._object_xz(position, yaw, pose_pf), want, atol=1e-9)
        np.testing.assert_allclose(G.forward(math.pi / 2), [-1.0, 0.0], atol=1e-12)

    def test_goto_turns_toward_a_goal_behind(self):
        from nav.approach import geom as G
        from nav.approach import local_nav as L
        from nav.approach import scene as S
        from nav.gate.approach import LiveApproach
        pos = np.array([1.0, 0.1, -2.0])
        live = LiveApproach.__new__(LiveApproach)
        live.G, live.S = G, S
        live.lmap = L.LocalMap(G.HeightMap(pos[[0, 2]], pos[1]))
        live.pf = L.LocalPathfinder(live.lmap)
        live.pf.refresh(pos)
        live.last_action, live.last_pos, live.goto_stall = None, None, 0
        here = pos[[0, 2]]
        for yaw in (0.0, 2.0):
            self.assertEqual(live._goto(pos, yaw, here + 4.0 * G.forward(yaw)), "move_forward")
            self.assertIn(live._goto(pos, yaw, here + 4.0 * G.forward(yaw + 2.8)), ("turn_left", "turn_right"))
            self.assertEqual(live._goto(pos, yaw, here + 4.0 * G.forward(yaw + 1.2)), "turn_left")


class LiveSeedTest(unittest.TestCase):
    """LiveApproach._seed: the gate's bank views are named and counted through the diversity gate, never commit."""

    def test_seed_counts_distinct_views_only(self):
        from nav.approach import decide as D
        from nav.approach import geom as G
        from nav.gate.approach import LiveApproach
        live = LiveApproach.__new__(LiveApproach)
        live.D, live.G, live.target, live.log = D, G, "potted plant", None
        live.P = {**D.DEFAULTS, "GATE": "replace"}
        live.counted, live.belief, live.result, live.seen = [], None, None, []
        names = []

        def name(rgb, m, sam3):
            names.append(sam3)
            return {"options": ["lamp", "potted plant"], "probabilities": {"lamp": 0.05, "potted plant": 0.95},
                    "sam3": {"scores": {"potted plant": 0.8, "lamp": 0.1}}}
        live._name = name
        big = np.zeros((48, 64), np.uint8)
        big[4:44, 4:60] = 1
        live.bank = [{"step": 3, "index": 0, "rgb": RGB, "mask": big, "camera": (0.0, 0.0), "centroid": (2.0, 0.0)},
                     {"step": 4, "index": 0, "rgb": RGB, "mask": big, "camera": (0.1, 0.0), "centroid": (2.0, 0.0)},
                     {"step": 9, "index": 0, "rgb": RGB, "mask": big, "camera": (2.0, 2.0), "centroid": (2.0, 0.0)},
                     {"step": 10, "index": 0, "rgb": RGB, "mask": mask(8), "camera": (2.0, -2.0), "centroid": (2.0, 0.0)}]
        pose = np.array([0.0, 0.1, 0.0])
        live._seed(pose, 0.0, (0.0, 0.0, 0.0))
        self.assertEqual(len(names), 3)
        self.assertEqual(len(live.counted), 2)
        self.assertEqual(sorted(f["step"] for f in live.counted), [-4, -2])
        self.assertIsNone(live.result)
        self.assertEqual(len(live.seen), 3)
        self.assertIsNotNone(live.belief)


def box(r0, r1, c0, c1, shape=(48, 64)):
    m = np.zeros(shape, bool)
    m[r0:r1, c0:c1] = True
    return m


class AssociateTest(unittest.TestCase):
    """approach.associate: IoU >= ASSOC_MIN against the tracked outline."""

    def test_sconce_above_orchid_rejected(self):
        from nav.gate.approach import associate
        orchid, sconce = box(28, 44, 26, 38), box(4, 14, 28, 36)
        best, ious = associate([sconce], orchid)
        self.assertIsNone(best)
        self.assertEqual(ious[0], 0.0)

    def test_curtain_behind_pedestal_rejected(self):
        from nav.gate.approach import associate
        pedestal = box(20, 46, 26, 36)
        curtain = box(0, 48, 0, 26) | box(0, 18, 26, 64) | box(0, 48, 36, 64)
        best, ious = associate([curtain], pedestal)
        self.assertIsNone(best)
        self.assertLess(ious[0], 0.3)

    def test_whole_bed_around_bench_rejected(self):
        from nav.gate.approach import associate
        bench, bed = box(36, 46, 14, 50), box(4, 46, 4, 60)
        best, ious = associate([bed], bench)
        self.assertIsNone(best)
        self.assertLess(ious[0], 0.3)

    def test_same_size_object_accepted(self):
        from nav.gate.approach import associate
        chair = box(10, 40, 20, 44)
        best, ious = associate([box(0, 8, 0, 64), box(11, 41, 21, 45)], chair)
        self.assertEqual(best, 1)
        self.assertGreater(ious[1], 0.8)

    def test_tiny_fragment_rejected_whole_object_wins(self):
        from nav.gate.approach import associate
        chair, fragment = box(10, 40, 20, 44), box(12, 16, 22, 26)
        best, _ = associate([fragment], chair)
        self.assertIsNone(best)
        best, _ = associate([fragment, box(10, 40, 20, 44)], chair)
        self.assertEqual(best, 1)

    def test_ties_by_detector_score_and_empty_inputs(self):
        from nav.gate.approach import associate
        t = box(10, 30, 10, 30)
        self.assertEqual(associate([t, t], t)[0], 0)
        self.assertEqual(associate([t, t], t, det_scores=[0.4, 0.9])[0], 1)
        self.assertEqual(associate([], t), (None, []))
        self.assertIsNone(associate([t], np.zeros((48, 64), bool))[0])


class LiveIdentityTest(unittest.TestCase):
    """LiveApproach._reference / _detect: the seed mask before O exists, SAM3 candidates through associate."""

    def _live(self):
        from nav.gate.approach import LiveApproach
        live = LiveApproach.__new__(LiveApproach)
        live.cloud, live.object_pf, live.target, live.tag, live.actions, live.url = \
            np.zeros((0, 3)), np.array([2.0, 0.0]), "potted plant", "t", 0, "http://x"
        return live

    def test_seed_is_nearest_centroid_within_seed_m(self):
        live = self._live()
        a, b = box(5, 15, 5, 15), box(30, 40, 30, 40)
        ref, source = live._reference(np.ones((48, 64)), [a, b], [(2.6, 0.0), (2.1, 0.1)])
        self.assertEqual(source, "seed")
        self.assertTrue((ref == b).all())
        ref, source = live._reference(np.ones((48, 64)), [a], [(4.0, 0.0)])
        self.assertEqual((source, int(ref.sum())), ("none", 0))

    def test_detect_takes_overlapping_candidate_only(self):
        import base64
        import cv2
        from unittest import mock
        live = self._live()
        orchid, sconce = box(28, 44, 26, 38), box(4, 14, 28, 36)

        def cand(m, word, score):
            return {"mask": base64.b64encode(cv2.imencode(".png", m.astype(np.uint8) * 255)[1]).decode(),
                    "word": word, "score": score, "scores": {word: score}}
        reply = {"ok": True, "candidates": [cand(sconce, "lamp", 0.9), cand(orchid[:, :] & box(30, 44, 0, 64),
                                                                            "potted plant", 0.6)]}
        with mock.patch("nav.gate.client._call", return_value=reply):
            det = live._detect(RGB, orchid, None, None)
            self.assertEqual(det["word"], "potted plant")
            reply["candidates"] = reply["candidates"][:1]
            self.assertIsNone(live._detect(RGB, orchid, None, None))

    def test_detect_seeds_by_nearest_centre_without_outline(self):
        """No ApexNav seed and no O yet: the SAM3 candidate whose 3D centre is nearest the object point seeds."""
        import base64
        import types
        import cv2
        from unittest import mock
        from nav.approach import geom as G
        live = self._live()
        live.sim, live.G = None, G
        live.S = types.SimpleNamespace(
            camera=lambda sim: (None, None),
            backproject=lambda d, m, *cam: np.array([[np.nonzero(m)[1].mean() / 10, 0.0, 0.0]]) if m.any()
            else np.zeros((0, 3)))
        far, near = box(10, 20, 2, 8), box(10, 20, 18, 24)

        def cand(m, word):
            return {"mask": base64.b64encode(cv2.imencode(".png", m.astype(np.uint8) * 255)[1]).decode(),
                    "word": word, "score": 0.8, "scores": {word: 0.8}}
        reply = {"ok": True, "candidates": [cand(far, "lamp"), cand(near, "potted plant")]}
        empty = np.zeros((48, 64), bool)
        with mock.patch("nav.gate.client._call", return_value=reply):
            det = live._detect(RGB, empty, np.ones((48, 64), np.float32), np.array([2.0, 0.0]))
            self.assertEqual(det["word"], "potted plant")
            self.assertIsNone(live._detect(RGB, empty, np.ones((48, 64), np.float32), np.array([5.0, 0.0])))


class NoEvidenceTest(unittest.TestCase):
    """An approach that never finds the object or counts no frame is undecided."""

    def _live(self, object_xz, yaw=0.0):
        import types
        from nav.approach import geom as G
        from nav.gate.approach import LiveApproach
        live = LiveApproach.__new__(LiveApproach)
        position = np.array([0.0, 0.1, 0.0])
        noop = types.SimpleNamespace(update=lambda *a: None, set_object=lambda *a: None, refresh=lambda *a: None)
        from nav.approach import decide as D
        from nav.approach import size_opinion as SZ
        live.D, live.G, live.SZ, live.sim, live.log, live.target = D, G, SZ, None, None, "tv"
        live.P, live.size_views, live.size_info = dict(D.DEFAULTS), [], {}
        live.S = types.SimpleNamespace(agent_pose=lambda sim: (position.copy(), yaw, 0.0),
                                       camera=lambda sim: (None, None))
        live.hmap = live.lmap = live.pf = noop
        live.cloud, live.floor_y, live.counted, live.seen, live.belief = np.zeros((0, 3)), 0.1, [], [], None
        live.result, live.last_action, live.last_pos, live.stuck = None, None, None, 0
        live.started, live.seeded, live.goto, live.budget = False, True, False, 40
        live.actions = live.face_turns = 0
        live._object_xz = lambda *a: np.asarray(object_xz, float)
        live._detect = lambda *a: None
        return live

    def _step(self, live):
        return live.step(RGB, np.ones((48, 64), np.float32), [], [], (0.0, 0.0, 0.0))

    def test_facing_and_nothing_seen_is_undecided(self):
        from nav.approach import geom as G
        live = self._live(1.0 * G.forward(0.2))
        self.assertIsNone(self._step(live))
        self.assertEqual((live.result["status"], live.result["by"], live.result["end"], live.result["accept"]),
                         ("undecided", "not_found", "facing", False))

    def test_not_facing_turns_then_gives_up_undecided(self):
        from nav.approach import geom as G
        live = self._live(1.0 * G.forward(math.pi / 2))
        self.assertEqual(self._step(live), "turn_left")
        live.face_turns = 12
        self.assertIsNone(self._step(live))
        self.assertEqual((live.result["status"], live.result["by"]), ("undecided", "not_found"))

    def test_forced_without_counted_frames_is_undecided(self):
        live = self._live((1.0, 0.0))
        live._forced("planner_done")
        self.assertEqual((live.result["status"], live.result["by"], live.result["accept"]),
                         ("undecided", "empty", False))

    def test_meta_carries_p_consistent(self):
        from nav.approach import decide as D
        live = self._live((1.0, 0.0))
        live.D, live.meta = D, {"target": "tv"}
        self.assertEqual(live._meta(), {"target": "tv", "p_consistent": 0.0})
        live.belief = type("B", (), {"alpha": np.array([9.0, 1.0])})()
        self.assertAlmostEqual(live._meta()["p_consistent"], D.p_consistent(live.belief))

    def test_gate_defers_and_reopens_after_cooldown_from_approach_end(self):
        t = ApproachTests("test_verdict_mapping")
        t.setUp()
        gate = t.gate
        gate.approach_planner = "mppi"
        t.observe(1, (0.0, 0.0))
        t.statuses.append("insufficient")
        self.assertEqual(gate.handle(request(), step=1), APPROACH)
        result = {"accept": False, "status": "undecided", "by": "not_found", "end": "facing", "actions": 20,
                  "counted": 0, "views": [], "seconds": 5.0}
        self.assertEqual(gate.finish_external_approach(request(), 21, result, "log"), DEFERRED)
        self.assertEqual(decisions(t.folder)[-1]["policy"], "approach_planner,not_found,defer")
        counts = gate.finish_episode()
        self.assertEqual((counts["deferred"], counts["rejected"]), (1, 0))
        self.assertEqual(t.observe(30, (1.0, 1.0)), [])
        self.assertEqual(t.observe(46, (1.0, 1.0)), [3])
        self.assertEqual(gate.clusters[3]["state"], UNVERIFIED)


class StopDeltaTest(unittest.TestCase):
    """mppi.MppiV15.stop_delta: DELTA (1 - P_STAR) / (1 - p), clipped to [0.2, 3] DELTA."""

    def test_formula(self):
        from nav.approach.mppi import MppiV15
        from nav.approach import decide as D
        m = MppiV15.__new__(MppiV15)
        d = MppiV15.DELTA
        self.assertEqual(MppiV15.P_STAR, D.DEFAULTS["P_STAR"])
        self.assertAlmostEqual(m.stop_delta(0.8), d)
        self.assertAlmostEqual(m.stop_delta(0.5), d * 0.2 / 0.5)
        self.assertAlmostEqual(m.stop_delta(0.9), 2 * d)
        self.assertAlmostEqual(m.stop_delta(0.0), 0.2 * d)
        self.assertAlmostEqual(m.stop_delta(0.999), 3 * d)
        self.assertAlmostEqual(m.stop_delta(1.0), 3 * d)

    def test_execute_uses_delta_eff(self):
        import types
        from nav.approach.mppi import MppiV15
        m = MppiV15.__new__(MppiV15)
        m._ws_seq, m._w = None, 1.0
        r = {"rollout": np.array([0] * 4), "diff": 0.0, "cost": 1.0, "stay_cost": 1.05, "t*": 3}

        def obs(p):
            return types.SimpleNamespace(position=np.zeros(3), yaw=0.0, meta={"p_consistent": p})
        m.done = False
        self.assertIsNone(m.execute(obs(0.8), r))
        m.done = False
        self.assertEqual(m.execute(obs(0.0), r), "move_forward")
