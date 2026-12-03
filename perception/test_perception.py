"""perception.Verifier (selector jev_sam3) with fake model workers, its HTTP server, the JEV gate math and the
select rules (CPU, no weights).   sam3d-env core python -m unittest perception.test_perception"""
import json
import math
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import numpy as np
from PIL import Image

from perception import client
from perception import select as perception_select
from perception.images import encode

FRAME = np.full((480, 640, 3), 90, dtype=np.uint8)
OFFLINE = client.WORKSPACE / "outputs/apexnav_offline"


def frame_mask(size=60, x=320, clipped=False):
    m = np.zeros((480, 640), dtype=bool)
    left = 0 if clipped else x - size // 2
    m[240 - size // 2:240 + size // 2, left:x + size // 2] = True
    return m


class FakeWorker:
    def __init__(self, env, args, launcher, log):
        self.role = args[1]

    def wait_ready(self):
        pass

    def alive(self):
        return self.role != "dead"

    def close(self):
        pass


class WorkerTests(unittest.TestCase):
    def test_worker_candidates_score_the_same_segment(self):
        from perception import worker
        h, w = FRAME.shape[:2]
        bed = np.zeros((h, w), bool); bed[100:300, 100:400] = True
        chair = np.zeros((h, w), bool); chair[50:150, 500:600] = True
        found = {"bed": {"scores": np.array([0.86, 0.1]), "boxes": np.array([[100, 100, 400, 300], [500, 50, 600, 150]]),
                         "masks": np.stack([bed, chair])},
                 "couch": {"scores": np.array([0.17, 0.2]), "boxes": np.array([[500, 50, 600, 150], [100, 100, 400, 300]]),
                           "masks": np.stack([chair, bed])},
                 "chair": {"scores": np.array([0.9]), "boxes": np.array([[500, 50, 600, 150]]), "masks": chair[None]}}

        class Model:
            def detect_many(self, image, prompts):
                return {p: found[p] for p in prompts}

        server = worker.SAM3Server.__new__(worker.SAM3Server)
        server.model = Model()
        out = server.candidates(encode(FRAME), ["bed", "couch", "chair"], ["couch", "bed"], min_score=0.3)
        self.assertEqual([c["word"] for c in out], ["bed"])          # couch 0.17 / 0.2 < 0.3; chair not a candidate word
        self.assertEqual(out[0]["scores"], {"bed": 0.86, "couch": 0.2, "chair": 0.0})   # same segment only


class SelectRulesTests(unittest.TestCase):
    def test_hm3d_rules_unchanged(self):
        """The open-vocabulary rules leave ApexNav's six HM3D-v2 goals as before."""
        for target in ("chair", "couch", "bed", "toilet", "tv", "potted plant"):
            parts_only = [c for c in dict.fromkeys([*client.HOUSEHOLD, target])
                          if c not in perception_select.PARTS.get(target, ())]
            self.assertEqual(perception_select.competitors(client.HOUSEHOLD, target), parts_only, target)

    def test_open_vocabulary_competitors(self):
        def lacks(target, name):
            return name not in perception_select.competitors(client.HOUSEHOLD, target)
        self.assertTrue(lacks("pillow", "cushion"))
        self.assertTrue(lacks("refrigerator", "appliance"))
        self.assertTrue(lacks("plant", "potted plant"))
        self.assertTrue(lacks("footstool", "stool"))
        self.assertTrue(lacks("nightstand", "table") and lacks("nightstand", "cabinet"))
        self.assertFalse(lacks("vase", "potted plant"))
        self.assertFalse(lacks("tv stand", "tv"))
        self.assertFalse(perception_select.same_object("bathtub", "tub"))  # whole words only
        self.assertIn("pillow", perception_select.competitors(client.HOUSEHOLD, "pillow"))


def jev_dist(target, **named):
    """A raw JEV naming distribution over ``jev.name_opts(target)``: the named options (underscores
    for spaces) get their probability, the rest share what is left equally."""
    from perception import jev
    options = jev.name_opts(target)
    named = {k.replace("_", " "): v for k, v in named.items()}
    rest = (1.0 - sum(named.values())) / (len(options) - len(named))
    return {o: named.get(o, rest) for o in options}


def jev_test_gate():
    """References chosen so that percentiles are easy: entropy ranks 0.1..0.8, contention 0..0.35."""
    from perception.jev import JevGate
    return JevGate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35], 0.5)


class JevMathTests(unittest.TestCase):
    """perception.jev decision and uncertainty math on fixed fake distributions."""

    def test_options(self):
        from perception import jev
        self.assertEqual(jev.name_opts("chair"), ["armchair", "bed", "bench", "cabinet", "chair", "couch", "lamp",
                                                  "mirror", "picture", "potted plant", "stool", "table", "toilet",
                                                  "tv", "window", "something else"])
        for target in jev.CONFUSERS:
            options = jev.name_opts(target)
            self.assertEqual((len(options), options[-1], options[:-1]), (16, "something else", sorted(options[:-1])))
            self.assertLessEqual({target, *jev.CONFUSERS[target]}, set(options))
        self.assertEqual(jev.contention_confusers("chair"), ["stool", "bench", "couch", "table"])
        self.assertEqual(jev.contention_confusers("couch"), jev.CONFUSERS["couch"])  # armchair competes with couch

    def test_approach_options(self):
        """Approach-phase naming: 16 options over SAM3's HM3D vocabulary (client.HOUSEHOLD) + "something else"."""
        from perception import client, jev
        self.assertEqual(jev.approach_opts("couch"), ["bed", "cabinet", "chair", "couch", "cushion", "door", "lamp",
                                                      "mirror", "picture", "potted plant", "stool", "table", "toilet",
                                                      "tv", "window", "something else"])
        for target in jev.CONFUSERS:
            options = jev.approach_opts(target)
            self.assertEqual((len(options), options[-1], options[:-1]), (16, "something else", sorted(options[:-1])))
            self.assertLessEqual({target, *jev.APPROACH_LOOKALIKES[target]}, set(options))
            self.assertLessEqual(set(options[:-1]), set(client.HOUSEHOLD), target)
        self.assertEqual(jev.naming_text("tv", "approach")[1], jev.approach_opts("tv"))
        self.assertEqual(jev.naming_text("tv")[1], jev.name_opts("tv"))   # the gate keeps its words
        with self.assertRaises(ValueError):
            jev.naming_text("tv", "hm3d")

    def test_template(self):
        from perception import jev
        text, options = jev.naming_text("tv")
        self.assertTrue(text.startswith("[kind] choice\n[state] Robot camera image of a room; one object is outlined "
                                        "in red: <|vision_start|><|image_pad|><|vision_end|>\n[question] What is the "
                                        "object outlined in red?\n[options]\nA) bed\nB) cabinet\n"))
        self.assertTrue(text.endswith("\nP) something else\n[decision]:"))
        self.assertEqual(len(options), 16)

    def test_unknown_target_falls_back_to_fillers(self):
        from perception import jev
        options = jev.name_opts("fireplace")
        self.assertEqual(options, sorted(["fireplace"] + jev.FILLERS[:14]) + ["something else"])
        self.assertEqual(jev.name_opts("lamp"), sorted(jev.FILLERS[:15]) + ["something else"])  # a filler itself
        gate = jev_test_gate()
        status, a = gate.decide(jev_dist("fireplace", fireplace=0.9), "fireplace")
        self.assertEqual((a["contention"], a["known_target"], a["pct_contention"]), (0.0, False, 1 / 16))
        self.assertEqual(status, "correct")

    def test_armchair_folds_into_chair(self):
        from perception import jev
        raw = jev_dist("chair", chair=0.35, armchair=0.4, stool=0.2)
        self.assertEqual(jev.top1(raw), "armchair")
        folded = jev.fold(raw, "chair")
        self.assertNotIn("armchair", folded)
        self.assertAlmostEqual(folded["chair"], 0.75)
        self.assertAlmostEqual(sum(folded.values()), 1.0)
        self.assertEqual(jev.fold(raw, "couch"), raw)  # only chair targets fold
        status, a = jev_test_gate().decide(raw, "chair", forced=True)
        self.assertEqual((status, a["top1"]), ("correct", "chair"))
        self.assertAlmostEqual(a["contention"], 0.2)  # min(p_chair 0.75, max(stool 0.2, ...))
        self.assertEqual(jev.decision_text("choice", [jev.STATE, None], jev.QUESTION, jev.name_opts("couch"))
                         .count("armchair"), 1)

    def test_entropy_contention_score_and_decision(self):
        from perception import jev
        gate = jev_test_gate()
        raw = jev_dist("couch", couch=0.6, armchair=0.3)        # 14 others share 0.1
        h = -(0.6 * math.log(0.6) + 0.3 * math.log(0.3) + 14 * (0.1 / 14) * math.log(0.1 / 14)) / math.log(16)
        a = gate.assess(raw, "couch")
        self.assertAlmostEqual(a["entropy"], h)
        self.assertAlmostEqual(a["contention"], 0.3)
        # entropy 0.419 lies between references 0.4 and 0.5 (4 of 8 below); contention 0.3 ties one reference
        self.assertAlmostEqual(h, 0.4190, places=3)
        self.assertEqual((a["pct_entropy"], a["pct_contention"]), (4 / 8, (6 + 7) / 16))
        self.assertAlmostEqual(a["score"], (4 / 8 + 13 / 16) / 2)
        self.assertTrue(a["insufficient"])
        self.assertEqual(gate.decide(raw, "couch")[0], "insufficient")
        self.assertEqual(gate.decide(raw, "couch", forced=True)[0], "correct")
        sure = jev_dist("couch", couch=0.97)
        self.assertEqual(gate.decide(sure, "couch")[0], "correct")
        self.assertEqual(gate.decide(jev_dist("couch", bed=0.97), "couch")[0], "wrong")
        self.assertEqual(jev.entropy({"a": 1.0, "b": 0.0}), 0.0)
        self.assertEqual(jev.average([{"a": 0.2, "b": 0.8}, {"a": 0.6, "b": 0.4}]), {"a": 0.4, "b": 0.6000000000000001})

    @unittest.skipUnless((client.WORKSPACE / "outputs/apexnav_offline/reliability_2026-11-05/jev_gate.json").exists(),
                         "frozen JEV gate not on this machine")
    def test_frozen_gate(self):
        from perception import jev
        original = client.WORKSPACE / jev.RELIABILITY / "jev_gate.json"   # the study's gate (per-target words)
        frozen = json.loads(original.read_text())
        gate = jev.JevGate.load(original)
        self.assertEqual((frozen["n_reference"], frozen["n_study"], frozen["approach_rate"]), (131, 444, 0.45))
        self.assertEqual(len(gate.entropy_reference), 131)
        self.assertEqual(gate.entropy_reference, sorted(gate.entropy_reference))
        self.assertAlmostEqual(gate.threshold, 0.5076335877862596)
        self.assertAlmostEqual(frozen["flagged_fraction_study"], 202 / 444)
        self.assertEqual(frozen["options"], {t: jev.name_opts(t) for t in jev.CONFUSERS})
        self.assertEqual(gate.decide(jev_dist("bed", bed=0.999), "bed")[0], "correct")
        self.assertEqual(gate.decide(jev_dist("bed", bed=0.45, ottoman_or_pouf=0.45), "bed")[0], "insufficient")
        self.assertEqual(gate.decide(jev_dist("bed", bed=0.45, ottoman_or_pouf=0.46), "bed", forced=True)[0], "wrong")

    @unittest.skipUnless((client.WORKSPACE / "outputs/apexnav_offline/reliability_2026-11-05/_jev_run.py").exists(),
                         "_jev_run.py not on this machine")
    def test_template_matches_jev_run(self):
        """The text _jev_run.decide itself builds (its source, run up to the processor call)."""
        from perception import jev
        image = Image.new("RGB", (64, 48))
        for target in jev.CONFUSERS:
            text, images = jev.reference_text(target, image)
            self.assertEqual(text, jev.naming_text(target)[0], target)
            self.assertEqual(images, [image])


class FakeJev(FakeWorker):
    """The JEV worker (role jev): op ``name`` answers ``FakeJev.answers`` in order (a dict, or an
    exception to raise)."""
    answers = []
    calls = []

    def call(self, op, **args):
        if op != "name":
            raise AssertionError(op)
        FakeJev.calls.append(args)
        answer = FakeJev.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {"probabilities": dict(answer), "options": list(answer), "latency_s": 0.4, "n_tokens": 900}


class JevSam3Tests(unittest.TestCase):
    """JEV judges the uncertainty, SAM3 decides (fake JEV and SAM3 workers)."""

    def setUp(self):
        FakeJev.answers, FakeJev.calls = [], []
        self.started, self.sam3_scores, self.classified = [], [], []
        test = self

        class Worker(FakeJev):
            def __init__(self, env, args, launcher, log):
                super().__init__(env, args, launcher, log)
                test.started.append((env, args))

            def call(self, op, **args):
                if self.role == "jev":
                    return FakeJev.call(self, op, **args)
                if op != "classify" or args.get("mask") is None:
                    raise AssertionError(op)
                test.classified.append(args["prompts"])
                return dict(test.sam3_scores.pop(0))

        for patcher in (patch("perception.client._Worker", Worker),
                        patch("perception.jev.JevGate.load", return_value=jev_test_gate()),
                        patch("perception.client.subprocess.Popen", side_effect=AssertionError("real worker"))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.verifier = client.Verifier(vocabulary=["couch", "bed", "chair"])
        self.addCleanup(self.verifier.close)

    def test_workers(self):
        self.assertEqual(sorted((env, args[1]) for env, args in self.started), [("core", "sam3"), ("qwen", "jev")])

    def test_first_request(self):
        mask = frame_mask(60)
        # JEV unsure: approach, SAM3 not asked
        FakeJev.answers = [jev_dist("couch", couch=0.6, armchair=0.3)]
        verdict = self.verifier.verify(FRAME, mask, "couch")
        self.assertEqual((verdict.status, verdict.source, self.classified), ("insufficient", "jev", []))
        # JEV sure (even of another name): SAM3's raw label decides
        FakeJev.answers = [jev_dist("couch", bed=0.97), jev_dist("couch", couch=0.97)]
        self.sam3_scores = [{"couch": 0.8, "bed": 0.1, "chair": 0.05}, {"couch": 0.2, "bed": 0.7, "chair": 0.1}]
        verdict = self.verifier.verify(FRAME, mask, "couch")
        self.assertEqual((verdict.status, verdict.accepted, verdict.source, verdict.label), ("correct", True, "sam3", "couch"))
        self.assertEqual(verdict.gate["top1"], "bed")           # JEV's assessment is kept for the log
        self.assertEqual(verdict.scores["couch"], 0.8)          # SAM3's scores
        verdict = self.verifier.verify(FRAME, mask, "couch")
        self.assertEqual((verdict.status, verdict.accepted, verdict.label), ("wrong", False, "bed"))
        self.assertEqual(self.classified[0], ["couch", "bed", "chair"])
        json.dumps(verdict.summary())

    def test_verify_views(self):
        images, masks, keys = [FRAME] * 2, [frame_mask(120), frame_mask(100)], [(10, 0), (8, 1)]
        unsure = [jev_dist("couch", couch=0.6, armchair=0.3)] * 2
        # on the way and still unsure: keep approaching, no SAM3
        FakeJev.answers = list(unsure)
        verdict = self.verifier.verify_views(images, masks, "couch", keys=keys, forced=False)
        self.assertEqual((verdict.status, verdict.source, verdict.aggregate, self.classified), ("insufficient", "jev", None, []))
        # forced (arrival): SAM3 over both views, fused belief decides (couch 1.0 vs bed 0.6 summed)
        FakeJev.answers = list(unsure)
        self.sam3_scores = [{"couch": 0.7, "bed": 0.2, "chair": 0.0}, {"couch": 0.3, "bed": 0.4, "chair": 0.0}]
        verdict = self.verifier.verify_views(images, masks, "couch", keys=keys)
        self.assertEqual((verdict.status, verdict.accepted, verdict.source), ("correct", True, "sam3"))
        self.assertEqual((verdict.fused["label"], verdict.fused["n_used"]), ("couch", 2))
        w = [float((m > 0).mean()) / perception_select.FULL_VIEW_AREA for m in masks]  # logged only: area-weighted
        self.assertAlmostEqual(verdict.aggregate["margin"], (w[0] * 0.5 - w[1] * 0.1) / (w[0] + w[1]))
        self.assertEqual((verdict.aggregate["vote"], verdict.jev["forced"]), (0.5, True))
        self.assertEqual([v["label"] for v in verdict.per_view], ["couch", "bed"])
        self.assertEqual([v["jev_label"] for v in verdict.per_view], ["couch", "couch"])
        json.dumps(verdict.summary())
        # a look-alike that barely wins one view loses the pooled evidence (couch .65 vs bed .9); a cached view
        # is not re-scored
        FakeJev.answers = list(unsure)
        self.sam3_scores = [{"couch": 0.2, "bed": 0.5, "chair": 0.0}]
        verdict = self.verifier.verify_views(images, masks, "couch", keys=keys,
                                             cached_scores={(10, 0): {"couch": 0.45, "bed": 0.40, "chair": 0.0}})
        self.assertEqual((verdict.status, verdict.fused["label"], verdict.per_view[0]["cached"], len(self.classified)),
                         ("wrong", "bed", True, 3))
        with self.assertRaises(TypeError):   # the margin-and-vote knobs are gone
            self.verifier.verify_views(images, masks, "couch", keys=keys, sam3_margin=0.3)
        with self.assertRaises(TypeError):   # no SAM3D grid
            self.verifier.verify_views(images, masks, "couch", keys=keys, grid=True)
        # on the way and JEV sure: SAM3 decides already
        FakeJev.answers = [jev_dist("couch", couch=0.97)] * 2
        self.sam3_scores = [{"couch": 0.1, "bed": 0.8, "chair": 0.0}] * 2
        verdict = self.verifier.verify_views(images, masks, "couch", keys=keys, forced=False)
        self.assertEqual((verdict.status, verdict.source, verdict.jev["forced"]), ("wrong", "sam3", False))

    def test_verify_views_cached_jev(self):
        """CLOSER: each view is judged once; cached JEV probabilities (and SAM3 scores) skip the models."""
        images, masks, keys = [FRAME] * 2, [frame_mask(120), frame_mask(100)], [(10, 0), (8, 1)]
        unsure = jev_dist("couch", couch=0.6, armchair=0.3)
        FakeJev.answers = [unsure]                       # only view (8, 1) reaches JEV
        verdict = self.verifier.verify_views(images, masks, "couch", keys=keys, forced=False,
                                             cached_jev={(10, 0): unsure})
        self.assertEqual((verdict.status, len(FakeJev.calls)), ("insufficient", 1))
        self.assertEqual([v.get("jev_cached", False) for v in verdict.per_view], [True, False])
        self.assertEqual(verdict.per_view[0]["probabilities"], unsure)
        # both cached (JEV and SAM3): a forced decision without any model call
        verdict = self.verifier.verify_views(images, masks, "couch", keys=keys, cached_jev={k: unsure for k in keys},
                                             cached_scores={k: {"couch": 0.7, "bed": 0.2, "chair": 0.0} for k in keys})
        self.assertEqual((verdict.status, len(FakeJev.calls), self.classified), ("correct", 1, []))

    def test_jev_gate_on_a_frame(self):
        """JEV's part (``_jev``): the gate's status and JEV's top-1 (armchair folded into chair)."""
        FakeJev.answers = [jev_dist("couch", couch=0.97), jev_dist("couch", bed=0.97),
                           jev_dist("couch", couch=0.6, armchair=0.3), jev_dist("chair", chair=0.35, armchair=0.4),
                           jev_dist("fireplace", fireplace=0.8)]
        mask = frame_mask(60)
        for target, status in [("couch", "correct"), ("couch", "wrong"), ("couch", "insufficient"),
                               ("chair", "correct"), ("fireplace", "correct")]:
            verdict = self.verifier._jev(FRAME, mask, target)
            self.assertEqual((verdict.status, verdict.source, verdict.label), (status, "jev", verdict.gate["top1"]), target)
        self.assertEqual((verdict.gate["known_target"], verdict.gate["contention"]), (False, 0.0))
        self.assertEqual(FakeJev.calls[0]["target"], "couch")
        from perception.images import decode
        np.testing.assert_array_equal(np.asarray(decode(FakeJev.calls[0]["mask"], "L")) > 0, mask)

    def test_jev_failures(self):
        FakeJev.answers = [RuntimeError("ValueError: empty object mask")]
        verdict = self.verifier.verify(FRAME, frame_mask(60), "bed")
        self.assertEqual((verdict.status, verdict.accepted, self.classified), ("insufficient", False, []))
        self.assertIn("empty object mask", verdict.jev["error"])
        FakeJev.answers = [RuntimeError("worker exited")]
        with patch.object(self.verifier.jev, "alive", return_value=False), self.assertRaises(RuntimeError):
            self.verifier.verify(FRAME, frame_mask(60), "bed")
        # a failed view is left out; all failed: the error propagates
        FakeJev.answers = [RuntimeError("bad view"), jev_dist("couch", couch=0.6, armchair=0.3)]
        verdict = self.verifier.verify_views([FRAME] * 2, [frame_mask(60)] * 2, "couch", keys=[(1, 0), (2, 0)],
                                             forced=False)
        self.assertEqual((verdict.status, verdict.jev["n_used"]), ("insufficient", 1))
        self.assertIn("bad view", verdict.per_view[0]["error"])
        FakeJev.answers = [RuntimeError("x")] * 2
        with self.assertRaises(RuntimeError):
            self.verifier.verify_views([FRAME] * 2, [frame_mask(60)] * 2, "couch", keys=[(1, 0), (2, 0)])

    def test_http(self):
        from perception import server
        log = []
        http = server.VerifierServer(self.verifier, {"selector": "jev_sam3", "multiview": True, "multiview_grid": False},
                                     port=0)
        http.log = log.append
        threading.Thread(target=http.serve_forever, daemon=True).start()
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        url = f"http://127.0.0.1:{http.server_port}"

        def call(path, payload=None):
            data = None if payload is None else json.dumps(payload).encode()
            try:
                with urllib.request.urlopen(urllib.request.Request(url + path, data=data), timeout=10) as reply:
                    return reply.status, json.loads(reply.read())
            except urllib.error.HTTPError as error:
                return error.code, json.loads(error.read())

        status, reply = call("/health")
        self.assertEqual((status, reply["settings"]["selector"], reply["workers"]),
                         (200, "jev_sam3", {"sam3": True, "jev": True}))
        FakeJev.answers = [jev_dist("couch", couch=0.6, armchair=0.3)]
        status, reply = call("/verify", {"protocol": server.PROTOCOL, "request_id": "r1", "image": encode(FRAME),
                                         "mask": encode(frame_mask(60), "L"), "target": "couch"})
        self.assertEqual((status, reply["verdict"]["status"], reply["verdict"]["source"]), (200, "insufficient", "jev"))
        self.assertEqual((log[-1]["gate"]["insufficient"], log[-1]["jev"]["probabilities"]["armchair"]), (True, 0.3))
        views = [{"image": encode(FRAME), "mask": encode(frame_mask(120), "L"), "step": s, "index": 0,
                  "range_m": 1.0 + s} for s in (1, 2)]
        FakeJev.answers = [jev_dist("couch", couch=0.6, armchair=0.3)] * 2
        self.sam3_scores = [{"couch": 0.7, "bed": 0.1, "chair": 0.1}] * 2
        status, reply = call("/verify_views", {"protocol": server.PROTOCOL, "target": "couch", "views": views})
        self.assertEqual((status, reply["verdict"]["status"], reply["verdict"]["source"],
                          reply["verdict"]["fused"]["label"]), (200, "correct", "sam3", "couch"))
        self.assertEqual((log[-1]["path"], log[-1]["jev"]["n_used"], log[-1]["per_view"][0]["label"]),
                         ("/verify_views", 2, "couch"))
        FakeJev.answers = [jev_dist("couch", couch=0.6, armchair=0.3)] * 2
        status, reply = call("/verify_views", {"protocol": server.PROTOCOL, "target": "couch", "views": views,
                                               "forced": False})
        self.assertEqual(reply["verdict"]["status"], "insufficient")
        # /name: approach words by default (no gate signals), the gate's words on request
        body = {"protocol": server.PROTOCOL, "request_id": "n1", "image": encode(FRAME),
                "mask": encode(frame_mask(60), "L"), "target": "couch"}
        FakeJev.answers = [jev_dist("couch", couch=0.9)] * 2
        status, reply = call("/name", body)
        self.assertEqual((status, FakeJev.calls[-1]["words"], reply["gate"]), (200, "approach", None))
        status, reply = call("/name", {**body, "words": "gate"})
        self.assertEqual((status, FakeJev.calls[-1]["words"], reply["gate"]["top1"]), (200, "gate", "couch"))
        status, reply = call("/name", {**body, "words": "hm3d"})
        self.assertEqual(status, 400)
        for bad in ({"grid": True}, {"sam3_margin": 0.15}, {"sam3_vote": 0.5}):
            status, reply = call("/verify_views", {"protocol": server.PROTOCOL, "target": "couch", "views": views, **bad})
            self.assertEqual((status, reply["ok"]), (400, False))

    def test_server_settings(self):
        """serve() wires --selector jev_sam3 to the Verifier and /health (no workers started)."""
        from perception import server
        seen = {}

        class Stop(Exception):
            pass

        class Server:
            def __init__(self, verifier, settings, *args):
                seen.update(settings=settings, selector=verifier.selector)
                raise Stop

        with patch.object(server, "VerifierServer", Server), self.assertRaises(Stop):
            server.serve(["--selector", "jev_sam3", "--log-dir", "/tmp/jev_server_test"])
        self.assertEqual((seen["selector"], seen["settings"]["selector"], seen["settings"]["multiview"],
                          seen["settings"]["multiview_grid"], seen["settings"]["jev_threshold"]),
                         ("jev_sam3", "jev_sam3", True, False, 0.5))


RELIABILITY = OFFLINE / "reliability_2026-11-05"


@unittest.skipUnless((RELIABILITY / "jevgpu.jsonl").exists() and (RELIABILITY / "jev_gate.json").exists(),
                     "offline JEV reliability data not on this machine")
class JevReplayTests(unittest.TestCase):
    """The frozen JEV gate and selector reproduce the reliability study (_analyze / _vis_conf /
    _wrong_only) on its 444 eye-labelled requests."""

    @classmethod
    def setUpClass(cls):
        import os
        import sys
        from perception import jev
        cls.offline, cls.online = jev.study_rows()
        here = os.getcwd()
        os.chdir(client.WORKSPACE)
        sys.path.insert(0, str(RELIABILITY))
        try:
            import _analyze
            import _vis_conf
            import _wrong_only
        finally:
            os.chdir(here)
            sys.path.remove(str(RELIABILITY))
        cls.A, cls.V, cls.W = _analyze, _vis_conf, _wrong_only
        cls.gate = jev.JevGate.load(client.WORKSPACE / jev.RELIABILITY / "jev_gate.json")   # the study's gate

    def test_export_reproduces_the_frozen_gate(self):
        import tempfile
        from pathlib import Path
        from perception import jev
        with tempfile.TemporaryDirectory() as folder:
            jev.export_jev_gate(f"{folder}/gate.json", "gate")
            again = json.loads(Path(folder, "gate.json").read_text())
        frozen = json.loads((client.WORKSPACE / jev.RELIABILITY / "jev_gate.json").read_text())
        self.assertEqual(again.pop("words"), "gate")   # the original gate predates the field (default "gate")
        self.assertEqual(again, frozen)
        self.assertEqual((len(self.offline), len(self.online)), (131, 313))

    def test_export_reproduces_the_hm3d_gate(self):
        """The deployed gate (HM3D words, 2026-11-09) is export_jev_gate over jev_hm3d_names.jsonl."""
        import tempfile
        from pathlib import Path
        from perception import jev
        with tempfile.TemporaryDirectory() as folder:
            jev.export_jev_gate(f"{folder}/gate.json", "approach")
            again = json.loads(Path(folder, "gate.json").read_text())
        frozen = json.loads((client.WORKSPACE / jev.JEV_GATE).read_text())
        self.assertEqual(again, frozen)
        self.assertEqual(frozen["words"], "approach")
        self.assertEqual(jev.JevGate.load(client.WORKSPACE / jev.JEV_GATE).words, "approach")

    def test_scores_and_decisions_match_the_study(self):
        rows = self.offline + self.online
        ref = self.A.refs(self.offline)
        expected = np.concatenate([self.V.u_of("entropy+conf mean", self.offline, ref),
                                   self.V.u_of("entropy+conf mean", self.online, ref)])
        got = np.array([self.gate.assess(r["jev"]["name_full"], r["target"])["score"] for r in rows])
        np.testing.assert_array_equal(got, expected)
        self.assertEqual([self.gate.decide(r["jev"]["name_full"], r["target"], forced=True)[0] == "correct"
                          for r in rows], [self.A.DECIDERS["JEV naming"](r) == 1 for r in rows])
        self.assertEqual(sorted(self.gate.entropy_reference), sorted(ref["JEV name entropy H/logK"]))
        self.assertEqual(sorted(self.gate.contention_reference), sorted(ref["JEV min(p_t, max confuser)"]))
        # _wrong_only at 45% approaches (threshold = the online quantile): 1.2% wrong among kept
        u_on = got[len(self.offline):]
        bad, _, _ = self.W.labels(self.online, "JEV naming")
        rate, kept = self.W.kept(u_on, bad, np.nanquantile(u_on, 1 - 0.45))
        self.assertAlmostEqual(rate, 0.0116, places=4)
        # the frozen threshold (45% of all 444 at or above it): 43.5% online approaches, 2.3% wrong among kept
        rate, kept = self.W.kept(u_on, bad, self.gate.threshold)
        self.assertEqual((int((got >= self.gate.threshold).sum()), int((u_on >= self.gate.threshold).sum()),
                          int(kept.sum()), int(np.nansum(bad[kept]))), (202, 136, 177, 4))
        self.assertAlmostEqual(rate, 4 / 177)

    def test_verifier_replays_the_study(self):
        """The raw jevgpu.jsonl distributions through the jev_sam3 Verifier's JEV gate (fake worker)."""
        lines = (RELIABILITY / "jevgpu.jsonl").read_text().splitlines()
        raw = {d["index"]: d for d in (json.loads(line) for line in lines if line.strip())}
        rows = self.offline + self.online
        FakeJev.answers = [raw[r["index"]]["name_full"] for r in rows]
        with patch("perception.client._Worker", FakeJev), \
                patch("perception.client.subprocess.Popen", side_effect=AssertionError("real worker")):
            verifier = client.Verifier(jev_gate="outputs/apexnav_offline/reliability_2026-11-05/jev_gate.json")
        self.addCleanup(verifier.close)
        mask = frame_mask(60)
        statuses = [verifier._jev(FRAME, mask, r["target"]).status for r in rows]
        for r, status in zip(rows, statuses):
            score = self.gate.assess(r["jev"]["name_full"], r["target"])["score"]
            top = self.A.top1(r["jev"]["name_full"])
            self.assertEqual(status, "insufficient" if score >= self.gate.threshold
                             else "correct" if top == r["target"] else "wrong", r["name"])
        self.assertEqual(statuses.count("insufficient"), 202)


if __name__ == "__main__":
    unittest.main()
