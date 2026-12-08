"""Verifier, HTTP server, JEV gate math and select rules with fake workers (CPU, no weights)."""
import json
import math
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import numpy as np

from perception import client
from perception import select as perception_select
from perception.images import encode

FRAME = np.full((480, 640, 3), 90, dtype=np.uint8)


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
        self.assertEqual([c["word"] for c in out], ["bed"])
        self.assertEqual(out[0]["scores"], {"bed": 0.86, "couch": 0.2, "chair": 0.0})


class SelectRulesTests(unittest.TestCase):
    def test_hm3d_rules_unchanged(self):
        """The open-vocabulary rules leave ApexNav's six HM3D-v2 goals as before."""
        for target in ("chair", "couch", "bed", "toilet", "tv", "potted plant"):
            parts_only = [c for c in dict.fromkeys([*client.HOUSEHOLD, target])
                          if c not in perception_select.PARTS.get(target, ())]
            self.assertEqual(perception_select.competitors(client.HOUSEHOLD, target), parts_only, target)

    def test_matched(self):
        self.assertFalse(perception_select.matched({"scores": None}))
        self.assertFalse(perception_select.matched({}))
        self.assertFalse(perception_select.matched({"scores": {"bed": 0.0}}))
        self.assertTrue(perception_select.matched({"scores": {"bed": 0.0, "couch": 0.1}}))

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
        self.assertFalse(perception_select.same_object("bathtub", "tub"))
        self.assertIn("pillow", perception_select.competitors(client.HOUSEHOLD, "pillow"))


def jev_dist(target, **named):
    """A raw JEV distribution over ``jev.name_opts(target)``: named options get their probability, the rest share the remainder."""
    from perception import jev
    options = jev.name_opts(target)
    named = {k.replace("_", " "): v for k, v in named.items()}
    rest = (1.0 - sum(named.values())) / (len(options) - len(named))
    return {o: named.get(o, rest) for o in options}


def jev_test_gate():
    """A gate with simple references: entropy 0.1..0.8, contention 0..0.35."""
    from perception.jev import JevGate
    return JevGate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35], 0.5)


class JevMathTests(unittest.TestCase):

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
        self.assertEqual(jev.contention_confusers("couch"), jev.CONFUSERS["couch"])

    def test_approach_options(self):
        """Approach naming options are 16 words of the HM3D vocabulary plus "something else"."""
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
        self.assertEqual(jev.naming_text("tv")[1], jev.name_opts("tv"))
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
        self.assertEqual(jev.name_opts("lamp"), sorted(jev.FILLERS[:15]) + ["something else"])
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
        self.assertEqual(jev.fold(raw, "couch"), raw)
        a = jev_test_gate().assess(raw, "chair")
        self.assertEqual(a["top1"], "chair")
        self.assertAlmostEqual(a["contention"], 0.2)
        self.assertEqual(jev.decision_text("choice", [jev.STATE, None], jev.QUESTION, jev.name_opts("couch"))
                         .count("armchair"), 1)

    def test_entropy_contention_score_and_decision(self):
        from perception import jev
        gate = jev_test_gate()
        raw = jev_dist("couch", couch=0.6, armchair=0.3)
        h = -(0.6 * math.log(0.6) + 0.3 * math.log(0.3) + 14 * (0.1 / 14) * math.log(0.1 / 14)) / math.log(16)
        a = gate.assess(raw, "couch")
        self.assertAlmostEqual(a["entropy"], h)
        self.assertAlmostEqual(a["contention"], 0.3)
        self.assertAlmostEqual(h, 0.4190, places=3)
        self.assertEqual((a["pct_entropy"], a["pct_contention"]), (4 / 8, (6 + 7) / 16))
        self.assertAlmostEqual(a["score"], (4 / 8 + 13 / 16) / 2)
        self.assertTrue(a["insufficient"])
        self.assertEqual(gate.decide(raw, "couch")[0], "insufficient")
        sure = jev_dist("couch", couch=0.97)
        self.assertEqual(gate.decide(sure, "couch")[0], "correct")
        self.assertEqual(gate.decide(jev_dist("couch", bed=0.97), "couch")[0], "wrong")
        self.assertEqual(jev.entropy({"a": 1.0, "b": 0.0}), 0.0)
        self.assertEqual(jev.average([{"a": 0.2, "b": 0.8}, {"a": 0.6, "b": 0.4}]), {"a": 0.4, "b": 0.6000000000000001})


class FakeJev(FakeWorker):
    """The JEV worker: op ``name`` answers ``FakeJev.answers`` in order (a dict, or an exception to raise)."""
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
        FakeJev.answers = [jev_dist("couch", couch=0.6, armchair=0.3)]
        verdict = self.verifier.verify(FRAME, mask, "couch")
        self.assertEqual((verdict.status, verdict.source, self.classified), ("insufficient", "jev", []))
        FakeJev.answers = [jev_dist("couch", bed=0.97), jev_dist("couch", couch=0.97)]
        self.sam3_scores = [{"couch": 0.8, "bed": 0.1, "chair": 0.05}, {"couch": 0.2, "bed": 0.7, "chair": 0.1}]
        verdict = self.verifier.verify(FRAME, mask, "couch")
        self.assertEqual((verdict.status, verdict.accepted, verdict.source, verdict.label), ("correct", True, "sam3", "couch"))
        self.assertEqual(verdict.gate["top1"], "bed")
        self.assertEqual(verdict.scores["couch"], 0.8)
        verdict = self.verifier.verify(FRAME, mask, "couch")
        self.assertEqual((verdict.status, verdict.accepted, verdict.label), ("wrong", False, "bed"))
        self.assertEqual(self.classified[0], ["couch", "bed", "chair"])
        json.dumps(verdict.summary())

    def test_jev_gate_on_a_frame(self):
        """The gate's status and JEV's top-1, armchair folded into chair."""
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
        self.assertTrue(np.array_equal(np.asarray(decode(FakeJev.calls[0]["mask"], "L")) > 0, mask))

    def test_jev_failures(self):
        FakeJev.answers = [RuntimeError("ValueError: empty object mask")]
        verdict = self.verifier.verify(FRAME, frame_mask(60), "bed")
        self.assertEqual((verdict.status, verdict.accepted, self.classified), ("insufficient", False, []))
        self.assertIn("empty object mask", verdict.jev["error"])
        FakeJev.answers = [RuntimeError("worker exited")]
        with patch.object(self.verifier.jev, "alive", return_value=False), self.assertRaises(RuntimeError):
            self.verifier.verify(FRAME, frame_mask(60), "bed")

    def test_http(self):
        from perception import server
        log = []
        http = server.VerifierServer(self.verifier, {"selector": "jev_sam3", "multiview": True}, port=0)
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
        body = {"protocol": server.PROTOCOL, "request_id": "n1", "image": encode(FRAME),
                "mask": encode(frame_mask(60), "L"), "target": "couch"}
        FakeJev.answers = [jev_dist("couch", couch=0.9)]
        status, reply = call("/name", body)
        self.assertEqual((status, FakeJev.calls[-1]["words"], reply["sam3_scores"]), (200, "approach", None))

    def test_server_settings(self):
        """serve() passes the selector and gate threshold to /health settings."""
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
                          seen["settings"]["jev_threshold"]),
                         ("jev_sam3", "jev_sam3", True, 0.5))


if __name__ == "__main__":
    unittest.main()
