"""Verifier with two persistent workers: SAM3 (core env) and JEV-27B-VL (qwen venv)."""
import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from perception import select
from perception.images import encode

WORKSPACE = Path(__file__).resolve().parents[1]
CONTAINER = os.environ.get("PERCEPTION_CONTAINER", "zsonverification-dev-1")
QWEN_ENV = "/data/envs/qwen"
INPUT_IOU = 0.3
HOUSEHOLD = ("chair", "couch", "bed", "toilet", "tv", "potted plant", "door", "table", "picture",
             "cabinet", "cushion", "window", "curtain", "chest of drawers", "sink", "stool", "towel",
             "mirror", "shower", "bathtub", "counter", "fireplace", "lamp", "shelf", "blinds",
             "exercise equipment", "appliance", "clothes")


@dataclass
class Verdict:
    accepted: bool
    label: str
    scores: dict
    judged: str
    status: str = None
    source: str = None
    gate: dict = None
    jev: dict = None
    input_scores: dict = None

    def summary(self):
        return {"accepted": self.accepted, "label": self.label, "scores": dict(self.scores),
                "judged": self.judged, "input_scores": self.input_scores,
                "status": self.status, "source": self.source, "gate": self.gate, "jev": self.jev}


def default_launcher():
    if shutil.which("sam3d-env"):
        return ["sam3d-env", "{env}"]
    return ["docker", "exec", "-i", "-w", "/workspace", CONTAINER, "sam3d-env", "{env}"]


class _Worker:
    def __init__(self, env, args, launcher, log):
        if env == "qwen":
            at = launcher.index("sam3d-env")
            launcher = launcher[:at] + ["env", "PYTHONPATH=/workspace", f"PATH={QWEN_ENV}/bin:/usr/bin:/bin"] \
                + launcher[at + 2:]
        command = [part.format(env=env) for part in launcher] + ["python", "-m", "perception.worker", *args]
        self.log = open(log, "a") if log else None
        self.process = subprocess.Popen(command, cwd=WORKSPACE, text=True, bufsize=1,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.lock = threading.Lock()
        self.name = " ".join(command)

    def wait_ready(self):
        self._read()

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"perception worker exited ({self.process.poll()}): {self.name}")
        reply = json.loads(line)
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def call(self, op, **args):
        with self.lock:
            self.process.stdin.write(json.dumps({"op": op, "args": args}) + "\n")
            return self._read()

    def alive(self):
        return self.process.poll() is None

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.log:
            self.log.close()


class Verifier:
    """Verify detections: JEV judges the uncertainty, SAM3 decides, over ``vocabulary`` (``select.competitors``)."""
    selector = "jev_sam3"

    def __init__(self, vocabulary=HOUSEHOLD, gpu=0, log_dir=None):
        from perception.jev import JEV_GATE, JevGate
        self.vocabulary = list(dict.fromkeys(vocabulary))
        self.jev_gate = JevGate.load(WORKSPACE / JEV_GATE)
        launcher = default_launcher()
        log = (lambda name: Path(log_dir) / f"{name}.log") if log_dir else (lambda name: None)
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        common = ["--gpu", str(gpu)]
        self.sam3 = self.jev = None
        self._spawn = {"sam3": lambda: _Worker("core", ["--role", "sam3", *common], launcher, log("sam3")),
                       "jev": lambda: _Worker("qwen", ["--role", "jev", *common], launcher, log("jev"))}
        self._start("jev", "sam3")

    def classify(self, image, mask=None, vocabulary=None):
        """SAM3 score per category for a frame; with ``mask``, only detections on that object."""
        return self.sam3.call("classify", image=encode(image), prompts=vocabulary or self.vocabulary,
                              mask=None if mask is None else encode(mask, "L"), iou=INPUT_IOU)

    def candidates(self, image, words, vocabulary=None, min_score=0.3):
        """SAM3 instances of ``words`` in the full frame, each with its mask and per-word scores."""
        return self.sam3.call("candidates", image=encode(image), prompts=list(vocabulary or self.vocabulary),
                              words=list(words), min_score=min_score)

    def verify(self, image, mask, target, vocabulary=None):
        """Is the object under ``mask`` in ``image`` a ``target``? JEV's gate first, then SAM3's top-1."""
        vocabulary = select.competitors(vocabulary or self.vocabulary, target)
        verdict = self._jev(image, mask, target)
        if verdict.status == "insufficient":
            return verdict
        input_scores = self.classify(image, mask, vocabulary)
        raw_label = select.top1(input_scores)
        verdict.status = "correct" if raw_label == target else "wrong"
        verdict.accepted, verdict.source, verdict.judged = verdict.status == "correct", "sam3", "input"
        verdict.label, verdict.scores, verdict.input_scores = raw_label, input_scores, input_scores
        return verdict

    def _start(self, *names):
        """Start the named workers concurrently."""
        try:
            for name in names:
                setattr(self, name, self._spawn[name]())
            for name in names:
                getattr(self, name).wait_ready()
        except Exception:
            for name in names:
                if getattr(self, name) is not None:
                    getattr(self, name).close()
                    setattr(self, name, None)
            raise

    def _jev_name(self, image, mask, target, words="gate"):
        """JEV's raw naming distribution of the masked object over the "gate" or "approach" words."""
        from perception.jev import known
        if not known(target):
            print(f"jev: target {target!r} has no confuser list; fillers only, contention 0", flush=True)
        return self.jev.call("name", image=encode(image), mask=encode(mask, "L"), target=target, words=words)

    def _jev(self, image, mask, target):
        """JEV's gate on one frame; a failed JEV call is "insufficient" with ``jev["error"]``, a dead worker raises."""
        verdict = Verdict(accepted=False, label=None, scores={}, judged="jev", source="jev", status="insufficient")
        try:
            answer = self._jev_name(image, mask, target, self.jev_gate.words)
        except RuntimeError as failure:
            if not self.jev.alive():
                raise
            verdict.jev = {"error": f"jev: {failure}"}
            return verdict
        verdict.status, verdict.gate = self.jev_gate.decide(answer["probabilities"], target)
        verdict.jev = answer
        verdict.label, verdict.scores = verdict.gate["top1"], dict(verdict.gate["probabilities"])
        verdict.accepted = verdict.status == "correct"
        return verdict

    def alive(self):
        """{worker: True while its process runs}."""
        return {name: worker.alive() for name, worker in (("sam3", self.sam3), ("jev", self.jev)) if worker}

    def close(self):
        for worker in (getattr(self, "sam3", None), getattr(self, "jev", None)):
            if worker is not None:
                worker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
