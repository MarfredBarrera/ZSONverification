"""``Verifier``: check an object detection before a planner may stop at it (selector ``jev_sam3``).

    from perception import Verifier

    with Verifier(vocabulary=["chair", "couch", "bed", "toilet", "tv", "table"]) as verifier:
        verdict = verifier.verify(rgb, mask, target="chair")
        if verdict.status == "correct":
            ...  # commit to the detection; "insufficient": approach for a clearer view

JEV judges the uncertainty, SAM3 decides (a JEV-27B-VL int8 worker in the qwen venv + the SAM3 worker):
JEV names the object outlined by the request's mask over ``jev.name_opts(target)``; the frozen
``jev.JevGate`` (naming entropy and look-alike contention) says "insufficient" (approach; source "jev")
when unsure, else SAM3's raw label decides (correct iff it is the target; source "sam3").
``verify_views``: JEV's gate over the views' mean distribution; unforced (views on the way) and unsure ->
"insufficient" (keep approaching); otherwise (forced: arrival or a failed approach, or JEV sure) SAM3 scores
every view and ``select.fuse_views`` decides: correct iff the target has the highest fused (evidential,
Dempster-Shafer) belief over the views (``aggregate``, the older margin-and-vote rule, is logged only).
``/name`` with words "approach" names over HM3D words (``jev.approach_opts``) for the approach belief;
the gate keeps ``jev.name_opts``.

Workers start with ``launcher``: by default ``sam3d-env <env>`` inside the
container, or ``docker exec`` into ``$PERCEPTION_CONTAINER`` from the host.
"""
import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

from perception import select
from perception.images import decode, encode

WORKSPACE = Path(__file__).resolve().parents[1]
CONTAINER = os.environ.get("PERCEPTION_CONTAINER", "zsonverification-dev-1")
QWEN_ENV = "/data/envs/qwen"  # a venv in the container, not a sam3d-env env
MULTIVIEW_MAX = 8                 # views per verify_views request
# ApexNav's six HM3D goals plus the object classes of mpcat40 (structure and
# catch-all classes dropped; "plant" duplicates "potted plant").
HOUSEHOLD = ("chair", "couch", "bed", "toilet", "tv", "potted plant", "door", "table", "picture",
             "cabinet", "cushion", "window", "curtain", "chest of drawers", "sink", "stool", "towel",
             "mirror", "shower", "bathtub", "counter", "fireplace", "lamp", "shelf", "blinds",
             "exercise equipment", "appliance", "clothes")


@dataclass
class Verdict:
    accepted: bool               # True iff status == "correct"
    label: str                   # SAM3's raw top-1 (JEV's top-1 when JEV was unsure)
    scores: dict                 # SAM3 score per category on the frame (JEV's folded distribution when unsure)
    judged: str                  # "input" (SAM3 on the frame) or "jev" (JEV only)
    status: str = None           # "correct", "wrong" or "insufficient"
    source: str = None           # who decided the status, "sam3" or "jev"
    gate: dict = None            # the JEV gate's assessment (folded distribution, entropy, contention, score)
    jev: dict = None             # JEV's raw naming distribution, options, latency
    input_scores: dict = None    # SAM3 scores on the frame

    def summary(self):
        """JSON-safe dict of the verdict (keys of the older selectors kept, null, for the planners' logs)."""
        return {"accepted": self.accepted, "label": self.label, "scores": dict(self.scores),
                "judged": self.judged, "view": None, "uncertainty": None, "trusted": True,
                "views": [], "timing": None, "input_scores": self.input_scores,
                "status": self.status, "source": self.source, "gate": self.gate, "qwen": None,
                "jev": self.jev}


@dataclass
class ViewsVerdict:
    """``Verifier.verify_views``: one three-way verdict over several views of one object."""
    status: str                  # "correct", "wrong" or "insufficient" (accepted iff correct)
    source: str                  # "jev" (unsure, unforced) or "sam3"
    per_view: list = field(default_factory=list)  # [{step, index, area, clipped, scores, margin, label, cached, ...}]
    aggregate: dict = None       # select.aggregate_views over the scored views (logged only)
    fused: dict = None           # select.fuse_views over the scored views (the decision)
    accepted: bool = False
    jev: dict = None             # the gate's assessment of the views' mean distribution, forced, n_used

    def summary(self):
        return {"status": self.status, "source": self.source, "accepted": self.accepted, "qwen": None,
                "per_view": self.per_view, "aggregate": self.aggregate, "fused": self.fused, "timing": None,
                "grid_scores": None, "n_views": len(self.per_view), "jev": self.jev}


def default_launcher():
    if shutil.which("sam3d-env"):
        return ["sam3d-env", "{env}"]
    return ["docker", "exec", "-i", "-w", "/workspace", CONTAINER, "sam3d-env", "{env}"]


class _Worker:
    def __init__(self, env, args, launcher, log):
        if env == "qwen":  # its own venv: replace "sam3d-env {env}" by its PATH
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
    """Verify detections: JEV judges the uncertainty, SAM3 decides; see the module docstring.

    vocabulary: the closed set of categories SAM3 ranks; the target is added and its
        parts (``select.PARTS``, e.g. "cushion" for "couch") and other names of it
        (``select.same_object``, e.g. "cushion" for "pillow") are left out.
    jev_gate: the frozen JEV gate (``jev.JEV_GATE``); jev_model: the JEV folder inside the worker's
        container (``jev.JEV_DIR``: $JEV_DIR or /data/models/JEV-27B-VL-int8).
    """
    selector = "jev_sam3"

    def __init__(self, vocabulary=HOUSEHOLD, gpu=0, input_iou=0.3, sam3="/data/checkpoints/sam3/sam3.pt",
                 jev_gate=None, jev_model=None, launcher=None, log_dir=None):
        from perception.jev import JEV_GATE, JevGate
        self.vocabulary, self.input_iou = list(dict.fromkeys(vocabulary)), input_iou
        self.jev_gate = JevGate.load(WORKSPACE / (jev_gate or JEV_GATE))
        launcher = launcher or default_launcher()
        log = (lambda name: Path(log_dir) / f"{name}.log") if log_dir else (lambda name: None)
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        common = ["--gpu", str(gpu)]
        self.sam3 = self.jev = None
        self._spawn = {"sam3": lambda: _Worker("core", ["--role", "sam3", "--sam3", sam3, *common], launcher, log("sam3")),
                       "jev": lambda: _Worker("qwen", ["--role", "jev", *common] + (["--jev", str(jev_model)] if jev_model else []),
                                              launcher, log("jev"))}
        self._start("jev", "sam3")

    def segment(self, image, query, threshold=0.0, max_masks=1):
        """SAM3 instances of ``query`` in a frame: [(mask PIL "L" image, score, xyxy box)], best first."""
        found = self.sam3.call("segment", image=encode(image), query=query, threshold=threshold,
                               max_masks=max_masks)
        return [(decode(f["mask"], "L"), f["score"], f["box"]) for f in found]

    def classify(self, image, mask=None, vocabulary=None):
        """SAM3 score per category for a frame; with ``mask``, only detections on that object."""
        return self.sam3.call("classify", image=encode(image), prompts=vocabulary or self.vocabulary,
                              mask=None if mask is None else encode(mask, "L"), iou=self.input_iou)

    def candidates(self, image, words, vocabulary=None, min_score=0.3):
        """SAM3 as the approach detector (worker op ``candidates``): instances of ``words`` in the full frame,
        each with its mask and SAM3's score of every vocabulary word on that segment."""
        return self.sam3.call("candidates", image=encode(image), prompts=list(vocabulary or self.vocabulary),
                              words=list(words), min_score=min_score)

    def verify(self, image, mask, target, input_elevation=0.0, vocabulary=None):
        """Is the object under ``mask`` in ``image`` a ``target``? ``image``/``mask``: path, PIL image or
        array (mask nonzero on the object). ``input_elevation`` is accepted for the wire protocol and unused.
        JEV's gate on the frame; when sure, SAM3's raw label decides. ``gate``/``jev`` keep JEV's
        assessment, ``scores`` are SAM3's."""
        vocabulary = select.competitors(vocabulary or self.vocabulary, target)
        verdict = self._jev(image, mask, target)
        if verdict.status == "insufficient":  # unsure (or a failed JEV call): approach
            return verdict
        input_scores, raw_label = self._raw(image, mask, vocabulary)
        verdict.status = "correct" if raw_label == target else "wrong"
        verdict.accepted, verdict.source, verdict.judged = verdict.status == "correct", "sam3", "input"
        verdict.label, verdict.scores, verdict.input_scores = raw_label, input_scores, input_scores
        return verdict

    def _raw(self, image, mask, vocabulary):
        """SAM3 on the masked raw frame: (scores, top-1)."""
        scores = self.classify(image, mask, vocabulary)
        return scores, select.top1(scores)[0]

    def _start(self, *names):
        """Start the named workers (``_spawn``); all load concurrently."""
        try:
            for name in names:
                setattr(self, name, self._spawn[name]())
            for name in names:
                getattr(self, name).wait_ready()
        except Exception:  # close every worker this call spawned, so none is left half-started
            for name in names:
                if getattr(self, name) is not None:
                    getattr(self, name).close()
                    setattr(self, name, None)
            raise

    def _jev_name(self, image, mask, target, words="gate"):
        """JEV's raw naming distribution of the masked object (worker op ``name``): ``words`` "gate" (the gate's
        words, ``jev.name_opts``) or "approach" (HM3D words, ``jev.approach_opts``; the approach belief)."""
        from perception.jev import known
        if not known(target):  # OVON category without a confuser list: fillers only, contention 0
            print(f"jev: target {target!r} has no confuser list; fillers only, contention 0", flush=True)
        return self.jev.call("name", image=encode(image), mask=encode(mask, "L"), target=target, words=words)

    def _jev(self, image, mask, target):
        """JEV's gate on one frame: "insufficient" when unsure, else correct/wrong by JEV's top-1 (source "jev";
        ``_jev_sam3`` replaces the decision by SAM3's). A failed JEV call is "insufficient" with
        ``jev["error"]``; a dead worker raises."""
        verdict = Verdict(accepted=False, label=None, scores={}, judged="jev", source="jev", status="insufficient")
        try:
            answer = self._jev_name(image, mask, target, self.jev_gate.words)
        except RuntimeError as failure:
            if not self.jev.alive():
                raise  # a dead worker is a server failure (HTTP 500), not a property of the request
            verdict.jev = {"error": f"jev: {failure}"}
            return verdict
        verdict.status, verdict.gate = self.jev_gate.decide(answer["probabilities"], target)
        verdict.jev = answer
        verdict.label, verdict.scores = verdict.gate["top1"], dict(verdict.gate["probabilities"])
        verdict.accepted = verdict.status == "correct"
        return verdict

    def _jev_views(self, images, masks, target, keys, cached_jev=None):
        """JEV names every view (nearest first); the gate judges the mean of their raw distributions
        (insufficient, or correct/wrong by its top-1). ``cached_jev`` {key: raw probabilities} the
        caller kept from an earlier reply (JEV is deterministic) skips JEV for that view ("jev_cached").
        Views whose call fails are left out; when every call fails, the error propagates (HTTP 500)."""
        import numpy as np

        from perception.images import to_pil
        from perception.jev import average
        per_view, answers, failure = [], [], None
        for key, image, mask in zip(keys, images, masks):
            binary = np.asarray(to_pil(mask, "L")) > 0
            if not binary.any():
                raise ValueError(f"empty mask for view {key}")
            step, index = key if isinstance(key, tuple) and len(key) == 2 else (None, key)
            view = {"step": step, "index": index, "area": float(binary.mean()),
                    "clipped": bool(binary[0].any() or binary[-1].any() or binary[:, 0].any() or binary[:, -1].any()),
                    "scores": None, "margin": None, "label": None, "cached": False, "error": None}
            per_view.append(view)
            try:
                if key in (cached_jev or {}):
                    answer = {"probabilities": dict(cached_jev[key]), "latency_s": 0.0}
                    view["jev_cached"] = True
                else:
                    answer = self._jev_name(image, mask, target, self.jev_gate.words)
            except RuntimeError as error:
                if not self.jev.alive():
                    raise
                view["error"], failure = f"jev: {error}", error
                continue
            answers.append(answer["probabilities"])
            single = self.jev_gate.assess(answer["probabilities"], target)
            view.update(probabilities=answer["probabilities"], label=single["top1"], entropy=single["entropy"],
                        contention=single["contention"], score=single["score"], latency_s=answer["latency_s"])
        if not answers:
            raise RuntimeError(f"jev failed on all {len(per_view)} views: {failure}")
        status, assessment = self.jev_gate.decide(average(answers), target)
        return ViewsVerdict(status=status, source="jev", per_view=per_view, accepted=status == "correct",
                            jev={**assessment, "n_used": len(answers)})

    def _jev_sam3_views(self, images, masks, target, keys, forced, vocabulary, cached, cached_jev=None):
        """``verify_views``: JEV's unforced gate over the views' mean
        distribution; unforced and unsure -> "insufficient"; else SAM3 over every view
        (``cached`` scores reused) and ``select.fuse_views``: correct iff the target has the highest fused
        belief. ``fused`` is the decision, ``aggregate`` (margin, vote) is logged only. ``jev`` keeps JEV's
        assessment (``forced`` as asked)."""
        verdict = self._jev_views(images, masks, target, keys, cached_jev)
        verdict.jev["forced"] = bool(forced)
        if verdict.status == "insufficient" and not forced:
            return verdict
        for key, image, mask, view in zip(keys, images, masks, verdict.per_view):
            if key in cached:
                view["scores"], view["cached"] = dict(cached[key]), True
            else:
                view["scores"] = self.classify(image, mask, vocabulary)
            others = [v for c, v in view["scores"].items() if c != target]
            view["margin"] = view["scores"].get(target, 0.0) - (max(others) if others else 0.0)
            view["jev_label"], view["label"] = view.get("label"), select.top1(view["scores"])[0]
        verdict.aggregate = select.aggregate_views(verdict.per_view, target)
        verdict.fused = select.fuse_views(verdict.per_view, target)
        accepted = verdict.fused["accept"]
        verdict.status, verdict.source, verdict.accepted = ("correct" if accepted else "wrong"), "sam3", accepted
        return verdict

    def verify_views(self, images, masks, target, keys=None, vocabulary=None, cached_scores=None, forced=True,
                     cached_jev=None):
        """Close range: is the object seen in ``images`` (nearest first; ``masks`` nonzero on it, one per
        image) a ``target``? Returns a ``ViewsVerdict`` (``_jev_sam3_views``). ``keys[k]`` (e.g. (step, index))
        name the views; ``cached_scores`` {key: SAM3 scores} and ``cached_jev`` {key: raw JEV probabilities}
        the caller kept from earlier replies skip SAM3 / JEV for those views."""
        n = len(images)
        if not 1 <= n <= MULTIVIEW_MAX or len(masks) != n:
            raise ValueError(f"verify_views takes 1 to {MULTIVIEW_MAX} images, each with a mask")
        keys = [tuple(k) if isinstance(k, list) else k for k in keys] if keys is not None else list(range(n))
        if len(keys) != n:
            raise ValueError("keys must match images")
        cached = {tuple(k) if isinstance(k, list) else k: v for k, v in (cached_scores or {}).items()}
        cached_jev = {tuple(k) if isinstance(k, list) else k: v for k, v in (cached_jev or {}).items()}
        vocabulary = select.competitors(vocabulary or self.vocabulary, target)
        return self._jev_sam3_views(images, masks, target, keys, forced, vocabulary, cached, cached_jev)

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
