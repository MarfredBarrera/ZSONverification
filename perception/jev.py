"""JEV-27B-VL naming and its frozen uncertainty gate (``JevGate``); ``python -m perception.jev quantize`` prepares weights."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
import os
import time

JEV_SOURCE = "/models/JEV-27B-VL"
JEV_DIR = os.environ.get("JEV_DIR", "/data/models/JEV-27B-VL-int8")
JEV_GATE = "perception/jev_gate_hm3d.json"
CONFUSERS = {"couch": ["armchair", "chair", "bench", "bed", "cushion"],
             "chair": ["armchair", "stool", "bench", "couch", "table"],
             "bed": ["couch", "bench", "ottoman or pouf", "table", "clothes"],
             "tv": ["picture", "mirror", "window", "cabinet", "monitor"],
             "potted plant": ["vase", "lamp", "flowers", "sculpture", "curtain"],
             "toilet": ["sink", "bathtub", "toilet paper holder", "trash can"]}
FILLERS = ["chair", "couch", "bed", "toilet", "tv", "potted plant", "table", "lamp", "cabinet", "picture", "mirror",
           "window", "door", "shelf", "pillow", "rug", "box", "sink"]
OTHER = "something else"
STATE = "Robot camera image of a room; one object is outlined in red: "
QUESTION = "What is the object outlined in red?"
IMG = "<|vision_start|><|image_pad|><|vision_end|>"
LETTERS = "ABCDEFGHIJKLMNOP"


def known(target):
    """True when ``target`` has a confuser list."""
    return target in CONFUSERS


def name_opts(target):
    """The 16 gate naming options: target, confusers and fillers, sorted, then "something else"."""
    options = [target] + CONFUSERS.get(target, [])
    options += [f for f in FILLERS if f not in options][:15 - len(options)]
    return sorted(options) + [OTHER]


def contention_confusers(target):
    """The look-alikes contention compares with (armchair is folded into chair)."""
    return [c for c in CONFUSERS.get(target, []) if not (target == "chair" and c == "armchair")]


def decision_text(kind, state, question, options):
    """The decision prompt template (``state``: strings, and None per image)."""
    lines = options if kind != "choice" else [f"{LETTERS[i]}) {o}" for i, o in enumerate(options)]
    text = f"[kind] {kind}\n[state] " + "".join(p if isinstance(p, str) else IMG for p in state)
    return text + f"\n[question] {question}\n[options]\n" + "\n".join(lines) + "\n[decision]:"


APPROACH_LOOKALIKES = {"couch": ["chair", "stool", "bed", "cushion"],
                       "chair": ["stool", "couch", "table"],
                       "bed": ["couch", "stool", "table", "clothes"],
                       "tv": ["picture", "mirror", "window", "cabinet"],
                       "potted plant": ["lamp", "curtain"],
                       "toilet": ["sink", "bathtub", "shower"]}
APPROACH_FILLERS = ["chair", "couch", "bed", "toilet", "tv", "potted plant", "table", "lamp", "cabinet", "picture",
                    "mirror", "window", "door", "shelf", "sink", "stool", "cushion", "counter", "curtain", "towel"]


def approach_opts(target):
    """The 16 approach-phase naming options over HM3D words."""
    options = [target] + APPROACH_LOOKALIKES.get(target, [])
    options += [f for f in APPROACH_FILLERS if f not in options][:15 - len(options)]
    return sorted(options) + [OTHER]


def naming_text(target, words="gate"):
    """(prompt text, options) of the naming question; ``words`` is "gate" or "approach"."""
    if words not in ("gate", "approach"):
        raise ValueError(f"words must be gate or approach, not {words!r}")
    options = name_opts(target) if words == "gate" else approach_opts(target)
    return decision_text("choice", [STATE, None], QUESTION, options), options


def fold(probabilities, target):
    """A copy with p(armchair) added to p(chair) for chair targets."""
    folded = dict(probabilities)
    if target == "chair" and "armchair" in folded:
        folded["chair"] = folded.get("chair", 0.0) + folded.pop("armchair")
    return folded


def entropy(probabilities, k=16):
    """Normalized entropy H / log k over the positive probabilities."""
    import numpy as np
    p = np.array([x for x in probabilities.values() if x > 0])
    return float(-(p * np.log(p)).sum() / math.log(k)) if len(p) > 1 else 0.0


def contention(probabilities, target, words="gate"):
    """min(p_target, max look-alike p) on a folded distribution; 0 without a confuser list."""
    confusers = contention_confusers(target) if words == "gate" else APPROACH_LOOKALIKES.get(target, [])
    if not confusers:
        return 0.0
    return min(probabilities.get(target, 0.0), max(probabilities.get(c, 0.0) for c in confusers))


def top1(probabilities):
    """The most probable option; ties go to the first in option order."""
    return max(probabilities, key=probabilities.get)


def average(distributions):
    """The mean of several distributions over the same options."""
    if not distributions:
        raise ValueError("no distributions")
    return {o: sum(d[o] for d in distributions) / len(distributions) for o in distributions[0]}


@dataclass
class JevGate:
    """Frozen reference distributions of entropy and contention, and the threshold on their mean percentile."""
    entropy_reference: list
    contention_reference: list
    threshold: float
    words: str = "gate"

    @staticmethod
    def percentile(reference, value):
        return (bisect_left(reference, value) + bisect_right(reference, value)) / (2 * len(reference))

    def assess(self, probabilities, target):
        """Gate signals of one raw JEV naming distribution (folded probabilities, top1, entropy, score, ...)."""
        folded = fold(probabilities, target)
        h, c = entropy(folded), contention(folded, target, self.words)
        pe, pc = self.percentile(self.entropy_reference, h), self.percentile(self.contention_reference, c)
        score = (pe + pc) / 2
        return {"probabilities": folded, "top1": top1(folded), "entropy": h, "contention": c, "pct_entropy": pe,
                "pct_contention": pc, "score": score, "threshold": self.threshold,
                "insufficient": score >= self.threshold, "known_target": known(target)}

    def decide(self, probabilities, target):
        """(status, assessment): "insufficient" when unsure, else "correct" iff the top-1 option is the target."""
        assessment = self.assess(probabilities, target)
        if assessment["insufficient"]:
            return "insufficient", assessment
        return ("correct" if assessment["top1"] == target else "wrong"), assessment

    @classmethod
    def load(cls, path):
        import json
        with open(path) as stream:
            frozen = json.load(stream)
        return cls(frozen["entropy_reference"], frozen["contention_reference"], frozen["threshold"],
                   frozen.get("words", "gate"))


class _CpuEmbedding:
    """The token embedding table kept on CPU; a plain callable, so ``model.to`` never moves it back."""

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, ids):
        import torch
        return torch.nn.functional.embedding(ids.cpu(), self.weight).to(ids.device)


class JevJudge:
    """JEV-27B-VL from the pre-quantized ``JEV_DIR``: 8-bit weights, LoRA as hooks, slim output head."""

    def __init__(self, path=JEV_DIR):
        import json
        from pathlib import Path

        import torch
        from safetensors.torch import load_file
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        path = Path(path)
        if not (path / "config.json").exists() or "quantization_config" not in json.load(open(path / "config.json")):
            raise FileNotFoundError(f"{path} is not a pre-quantized JEV copy; run: python -m perception.jev quantize")
        self.processor = AutoProcessor.from_pretrained(path)
        self.device = "cuda"
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16,
                                                                     device_map="cuda").eval()
        cfg = json.load(open(path / "adapter_vllm/adapter_config.json"))
        scale = cfg["lora_alpha"] / cfg["r"]
        weights = load_file(path / "adapter_vllm/adapter_model.safetensors")
        modules = dict(self.model.named_modules())
        self.lora_pairs, self.head_lora = 0, None
        for key in weights:
            if ".lora_A." not in key:
                continue
            name = key.split("base_model.model.", 1)[-1].split(".lora_A.")[0]
            candidates = [name, name.replace("model.", "model.language_model.", 1), "model." + name]
            module = next((modules[c] for c in candidates if c in modules), None)
            if module is None:
                raise KeyError(f"no module for {key}")
            a, b = weights[key].float(), weights[key.replace(".lora_A.", ".lora_B.")].float()
            a, b = a.to(self.device, torch.bfloat16), (scale * b).to(self.device, torch.bfloat16)
            if module is self.model.lm_head:
                self.head_lora = (a, b)
            module.register_forward_hook(
                lambda mod, inp, out, a=a, b=b: out + ((inp[0].to(a.dtype) @ a.T) @ b.T).to(out.dtype))
            self.lora_pairs += 1
        del weights, modules, module
        self.head = json.load(open(path / "adapter_vllm/decision_head.json"))
        self.temperature = json.load(open(path / "calibration.json"))["per_kind"]
        self._slim()
        print(f"JEV {path}: int8, LoRA hooks {self.lora_pairs} pairs, slim head {len(self.rows)} rows, "
              f"GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    def _slim(self):
        import torch
        head = self.model.lm_head
        if len(head._forward_hooks) != (self.head_lora is not None) or head._forward_pre_hooks:
            raise RuntimeError("lm_head has hooks other than its LoRA; cannot slim it")
        ids = sorted(set(self.head["verbalizer_ids"]))
        self.rows = {t: k for k, t in enumerate(ids)}
        self.head_weight = head.weight.detach()[ids].clone()
        if self.head_lora is not None:
            a, b = self.head_lora
            self.head_lora = (a, b[ids].clone())
        self.model.lm_head = torch.nn.Identity()
        language = self.model.model.language_model
        weight = language.embed_tokens.weight.detach().cpu()
        del language.embed_tokens
        language.embed_tokens = _CpuEmbedding(weight)
        del head, weight
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def choice(self, image, target, words="gate"):
        """JEV's naming distribution for the outlined frame: {probabilities, options, latency_s, n_tokens}."""
        text, options = naming_text(target, words)
        return self._choose(image, text, options)

    def _choose(self, image, text, options):
        import torch
        start = time.perf_counter()
        x = self.processor(text=[text], images=[image], return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.inference_mode():
            last = self.model(**x, logits_to_keep=1).logits[0, -1]
            kept = last @ self.head_weight.T
            if self.head_lora is not None:
                a, b = self.head_lora
                kept = kept + ((last.to(a.dtype) @ a.T) @ b.T).to(kept.dtype)
            kept = kept.float()
            value = lambda t: kept[self.rows[t]].item()
        s = self.head["slots"]["ranges"]["choice"][0]
        ids = self.head["verbalizer_ids"][s: s + len(options)]
        z = [(value(t) + self.head["bias"][s + i]) / self.temperature["choice"] for i, t in enumerate(ids)]
        e = [math.exp(v - max(z)) for v in z]
        return {"probabilities": {o: round(v / sum(e), 5) for o, v in zip(options, e)}, "options": options,
                "latency_s": time.perf_counter() - start, "n_tokens": int(x["input_ids"].shape[1])}


def quantize(src=JEV_SOURCE, dst=JEV_DIR):
    """Load the bf16 release in bitsandbytes 8-bit and save it with the files JevJudge reads to ``dst``."""
    import shutil
    from pathlib import Path

    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    src, dst = Path(src), Path(dst)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        src, dtype=torch.bfloat16, device_map="cuda", quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    model.save_pretrained(dst)
    AutoProcessor.from_pretrained(src).save_pretrained(dst)
    shutil.copytree(src / "adapter_vllm", dst / "adapter_vllm", dirs_exist_ok=True)
    for name in ("calibration.json", "LICENSE"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    print(f"quantized {src} -> {dst}", flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] != ["quantize"] or len(sys.argv) not in (2, 4):
        sys.exit("usage: python -m perception.jev quantize [src dst]")
    quantize(*sys.argv[2:4])
