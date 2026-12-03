"""SAM3 image model: text-prompted instance masks and scores (the ``sam3`` worker role)."""
from pathlib import Path

import numpy as np


class LazyMasks:
    """One query's candidate masks, upsampled to the frame (bool (H, W)) only when indexed: with
    threshold 0 SAM3 keeps all ~200 candidates per query and callers read only a few."""

    def __init__(self, logits, size):
        self.logits, self.size, self.cache = logits, size, {}

    def __len__(self):
        return len(self.logits)

    def __getitem__(self, n):
        if not -len(self) <= n < len(self):
            raise IndexError(n)
        n %= len(self)
        if n not in self.cache:
            import torch
            from sam3.model.data_misc import interpolate

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                mask = interpolate(self.logits[n][None, None], self.size, mode="bilinear",
                                   align_corners=False).sigmoid() > 0.5
            self.cache[n] = mask[0, 0].cpu().numpy()
        return self.cache[n]

    def iou(self, other):
        """IoU of every candidate with ``other`` ((H, W) bool), computed on the GPU in one pass
        (integer counts, so it equals ``worker._iou`` on each upsampled mask)."""
        import torch
        from sam3.model.data_misc import interpolate

        if not len(self):
            return np.zeros(0)
        other = torch.as_tensor(other, device=self.logits.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            masks = interpolate(self.logits[:, None], self.size, mode="bilinear",
                                align_corners=False).sigmoid()[:, 0] > 0.5
        inter = (masks & other).sum((1, 2)).cpu().numpy()
        union = (masks | other).sum((1, 2)).cpu().numpy()
        return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


class SAM3Preprocessor:
    """Load SAM3 once; detect text prompts in frames."""

    BATCH = 3   # queries per batched SAM3 pass (speed vs GPU memory); 7 peaked at 6.8 GiB and OOMed next to JEV + planner on one L40S

    def __init__(self, checkpoint="/data/checkpoints/sam3/sam3.pt", threshold=0.0, max_masks=1):
        import torch

        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing SAM3 checkpoint: {self.checkpoint}. Run scripts/download_models.sh."
            )
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if type(max_masks) is not int or max_masks < 1:
            raise ValueError("max_masks must be a positive integer")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run scripts/check_dependencies.sh.")
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        model = build_sam3_image_model(checkpoint_path=str(self.checkpoint), load_from_HF=False)
        model.eval()
        self.threshold = threshold
        self.max_masks = max_masks
        self.processor = Sam3Processor(model, device="cuda", confidence_threshold=threshold)

    @staticmethod
    def highest_confidence_indices(scores, mask_count, threshold, max_masks):
        """Return up to ``max_masks`` threshold-passing candidates by score."""
        scores = np.asarray(scores).reshape(-1)
        if len(scores) != mask_count:
            raise ValueError("SAM3 returned a different number of scores and masks")
        eligible = np.flatnonzero(np.isfinite(scores) & (scores >= threshold))
        # A stable sort makes equal-confidence ties deterministic.
        ranked = eligible[np.argsort(-scores[eligible], kind="stable")]
        return ranked[:max_masks].tolist()

    def detect_many(self, image, queries, *, spatial_queries=None):
        """Run several text queries on ``image`` in one batched SAM3 pass: the image is
        encoded once and all queries go through the text encoder and the grounding
        decoder together (the same post-processing as ``Sam3Processor._forward_grounding``).

        The returned mapping preserves the input query order. By default every result
        includes boxes and ``LazyMasks``; ``spatial_queries`` restricts them to the prompts
        whose localization output is actually needed.
        """
        queries = list(queries)
        if not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError("queries must be a nonempty sequence of nonempty strings")
        if len(set(queries)) != len(queries):
            raise ValueError("queries must not contain duplicates")
        spatial_queries = set(queries if spatial_queries is None else spatial_queries)
        if not spatial_queries.issubset(queries):
            raise ValueError("spatial_queries must be a subset of queries")
        import torch
        from sam3.model import box_ops
        from sam3.model.data_misc import FindStage, interpolate

        model, width, height = self.processor.model, image.width, image.height
        detections = {}
        scale = torch.tensor([width, height, width, height], device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_out = self.processor.set_image(image)["backbone_out"]
            for start in range(0, len(queries), self.BATCH):   # GPU memory grows ~0.35 GB per query in a pass
                chunk = queries[start:start + self.BATCH]
                backbone_out.update(model.backbone.forward_text(chunk, device="cuda"))
                text_ids = torch.arange(len(chunk), device="cuda")
                find = FindStage(img_ids=torch.zeros_like(text_ids), text_ids=text_ids, input_boxes=None,
                                 input_boxes_mask=None, input_boxes_label=None, input_points=None,
                                 input_points_mask=None)
                out = model.forward_grounding(backbone_out=backbone_out, find_input=find, find_target=None,
                                              geometric_prompt=model._get_dummy_prompt(len(chunk)))
                probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
                for n, query in enumerate(chunk):
                    keep = probs[n] > self.threshold
                    found = {"scores": probs[n][keep].float().cpu().numpy()}
                    if query in spatial_queries:
                        boxes = box_ops.box_cxcywh_to_xyxy(out["pred_boxes"][n][keep]) * scale
                        found["boxes"] = boxes.float().cpu().numpy().reshape(-1, 4)
                        found["masks"] = LazyMasks(out["pred_masks"][n][keep], (height, width))
                    detections[query] = found
                del out
        return detections

    def detect(self, image, query):
        """Return every SAM3 candidate for `query`, before any confidence filter.

        `image` is a normalized RGB PIL image. The result preserves SAM3's raw
        output so callers can apply their own thresholds or scoring::

            {"scores": np.ndarray (N,) float32,
             "boxes":  np.ndarray (N, 4) float32, xyxy pixels,
             "masks":  LazyMasks, masks[n] is (H, W) bool at the source resolution}

        This is the shared model call: `masks_for_query` filters and writes on
        top of it, and experiments consume the unfiltered candidates directly.
        """
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        return self.detect_many(image, [query])[query]
