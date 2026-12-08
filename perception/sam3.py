"""SAM3 image model: text-prompted instance masks and scores (the ``sam3`` worker role)."""
from pathlib import Path

import numpy as np


class LazyMasks:
    """One query's candidate masks, upsampled to the frame (bool (H, W)) only when indexed."""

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
        """IoU of every candidate with ``other`` ((H, W) bool), computed on the GPU."""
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
    """SAM3 loaded once; detects text prompts in frames."""

    BATCH = 3
    THRESHOLD = 0.0

    def __init__(self, checkpoint="/data/checkpoints/sam3/sam3.pt"):
        import torch

        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing SAM3 checkpoint: {self.checkpoint}. Run scripts/download_models.sh."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        model = build_sam3_image_model(checkpoint_path=str(self.checkpoint), load_from_HF=False)
        model.eval()
        self.processor = Sam3Processor(model, device="cuda", confidence_threshold=self.THRESHOLD)

    def detect_many(self, image, queries, *, spatial_queries=None):
        """SAM3 on several text queries at once: {query: {scores, boxes, masks}}; ``spatial_queries`` limits boxes/masks."""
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
        from sam3.model.data_misc import FindStage

        model, width, height = self.processor.model, image.width, image.height
        detections = {}
        scale = torch.tensor([width, height, width, height], device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_out = self.processor.set_image(image)["backbone_out"]
            for start in range(0, len(queries), self.BATCH):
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
                    keep = probs[n] > self.THRESHOLD
                    found = {"scores": probs[n][keep].float().cpu().numpy()}
                    if query in spatial_queries:
                        boxes = box_ops.box_cxcywh_to_xyxy(out["pred_boxes"][n][keep]) * scale
                        found["boxes"] = boxes.float().cpu().numpy().reshape(-1, 4)
                        found["masks"] = LazyMasks(out["pred_masks"][n][keep], (height, width))
                    detections[query] = found
                del out
        return detections
