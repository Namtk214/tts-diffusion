"""Frozen DINOv2 image features for distribution metrics (energy distance, sliced W1,
within-prompt diversity).  Images in, CLS features out."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image


class DinoFeatures:
    def __init__(self, model_id: str = "facebook/dinov2-base", device: str = "cuda"):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.model_id = model_id

    @torch.no_grad()
    def __call__(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            inp = self.processor(images=[im.convert("RGB") for im in images[i:i + batch_size]],
                                 return_tensors="pt").to(self.device)
            h = self.model(**inp).last_hidden_state[:, 0]
            out.append(h.float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, self.model.config.hidden_size), np.float32)
