from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image


class RelativeDepthEstimator:
    def __init__(
        self,
        model_id: str,
        cache_dir: str | Path | None,
        local_files_only: bool = False,
    ) -> None:
        cache_path = Path(cache_dir).resolve() if cache_dir else None
        if cache_path is not None:
            cache_path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(cache_path))
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(
            model_id,
            cache_dir=cache_path,
            local_files_only=local_files_only,
            use_fast=False,
        )
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_id,
            cache_dir=cache_path,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def estimate(self, image_bgr: np.ndarray) -> np.ndarray:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=Image.fromarray(image_rgb), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        prediction = self.model(**inputs).predicted_depth.unsqueeze(1)
        prediction = functional.interpolate(
            prediction,
            size=image_bgr.shape[:2],
            mode="bicubic",
            align_corners=False,
        )[0, 0]
        return prediction.float().cpu().numpy()


def robust_normalize(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    selected = np.isfinite(values)
    if mask is not None:
        selected &= np.asarray(mask, dtype=bool)
    if np.count_nonzero(selected) < 2:
        return np.zeros_like(values)
    low, high = np.percentile(values[selected], [2.0, 98.0])
    if high - low < 1e-6:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0.0, 1.0)
