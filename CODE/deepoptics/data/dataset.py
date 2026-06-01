import os
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class DepthImageDataset(Dataset):
    def __init__(
        self,
        image_dir: str | Path,
        depth_dir: str | Path | None,
        max_valid_depth_m: float,
        invalid_depth_value_m: float,
        require_depth: bool,
    ):
        self.image_dir = Path(image_dir)
        self.depth_dir = Path(depth_dir) if depth_dir is not None else None
        self.max_valid_depth_m = max_valid_depth_m
        self.invalid_depth_value_m = invalid_depth_value_m
        self.require_depth = require_depth

        self.image_paths = sorted(
            self.image_dir.glob("*.npy"),
            key=lambda path: [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", str(path))],
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No .npy images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        image_path = self.image_paths[index]
        image = np.load(image_path).astype(np.float32)
        image = self._to_chw(image)
        image_tensor = torch.from_numpy(image) / 255.0

        sample = {
            "image": image_tensor,
            "sample_id": image_path.name,
        }

        if self.require_depth:
            if self.depth_dir is None:
                raise ValueError("depth_dir is required when require_depth is true")
            depth_path = self.depth_dir / image_path.name.replace(".npy", "_depth.npy")
            if not depth_path.exists():
                raise FileNotFoundError(f"Missing depth file for {image_path}: {depth_path}")
            depth_m = np.load(depth_path).astype(np.float32)
            valid_mask = np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m < self.max_valid_depth_m)
            depth_m = np.where(valid_mask, depth_m, self.invalid_depth_value_m).astype(np.float32)
            if depth_m.ndim == 2:
                depth_m = depth_m[None, :, :]
                valid_mask = valid_mask[None, :, :]
            sample["depth_m"] = torch.from_numpy(depth_m)
            sample["depth_log"] = torch.log(sample["depth_m"] + 1e-8)
            sample["valid_mask"] = torch.from_numpy(valid_mask)

        return sample

    @staticmethod
    def _to_chw(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape[2] == 3:
            return image.transpose(2, 0, 1)
        if image.ndim == 3 and image.shape[0] == 3:
            return image
        raise ValueError(f"Expected image shape [H,W,3] or [3,H,W], got {image.shape}")
