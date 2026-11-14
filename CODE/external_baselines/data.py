"""Registered RGB/depth data with the original experiment's validity convention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from deepoptics.training.runtime import DepthImageDataset


class Frames(DepthImageDataset):
    def __init__(self, config, split, shading_root=None, limit=None):
        root = Path(config["dataset"])
        super().__init__(root.parent, split, [root.name], config["max_valid_depth_m"],
                         config["max_valid_depth_m"], True, config["depth_unit_scale"])
        entries = json.loads((root / split / "metadata.json").read_text())["samples"]
        self.metadata = {entry["sample_id"]: entry for entry in entries}
        self.samples.sort(key=lambda row: (self.metadata[row[0].stem]["episode_index"],
                                          self.metadata[row[0].stem]["source_frame_index"]))
        if limit is not None:
            self.samples = self.samples[:limit]
        self.shading_root = shading_root

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        stem = self.samples[index][0].stem
        meta = self.metadata[stem]
        sample.update(episode=int(meta["episode_index"]), source_frame=int(meta["source_frame_index"]))
        if self.shading_root is not None:
            with Image.open(self.shading_root / self.split / f"{stem}.png") as image:
                shading = np.array(image.convert("L"), dtype=np.float32, copy=True)
            # PRISM explicitly expects luminance in [0,255], not [0,1].
            sample["shading"] = torch.from_numpy(shading[None])
        return sample

    def clips(self, length):
        clips, current = [], []
        previous = None
        for index, (path, _, _) in enumerate(self.samples):
            meta = self.metadata[path.stem]
            identity = (meta["episode_index"], meta["source_frame_index"])
            continuous = previous is not None and identity == (previous[0], previous[1] + 1)
            if current and (not continuous or len(current) == length):
                clips.append(current)
                current = []
            current.append(index)
            previous = identity
        if current:
            clips.append(current)
        return clips


class Clips(Dataset):
    def __init__(self, frames, length):
        self.frames = frames
        self.indices = frames.clips(length)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        samples = [self.frames[i] for i in self.indices[index]]
        return {key: torch.stack([row[key] for row in samples])
                for key in ("image", "depth_m", "depth_log", "valid_mask")}


def seed_worker(worker_id):
    import random
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
