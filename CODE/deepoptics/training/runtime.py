import os
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import yaml

from deepoptics.models import ChromaticUNet, End2EndOptical, LightAttentionUNet, UNet
from deepoptics.optics import OpticalSystem


class DepthImageDataset(Dataset):
    def __init__(
        self,
        dataset_root: str | Path,
        split: str,
        cases: list[str],
        max_valid_depth_m: float,
        invalid_depth_value_m: float,
        require_depth: bool,
        depth_unit_scale: float = 1.0,
    ):
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.cases = cases
        self.max_valid_depth_m = max_valid_depth_m
        self.invalid_depth_value_m = invalid_depth_value_m
        self.require_depth = require_depth
        self.depth_unit_scale = depth_unit_scale
        self.samples = self._discover_samples()

        if not self.samples:
            raise FileNotFoundError("No paired samples found for the configured dataset")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        image_path, depth_path, sample_id = self.samples[index]
        image = self._load_image(image_path)
        image = self._to_chw(image)
        sample = {
            "image": torch.from_numpy(image) / 255.0,
            "sample_id": sample_id,
        }

        if self.require_depth:
            depth_m = np.load(depth_path).astype(np.float32) * self.depth_unit_scale
            valid_mask = np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m < self.max_valid_depth_m)
            depth_m = np.where(valid_mask, depth_m, self.invalid_depth_value_m).astype(np.float32)
            if depth_m.ndim == 2:
                depth_m = depth_m[None, :, :]
                valid_mask = valid_mask[None, :, :]
            sample["depth_m"] = torch.from_numpy(depth_m)
            sample["depth_log"] = torch.log(sample["depth_m"] + 1e-8)
            sample["valid_mask"] = torch.from_numpy(valid_mask)

        return sample

    def _discover_samples(self) -> list[tuple[Path, Path, str]]:
        samples = []
        for case in self.cases:
            split_dir = self.dataset_root / case / self.split
            image_dir = split_dir / "images"
            depth_dir = split_dir / "depths"
            if not image_dir.is_dir():
                raise FileNotFoundError(f"Missing image directory: {image_dir}")
            if self.require_depth and not depth_dir.is_dir():
                raise FileNotFoundError(f"Missing depth directory: {depth_dir}")

            for image_path in sorted(image_dir.glob("*.png"), key=lambda path: self._natural_key(path.name)):
                depth_path = depth_dir / f"{image_path.stem}.npy"
                if self.require_depth and not depth_path.exists():
                    raise FileNotFoundError(f"Missing depth file for {image_path}: {depth_path}")
                sample_id = f"{case}/{self.split}/{image_path.stem}"
                samples.append((image_path, depth_path, sample_id))

        return sorted(samples, key=lambda item: self._natural_key(item[2]))

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        image = Image.open(path).convert("RGB")
        return np.asarray(image, dtype=np.float32)

    @staticmethod
    def _to_chw(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape[2] == 3:
            return image.transpose(2, 0, 1)
        if image.ndim == 3 and image.shape[0] == 3:
            return image
        raise ValueError(f"Expected image shape [H,W,3] or [3,H,W], got {image.shape}")

    @staticmethod
    def _natural_key(text: str):
        return [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", str(text))]


def build_dataset(data_cfg: dict, require_depth: bool) -> DepthImageDataset:
    return DepthImageDataset(
        dataset_root=data_cfg["dataset_root"],
        split=data_cfg["split"],
        cases=data_cfg["cases"],
        depth_unit_scale=data_cfg.get("depth_unit_scale", 1.0),
        max_valid_depth_m=data_cfg["max_valid_depth_m"],
        invalid_depth_value_m=data_cfg["invalid_depth_value_m"],
        require_depth=require_depth,
    )


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(config: dict) -> torch.nn.Module:
    if config["mode"] == "end2end":
        optics_cfg = config["optics"]
        optical = OpticalSystem(
            plate_tolerance=optics_cfg.get("plate_tolerance"),
            plate_regularizer=optics_cfg.get("plate_regularizer"),
            wave_resolution=optics_cfg["wave_resolution"],
            wavelengths=optics_cfg["wavelengths"],
            sensor_distance=optics_cfg["sensor_distance"],
            sensor_resolution=optics_cfg["sensor_resolution"],
            optical_pixel_size=optics_cfg["optical_pixel_size"],
            sensor_pixel_size=optics_cfg["sensor_pixel_size"],
            refractive_indices=optics_cfg["refractive_indices"],
            phase_plate_refractive_indices=optics_cfg["phase_plate_refractive_indices"],
            focal_length=optics_cfg["focal_length"],
            aperture_size=optics_cfg["aperture_size"],
            frequency_range=optics_cfg["frequency_range"],
            use_planar_incidence=optics_cfg["use_planar_incidence"],
            depth_bins_m=optics_cfg["depth_bins_m"],
            distance_plate_lens=optics_cfg["distance_plate_lens"],
            noise_sigma=optics_cfg["noise_sigma"],
            use_lens=optics_cfg.get("use_lens", True),
        )
        return End2EndOptical(optical=optical, reconstruction_net=build_unet(config))

    if config["mode"] == "unet":
        return build_unet(config)

    raise ValueError(f"Unsupported training mode: {config['mode']}")


def build_unet(config: dict) -> UNet:
    model_cfg = config["model"]
    data_cfg = config["data"]
    architecture = model_cfg["architecture"]
    kwargs = {
        "num_conv": model_cfg["num_conv"],
        "num_channels": model_cfg["num_channels"],
        "in_channels": model_cfg["in_channels"],
        "image_mean": data_cfg.get("image_mean"),
        "image_std": data_cfg.get("image_std"),
    }
    if architecture == "unet":
        return UNet(**kwargs)
    if architecture == "chromatic_unet":
        return ChromaticUNet(**kwargs)
    if architecture == "light_attention_unet":
        return LightAttentionUNet(**kwargs)
    raise ValueError(f"Unsupported model architecture: {architecture}")


def sanitize_gradients(model: torch.nn.Module, clip_value: float | None) -> None:
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad = torch.nan_to_num(parameter.grad, nan=0.0, posinf=0.0, neginf=0.0)

    if clip_value is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    amp: bool,
) -> float:
    model.eval()
    criterion = torch.nn.SmoothL1Loss(reduction="mean")
    total_loss = 0.0
    total_batches = 0

    for batch in tqdm(loader, desc="Validation", unit="batch", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        depth_log = batch["depth_log"].to(device, non_blocking=True)

        with torch.autocast(device.type, enabled=amp):
            if mode == "end2end":
                pred_depth_log, _, phase_reg = model(image, depth_log)
                loss = criterion(pred_depth_log, depth_log) + phase_reg
            else:
                pred_depth_log = model(image)
                loss = criterion(pred_depth_log, depth_log)

        total_loss += loss.item()
        total_batches += 1

    model.train()
    return total_loss / max(total_batches, 1)


def depth_metrics(depth_m: np.ndarray, pred_m: np.ndarray, valid_mask: np.ndarray | None = None) -> dict[str, float]:
    if valid_mask is None:
        valid_mask = np.isfinite(depth_m) & np.isfinite(pred_m) & (depth_m > 0) & (pred_m > 0)

    depth = np.maximum(depth_m[valid_mask], 1e-8)
    pred = np.maximum(pred_m[valid_mask], 1e-8)
    ratio = np.maximum(depth / pred, pred / depth)

    return {
        "abs_rel": float(np.mean(np.abs(depth - pred) / depth)),
        "sq_rel": float(np.mean(np.square(depth - pred) / depth)),
        "rmse": float(np.sqrt(np.mean(np.square(depth - pred)))),
        "rmse_log": float(np.sqrt(np.mean(np.square(np.log(depth) - np.log(pred))))),
        "a1": float(np.mean(ratio < 1.25)),
        "a2": float(np.mean(ratio < 1.25**2)),
        "a3": float(np.mean(ratio < 1.25**3)),
    }
