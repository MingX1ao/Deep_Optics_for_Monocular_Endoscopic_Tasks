import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import yaml

from deepoptics.models import ChromaticUNet, End2EndOptical, LightAttentionUNet, UNet
from deepoptics.optics import OpticalSystem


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
        sample = {
            "image": torch.from_numpy(image) / 255.0,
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
            plate_mode=optics_cfg["plate_mode"],
            plate_n_basis=optics_cfg.get("plate_n_basis"),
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
