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


def load_config_for_checkpoint(config_path: str | Path | None, checkpoint_path: str | Path | None) -> dict:
    run_dir = checkpoint_run_dir(checkpoint_path)
    if run_dir is not None:
        run_config = run_dir / "config.yaml"
        if run_config.is_file():
            return load_config(run_config)

    if config_path is None:
        raise ValueError("--config is required unless --checkpoint points to a run directory or run checkpoint with config.yaml")
    return load_config(config_path)


def resolve_checkpoint_path(checkpoint_path: str | Path, checkpoint_name: str = "best.pt") -> Path:
    checkpoint = Path(checkpoint_path)
    path = checkpoint / checkpoint_name if checkpoint.is_dir() else checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def load_model_checkpoint_state(checkpoint_path: str | Path, device: torch.device, checkpoint_name: str = "best.pt") -> dict:
    state = torch.load(resolve_checkpoint_path(checkpoint_path, checkpoint_name), map_location=device)
    return state.get("model", state.get("state_dict", state))


def validate_phase_plate_optics_config(current_config: dict, checkpoint_path: str | Path) -> Path:
    run_dir = checkpoint_run_dir(checkpoint_path)
    if run_dir is None:
        raise ValueError("Phase plate checkpoint path is required")

    pretrain_config_path = run_dir / "config.yaml"
    if not pretrain_config_path.is_file():
        raise FileNotFoundError(f"Missing pretraining config for phase plate checkpoint: {pretrain_config_path}")

    pretrain_config = load_config(pretrain_config_path)
    mismatches = compare_values(current_config["optics"], pretrain_config["optics"], "optics")
    if mismatches:
        details = "\n".join(f"- {message}" for message in mismatches[:20])
        overflow = "" if len(mismatches) <= 20 else f"\n- ... {len(mismatches) - 20} more mismatch(es)"
        raise ValueError(
            "Current training optics config does not match the pretraining optics config:\n"
            f"{details}{overflow}"
        )

    return pretrain_config_path


def compare_values(current, reference, path: str) -> list[str]:
    if isinstance(current, dict) and isinstance(reference, dict):
        messages = []
        current_keys = set(current)
        reference_keys = set(reference)
        for key in sorted(current_keys - reference_keys):
            messages.append(f"{path}.{key}: present in current config, missing in pretraining config")
        for key in sorted(reference_keys - current_keys):
            messages.append(f"{path}.{key}: missing in current config, present in pretraining config")
        for key in sorted(current_keys & reference_keys):
            messages.extend(compare_values(current[key], reference[key], f"{path}.{key}"))
        return messages

    if isinstance(current, list) and isinstance(reference, list):
        if len(current) != len(reference):
            return [f"{path}: length differs, current={len(current)}, pretraining={len(reference)}"]
        messages = []
        for index, (current_value, reference_value) in enumerate(zip(current, reference)):
            messages.extend(compare_values(current_value, reference_value, f"{path}[{index}]"))
        return messages

    if isinstance(current, (int, float)) and isinstance(reference, (int, float)):
        if float(current) != float(reference):
            return [f"{path}: current={current}, pretraining={reference}"]
        return []

    if current != reference:
        return [f"{path}: current={current}, pretraining={reference}"]
    return []


def load_phase_plate_checkpoint(
    phase_plate: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
    checkpoint_name: str = "best.pt",
) -> Path:
    path = resolve_checkpoint_path(checkpoint_path, checkpoint_name)
    state = torch.load(path, map_location=device)
    phase_plate_state = extract_phase_plate_state(state)

    current_state = phase_plate.state_dict()
    trainable_state = {}
    for key in ("params_real", "params_imag"):
        if key not in phase_plate_state:
            raise ValueError(f"Phase plate checkpoint is missing {key}: {path}")
        if phase_plate_state[key].shape != current_state[key].shape:
            raise ValueError(
                f"Phase plate checkpoint shape mismatch for {key}: "
                f"checkpoint {tuple(phase_plate_state[key].shape)} vs current {tuple(current_state[key].shape)}"
            )
        trainable_state[key] = phase_plate_state[key]

    phase_plate.load_state_dict(trainable_state, strict=False)
    return path


def extract_phase_plate_state(state: dict) -> dict:
    if "optical_plate" in state:
        return state["optical_plate"]

    state_dict = state.get("model", state.get("state_dict", state))
    prefixes = ("optical.optical_plate.", "optical_plate.")
    for prefix in prefixes:
        phase_plate_state = {
            key.removeprefix(prefix): value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        if phase_plate_state:
            return phase_plate_state

    return state_dict


def checkpoint_run_dir(checkpoint_path: str | Path | None) -> Path | None:
    if checkpoint_path is None:
        return None
    checkpoint = Path(checkpoint_path)
    return checkpoint if checkpoint.is_dir() else checkpoint.parent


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
        return End2EndOptical(optical=build_optical_system(config), reconstruction_net=build_unet(config))

    if config["mode"] == "unet":
        return build_unet(config)

    raise ValueError(f"Unsupported training mode: {config['mode']}")


def build_optical_system(config: dict) -> OpticalSystem:
    optics_cfg = config["optics"]
    return OpticalSystem(
        plate_tolerance=optics_cfg.get("plate_tolerance"),
        plate_regularizer=optics_cfg.get("plate_regularizer"),
        wave_resolution=optics_cfg["wave_resolution"],
        wavelengths=optics_cfg["wavelengths"],
        sensor_resolution=optics_cfg["sensor_resolution"],
        optical_pixel_size=optics_cfg["optical_pixel_size"],
        sensor_pixel_size=optics_cfg["sensor_pixel_size"],
        refractive_indices=optics_cfg["refractive_indices"],
        phase_plate_refractive_indices=optics_cfg["phase_plate_refractive_indices"],
        focal_length=optics_cfg["focal_length"],
        aperture_size=optics_cfg["aperture_size"],
        frequency_range=optics_cfg["frequency_range"],
        depth_bins_m=optics_cfg["depth_bins_m"],
        distance_phase_plate_lens=optics_cfg["distance_phase_plate_lens"],
        distance_lens_cmos=optics_cfg["distance_lens_cmos"],
        noise_sigma=optics_cfg["noise_sigma"],
    )


def build_unet(config: dict) -> UNet:
    model_cfg = config["model"]
    architecture = model_cfg["architecture"]
    kwargs = {
        "num_conv": model_cfg["num_conv"],
        "num_channels": model_cfg["num_channels"],
        "in_channels": model_cfg["in_channels"],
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
