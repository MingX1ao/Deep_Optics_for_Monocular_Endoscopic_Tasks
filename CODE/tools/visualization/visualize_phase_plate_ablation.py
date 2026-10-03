#!/usr/bin/env python3
"""Export every evaluated ablation sample as separate RGB and depth PNGs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from tqdm import tqdm
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARM_NAMES = ("with_phase_plate", "without_phase_plate")
IMAGE_KINDS = ("rgb", "gt_depth", "baseline_depth", "fine_tuned_depth")


@dataclass(frozen=True)
class Sample:
    stem: str
    rgb: Path
    gt: Path
    baseline: Path
    fine_tuned: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Ablation run containing config.yaml and both arms.")
    parser.add_argument("--output", type=Path, help="Output root; defaults to <run-dir>/visualizations.")
    parser.add_argument("--dataset-root", type=Path, help="Override the dataset root saved in config.yaml.")
    parser.add_argument("--cmap", default="magma", help="Matplotlib colormap shared by all depth PNGs.")
    parser.add_argument("--vmin-m", type=float, default=0.0, help="Shared depth color range minimum in meters.")
    parser.add_argument("--vmax-m", type=float, help="Shared depth color range maximum; defaults to data.max_valid_depth_m.")
    return parser.parse_args()


def metric_sample_ids(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "sample_id" not in reader.fieldnames:
            raise ValueError(f"Missing sample_id column: {path}")
        sample_ids = [row["sample_id"] for row in reader if row["sample_id"] != "mean"]
    if not sample_ids or any(not sample_id for sample_id in sample_ids):
        raise ValueError(f"Empty or invalid test sample list: {path}")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"Duplicate test sample IDs: {path}")
    return sample_ids


def collect_samples(
    run_dir: Path, dataset_root: Path, config: dict, label: str, epoch: int | None = None,
) -> list[Sample]:
    arm_dir = run_dir / label
    metrics_path = arm_dir / ("metrics.csv" if epoch is None else f"epoch_{epoch:03d}_metrics.csv")
    predictions_dir = arm_dir / ("predictions" if epoch is None else f"epoch_{epoch:03d}_predictions")
    sample_ids = metric_sample_ids(metrics_path)
    baseline_ids = metric_sample_ids(arm_dir / "baseline_metrics.csv")
    if set(sample_ids) != set(baseline_ids):
        raise ValueError(f"Baseline and fine-tuned test sample lists differ in {arm_dir}")

    case = config["experiments"][label]
    split = config["test_split"]
    prefix = f"{case}/{split}/"
    samples = []
    for sample_id in sample_ids:
        if not sample_id.startswith(prefix):
            raise ValueError(f"Sample {sample_id!r} does not belong to configured case/split {prefix!r}")
        stem = sample_id[len(prefix):]
        if not stem or stem in (".", "..") or Path(stem).name != stem:
            raise ValueError(f"Invalid sample filename: {sample_id!r}")
        sample = Sample(
            stem=stem,
            rgb=dataset_root / case / split / "images" / f"{stem}.png",
            gt=dataset_root / case / split / "depths" / f"{stem}.npy",
            baseline=arm_dir / "baseline_predictions" / f"{stem}_predicted_depth.npy",
            fine_tuned=predictions_dir / f"{stem}_predicted_depth.npy",
        )
        for path in (sample.rgb, sample.gt, sample.baseline, sample.fine_tuned):
            if not path.is_file():
                raise FileNotFoundError(f"Missing input for {label}/{stem}: {path}")
        samples.append(sample)
    return samples


def collect_epoch_samples(run_dir: Path, dataset_root: Path, config: dict, label: str) -> dict[int, list[Sample]]:
    arm_dir = run_dir / label
    epochs = set()
    for path in arm_dir.glob("epoch_*_predictions"):
        epoch_text = path.name[len("epoch_"):-len("_predictions")]
        if path.is_dir() and epoch_text.isdigit():
            epochs.add(int(epoch_text))
    training = config["training"]
    expected = {int(epoch) for epoch in training.get("save_epochs", []) if int(epoch) <= int(training["epochs"])}
    missing = expected - epochs
    if missing:
        raise FileNotFoundError(f"Missing saved epoch predictions in {arm_dir}: {sorted(missing)}")
    if epochs:
        return {epoch: collect_samples(run_dir, dataset_root, config, label, epoch) for epoch in sorted(epochs)}
    # Older runs only saved the final epoch's predictions; keep their true epoch number.
    final_epoch = int(training["epochs"])
    print(f"{label}: no epoch snapshots; exporting saved final predictions as epoch_{final_epoch:03d}.")
    return {final_epoch: collect_samples(run_dir, dataset_root, config, label)}


def load_depth(path: Path) -> np.ndarray:
    depth = np.load(path, allow_pickle=False).astype(np.float32)
    if depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    elif depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth map, got {depth.shape}: {path}")
    return depth


def depth_image(depth: np.ndarray, valid_gt: np.ndarray, cmap, vmin: float, vmax: float) -> Image.Image:
    valid = valid_gt & np.isfinite(depth) & (depth > 0)
    # One fixed scale across both arms and all samples; no per-image normalization.
    normalized = (np.where(valid, depth, vmin) - vmin) / (vmax - vmin)
    colors = cmap(np.clip(normalized, 0.0, 1.0), bytes=True)[..., :3].copy()
    colors[~valid] = 0
    return Image.fromarray(colors)


def export_sample(sample: Sample, output: Path, scale: float, max_valid: float, cmap, vmin: float, vmax: float) -> None:
    gt = load_depth(sample.gt) * scale
    baseline = load_depth(sample.baseline)  # Saved predictions are already in meters.
    fine_tuned = load_depth(sample.fine_tuned)
    with Image.open(sample.rgb) as source:
        rgb = source.convert("RGB")
    expected_shape = (rgb.height, rgb.width)
    for name, depth in (("GT", gt), ("baseline", baseline), ("fine-tuned", fine_tuned)):
        if depth.shape != expected_shape:
            raise ValueError(f"{sample.stem}: {name} shape {depth.shape} differs from RGB {expected_shape}")
    valid_gt = np.isfinite(gt) & (gt > 0) & (gt < max_valid)
    filename = f"{sample.stem}.png"
    rgb.save(output / "rgb" / filename)
    for kind, depth in (("gt_depth", gt), ("baseline_depth", baseline), ("fine_tuned_depth", fine_tuned)):
        depth_image(depth, valid_gt, cmap, vmin, vmax).save(output / kind / filename)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    with (run_dir / "config.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data = config["data"]
    if args.dataset_root is not None:
        dataset_root = args.dataset_root.resolve()
    else:
        dataset_root = Path(data["dataset_root"])
        if not dataset_root.is_absolute():
            dataset_root = PROJECT_ROOT / dataset_root
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}; use --dataset-root to override it")

    max_valid = float(data["max_valid_depth_m"])
    scale = float(data.get("depth_unit_scale", 1.0))
    vmax = args.vmax_m if args.vmax_m is not None else max_valid
    if not all(np.isfinite(value) for value in (args.vmin_m, vmax, scale, max_valid)):
        raise ValueError("Depth scale, valid depth limit, and color range must be finite")
    if scale <= 0 or max_valid <= 0 or vmax <= args.vmin_m:
        raise ValueError("Depth scale and valid depth limit must be positive; --vmax-m must exceed --vmin-m")
    cmap = matplotlib.colormaps[args.cmap]
    samples_by_arm = {label: collect_epoch_samples(run_dir, dataset_root, config, label) for label in ARM_NAMES}
    output = args.output.resolve() if args.output is not None else run_dir / "visualizations"

    print(f"Depth colors: {args.cmap}, {args.vmin_m:g}–{vmax:g} m; invalid GT pixels are black in all depth PNGs.")
    for label, epoch_samples in samples_by_arm.items():
        for epoch, samples in epoch_samples.items():
            epoch_output = output / label / f"epoch_{epoch:03d}"
            for kind in IMAGE_KINDS:
                (epoch_output / kind).mkdir(parents=True, exist_ok=True)
            for sample in tqdm(samples, desc=f"{label} epoch {epoch}", unit="sample"):
                export_sample(sample, epoch_output, scale, max_valid, cmap, args.vmin_m, vmax)
            print(f"{label} epoch {epoch}: exported {len(samples)} samples × 4 PNGs to {epoch_output}")
    print(f"Visualization complete: {output}")


if __name__ == "__main__":
    main()
