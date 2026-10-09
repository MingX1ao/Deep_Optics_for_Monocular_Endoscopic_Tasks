#!/usr/bin/env python3
"""Export every evaluated ablation sample as separate RGB and depth PNGs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from tqdm import tqdm
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARM_NAMES = ("with_phase_plate", "without_phase_plate")
COMMON_IMAGE_KINDS = ("baseline", "rgb", "gt_depth")
INVALID_COLOR_POSITION = 0.08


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
    parser.add_argument(
        "--vmin-m",
        type=float,
        help="Override the automatic shared color range minimum (the 1st depth percentile, in metres).",
    )
    parser.add_argument(
        "--vmax-m",
        type=float,
        help="Override the automatic shared color range maximum (the 99th depth percentile, in metres).",
    )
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


def depth_image(
    depth: np.ndarray,
    valid_mask: np.ndarray | None,
    cmap,
    vmin: float,
    vmax: float,
) -> Image.Image:
    valid = np.isfinite(depth) & (depth > 0)
    if valid_mask is not None:
        valid &= valid_mask
    # One fixed scale across both arms and all samples; no per-image normalization.
    # magma(0) is almost black. Use a small but visible purple value for invalid
    # pixels, so missing values cannot look like isolated black holes in far regions.
    invalid_depth = vmin + INVALID_COLOR_POSITION * (vmax - vmin)
    safe_depth = np.where(valid, depth, invalid_depth)
    normalized = (safe_depth - vmin) / (vmax - vmin)
    colors = cmap(np.clip(normalized, 0.0, 1.0), bytes=True)[..., :3].copy()
    return Image.fromarray(colors)


def load_sample_depths(sample: Sample, scale: float, max_valid: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, Image.Image, np.ndarray]:
    gt = load_depth(sample.gt) * scale
    baseline = load_depth(sample.baseline)  # Saved predictions are already in meters.
    with Image.open(sample.rgb) as source:
        rgb = source.convert("RGB")
    fine_tuned = load_depth(sample.fine_tuned)
    expected_shape = (rgb.height, rgb.width)
    for name, depth in (("GT", gt), ("baseline", baseline), ("fine-tuned", fine_tuned)):
        if depth.shape != expected_shape:
            raise ValueError(f"{sample.stem}: {name} shape {depth.shape} differs from RGB {expected_shape}")
    valid_gt = np.isfinite(gt) & (gt > 0) & (gt < max_valid)
    return gt, baseline, fine_tuned, rgb, valid_gt


def export_common_sample(
    sample: Sample,
    output: Path,
    scale: float,
    max_valid: float,
    cmap,
    vmin: float,
    vmax: float,
) -> None:
    gt, baseline, _, rgb, valid_gt = load_sample_depths(sample, scale, max_valid)
    filename = f"{sample.stem}.png"
    rgb.save(output / "rgb" / filename)
    depth_image(gt, valid_gt, cmap, vmin, vmax).save(output / "gt_depth" / filename)
    depth_image(baseline, None, cmap, vmin, vmax).save(output / "baseline" / filename)


def export_fine_tuned_sample(
    sample: Sample,
    output: Path,
    scale: float,
    max_valid: float,
    cmap,
    vmin: float,
    vmax: float,
) -> None:
    _, _, fine_tuned, _, _ = load_sample_depths(sample, scale, max_valid)
    depth_image(fine_tuned, None, cmap, vmin, vmax).save(output / f"{sample.stem}.png")


def iter_depth_values(
    samples_by_arm: dict[str, dict[int, list[Sample]]], scale: float, max_valid: float,
):
    """Yield valid depth pixels without retaining all test images in memory."""
    for epoch_samples in samples_by_arm.values():
        for samples in epoch_samples.values():
            for sample in samples:
                gt = load_depth(sample.gt) * scale
                valid_gt = np.isfinite(gt) & (gt > 0) & (gt < max_valid)
                for depth, mask in (
                    (gt, valid_gt),
                    (load_depth(sample.baseline), None),
                    (load_depth(sample.fine_tuned), None),
                ):
                    valid = np.isfinite(depth) & (depth > 0)
                    if mask is not None:
                        valid &= mask
                    if np.any(valid):
                        yield depth[valid]


def color_range(
    samples_by_arm: dict[str, dict[int, list[Sample]]],
    scale: float,
    max_valid: float,
    vmin_override: float | None,
    vmax_override: float | None,
) -> tuple[float, float, tuple[float, float]]:
    """Return one colour range shared by every arm, epoch, and exported image."""
    # Exact percentile calculation is inexpensive for small runs.  For a full
    # test set, use a streaming histogram so loading all epochs does not require
    # hundreds of megabytes of temporary RAM.
    exact_limit = 20_000_000
    chunks = []
    total = 0
    minimum = math.inf
    maximum = -math.inf
    for chunk in iter_depth_values(samples_by_arm, scale, max_valid):
        total += chunk.size
        minimum = min(minimum, float(chunk.min()))
        maximum = max(maximum, float(chunk.max()))
        if total <= exact_limit:
            chunks.append(chunk)
    if total == 0:
        raise ValueError("No valid depth values found for automatic colour percentiles")
    if total <= exact_limit:
        all_values = np.concatenate(chunks)
        percentiles = tuple(float(value) for value in np.percentile(all_values, (1, 99)))
    elif minimum == maximum:
        percentiles = (minimum, maximum)
    else:
        bins = 65_536
        counts = np.zeros(bins, dtype=np.int64)
        for chunk in iter_depth_values(samples_by_arm, scale, max_valid):
            counts += np.histogram(chunk, bins=bins, range=(minimum, maximum))[0]
        edges = np.linspace(minimum, maximum, bins + 1)
        cumulative = np.cumsum(counts)

        def histogram_percentile(percentile: float) -> float:
            target = percentile / 100.0 * (total - 1)
            index = int(np.searchsorted(cumulative, target, side="right"))
            index = min(index, bins - 1)
            previous = int(cumulative[index - 1]) if index else 0
            count = int(counts[index])
            if count == 0:
                return float(edges[index])
            fraction = (target - previous) / count
            return float(edges[index] + fraction * (edges[index + 1] - edges[index]))

        percentiles = (histogram_percentile(1), histogram_percentile(99))
    vmin = percentiles[0] if vmin_override is None else float(vmin_override)
    vmax = percentiles[1] if vmax_override is None else float(vmax_override)
    if not all(np.isfinite(value) for value in (*percentiles, vmin, vmax)):
        raise ValueError("Depth colour range must be finite")
    if vmax <= vmin:
        if vmin_override is not None or vmax_override is not None:
            raise ValueError("--vmax-m must exceed --vmin-m")
        # A constant-depth test set has identical percentiles.  Give it a tiny
        # useful interval while retaining the percentile value as its centre.
        centre = (vmin + vmax) / 2.0
        delta = max(abs(centre) * 1.0e-6, 1.0e-6)
        vmin, vmax = centre - delta, centre + delta
    return vmin, vmax, percentiles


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
    if not all(np.isfinite(value) for value in (scale, max_valid)):
        raise ValueError("Depth scale and valid depth limit must be finite")
    if args.vmin_m is not None and not np.isfinite(args.vmin_m):
        raise ValueError("--vmin-m must be finite")
    if args.vmax_m is not None and not np.isfinite(args.vmax_m):
        raise ValueError("--vmax-m must be finite")
    if scale <= 0 or max_valid <= 0:
        raise ValueError("Depth scale and valid depth limit must be positive")
    cmap = matplotlib.colormaps[args.cmap]
    samples_by_arm = {label: collect_epoch_samples(run_dir, dataset_root, config, label) for label in ARM_NAMES}
    vmin, vmax, percentiles = color_range(samples_by_arm, scale, max_valid, args.vmin_m, args.vmax_m)
    output = args.output.resolve() if args.output is not None else run_dir / "visualizations"

    print(
        f"Depth colors: {args.cmap}, {vmin:g}–{vmax:g} m "
        f"(global 1st–99th percentiles: {percentiles[0]:g}–{percentiles[1]:g} m); "
        "invalid pixels use the low-end colour."
    )
    for label, epoch_samples in samples_by_arm.items():
        common_output = output / label
        for kind in COMMON_IMAGE_KINDS:
            (common_output / kind).mkdir(parents=True, exist_ok=True)
        reference_samples = next(iter(epoch_samples.values()))
        for sample in tqdm(reference_samples, desc=f"{label} common", unit="sample"):
            export_common_sample(sample, common_output, scale, max_valid, cmap, vmin, vmax)
        print(f"{label}: exported {len(reference_samples)} shared RGB/GT/baseline PNG sets")
        for epoch, samples in epoch_samples.items():
            epoch_output = common_output / "fine_tuned" / f"epoch_{epoch:03d}"
            epoch_output.mkdir(parents=True, exist_ok=True)
            for sample in tqdm(samples, desc=f"{label} epoch {epoch}", unit="sample"):
                export_fine_tuned_sample(sample, epoch_output, scale, max_valid, cmap, vmin, vmax)
            print(f"{label} epoch {epoch}: exported {len(samples)} fine-tuned PNGs to {epoch_output}")
    print(f"Visualization complete: {output}")


if __name__ == "__main__":
    main()
