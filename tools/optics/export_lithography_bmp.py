import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from deepoptics.training.runtime import build_optical_system, load_config_for_checkpoint, load_phase_plate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained phase plate height map as an 8-bit lithography BMP.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to a run directory or best.pt/latest.pt checkpoint.")
    parser.add_argument("--checkpoint-name", default="best.pt", help="Checkpoint filename to use when --checkpoint is a run directory.")
    parser.add_argument("--config", type=Path, help="Optional config path. Required only when checkpoint has no adjacent config.yaml.")
    parser.add_argument("--output", required=True, type=Path, help="Output root directory. A run_id subdirectory is created automatically.")
    parser.add_argument("--unit-size-um", required=True, type=float, help="Lithography machine minimum lateral length unit in micrometers.")
    parser.add_argument("--resample-mode", choices=["nearest", "bilinear"], default="nearest")
    parser.add_argument("--normalize-range", choices=["original", "export"], default="original")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config_for_checkpoint(args.config, args.checkpoint)
    unit_size_m = args.unit_size_um * 1.0e-6
    device = torch.device(args.device)
    optical = build_optical_system(config).to(device)
    checkpoint_path = load_phase_plate_checkpoint(optical.optical_plate, args.checkpoint, device, args.checkpoint_name)

    with torch.no_grad():
        height_map = optical.optical_plate.height_map().detach().cpu().numpy().astype(np.float32)

    run_id = infer_run_id(args.checkpoint)
    output_dir = args.output / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    bmp_path = output_dir / "height_map.bmp"
    params_path = output_dir / "params.txt"
    stats = save_lithography_bmp(
        height_map,
        bmp_path,
        optical_pixel_size_m=float(config["optics"]["optical_pixel_size"]),
        unit_size_m=unit_size_m,
        resample_mode=args.resample_mode,
        normalize_range=args.normalize_range,
    )
    save_export_params(params_path, config, checkpoint_path, run_id, args.unit_size_um, args.resample_mode, args.normalize_range, stats)

    print(f"run_id: {run_id}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"bmp: {bmp_path}")
    print(f"params: {params_path}")
    print(f"input_shape: {stats['input_shape']}")
    print(f"export_shape: {stats['export_shape']}")
    print(f"source_pixel_size_um: {stats['optical_pixel_size_m'] * 1.0e6}")
    print(f"lithography_unit_size_um: {args.unit_size_um}")
    print(f"resample_mode: {args.resample_mode}")
    print(f"normalize_range: {args.normalize_range}")
    print(f"input_physical_size_um: {tuple(value * 1.0e6 for value in stats['input_physical_size_m'])}")
    print(f"export_physical_size_um: {tuple(value * 1.0e6 for value in stats['export_physical_size_m'])}")
    print(f"original_height_min_m: {stats['original_height_min_m']}")
    print(f"original_height_max_m: {stats['original_height_max_m']}")
    print(f"export_height_min_m: {stats['export_height_min_m']}")
    print(f"export_height_max_m: {stats['export_height_max_m']}")
    print(f"bmp_height_max_after_offset_m: {stats['bmp_height_max_after_offset_m']}")


def save_lithography_bmp(
    height_map: np.ndarray,
    output_path: Path,
    optical_pixel_size_m: float,
    unit_size_m: float,
    resample_mode: str,
    normalize_range: str,
) -> dict:
    if height_map.ndim != 2:
        raise ValueError(f"Expected a 2D height map, got shape {height_map.shape}")
    if not np.isfinite(height_map).all():
        raise ValueError("Height map contains NaN or Inf")
    if optical_pixel_size_m <= 0:
        raise ValueError(f"optical_pixel_size must be positive, got {optical_pixel_size_m}")
    if unit_size_m <= 0:
        raise ValueError(f"--unit-size-um must be positive, got {unit_size_m * 1.0e6}")

    original_min = float(height_map.min())
    original_max = float(height_map.max())
    export_map = resample_height_map(height_map, optical_pixel_size_m, unit_size_m, resample_mode)
    export_min = float(export_map.min())
    export_max = float(export_map.max())
    if normalize_range == "original":
        encoding_min = original_min
        encoding_max = original_max
    elif normalize_range == "export":
        encoding_min = export_min
        encoding_max = export_max
    else:
        raise ValueError(f"Unsupported normalize range: {normalize_range}")

    shifted = export_map - encoding_min
    max_after = float(encoding_max - encoding_min)

    if max_after == 0.0:
        bmp_array = np.zeros_like(shifted, dtype=np.uint8)
    else:
        bmp_array = np.clip(shifted / max_after * 255.0, 0.0, 255.0).astype(np.uint8)

    Image.fromarray(bmp_array).save(output_path)
    return {
        "input_shape": tuple(height_map.shape),
        "export_shape": tuple(export_map.shape),
        "optical_pixel_size_m": optical_pixel_size_m,
        "unit_size_m": unit_size_m,
        "resample_mode": resample_mode,
        "normalize_range": normalize_range,
        "input_physical_size_m": tuple(dimension * optical_pixel_size_m for dimension in height_map.shape),
        "export_physical_size_m": tuple(dimension * unit_size_m for dimension in export_map.shape),
        "original_height_min_m": original_min,
        "original_height_max_m": original_max,
        "original_height_peak_to_valley_m": original_max - original_min,
        "export_height_min_m": export_min,
        "export_height_max_m": export_max,
        "export_height_peak_to_valley_m": export_max - export_min,
        "bmp_height_offset_m": encoding_min,
        "bmp_height_max_after_offset_m": max_after,
    }


def resample_height_map(
    height_map: np.ndarray,
    optical_pixel_size_m: float,
    unit_size_m: float,
    resample_mode: str,
) -> np.ndarray:
    input_height, input_width = height_map.shape
    target_height = max(1, int(round(input_height * optical_pixel_size_m / unit_size_m)))
    target_width = max(1, int(round(input_width * optical_pixel_size_m / unit_size_m)))
    if target_height == input_height and target_width == input_width:
        return height_map

    tensor = torch.from_numpy(height_map).view(1, 1, input_height, input_width)
    if resample_mode == "nearest":
        resampled = F.interpolate(tensor, size=(target_height, target_width), mode="nearest")
    elif resample_mode == "bilinear":
        resampled = F.interpolate(tensor, size=(target_height, target_width), mode="bilinear", align_corners=False)
    else:
        raise ValueError(f"Unsupported resample mode: {resample_mode}")
    return resampled.squeeze(0).squeeze(0).numpy().astype(np.float32)


def infer_run_id(checkpoint: Path) -> str:
    if checkpoint.is_dir():
        return checkpoint.name
    if checkpoint.stem in {"best", "latest"}:
        return checkpoint.parent.name
    return checkpoint.stem


def save_export_params(
    output_path: Path,
    config: dict,
    checkpoint_path: Path,
    run_id: str,
    unit_size_um: float,
    resample_mode: str,
    normalize_range: str,
    stats: dict,
) -> None:
    optics_cfg = config["optics"]
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("Lithography BMP Export Parameters\n")
        handle.write("=================================\n\n")
        handle.write(f"run_id: {run_id}\n")
        handle.write(f"checkpoint: {checkpoint_path}\n")
        handle.write("output_bmp: height_map.bmp\n")
        handle.write(f"resample_mode: {resample_mode}\n")
        handle.write(f"normalize_range: {normalize_range}\n")
        handle.write(f"input_shape: {stats['input_shape']}\n")
        handle.write(f"export_shape: {stats['export_shape']}\n\n")

        handle.write("Sampling\n")
        handle.write("--------\n")
        handle.write(f"source_pixel_size_m: {stats['optical_pixel_size_m']}\n")
        handle.write(f"source_pixel_size_um: {stats['optical_pixel_size_m'] * 1.0e6}\n")
        handle.write(f"lithography_unit_size_m: {stats['unit_size_m']}\n")
        handle.write(f"lithography_unit_size_um: {unit_size_um}\n")
        handle.write(f"input_physical_size_m: {stats['input_physical_size_m']}\n")
        handle.write(f"input_physical_size_um: {tuple(value * 1.0e6 for value in stats['input_physical_size_m'])}\n")
        handle.write(f"export_physical_size_m: {stats['export_physical_size_m']}\n")
        handle.write(f"export_physical_size_um: {tuple(value * 1.0e6 for value in stats['export_physical_size_m'])}\n\n")

        handle.write("Original Height Map\n")
        handle.write("-------------------\n")
        handle.write("These values are from optical.optical_plate.height_map() before resampling.\n")
        handle.write(f"height_min_m: {stats['original_height_min_m']}\n")
        handle.write(f"height_max_m: {stats['original_height_max_m']}\n")
        handle.write(f"height_peak_to_valley_m: {stats['original_height_peak_to_valley_m']}\n")
        handle.write(f"height_min_um: {stats['original_height_min_m'] * 1.0e6}\n")
        handle.write(f"height_max_um: {stats['original_height_max_m'] * 1.0e6}\n")
        handle.write(f"height_peak_to_valley_um: {stats['original_height_peak_to_valley_m'] * 1.0e6}\n\n")

        handle.write("Resampled Export Height Map\n")
        handle.write("---------------------------\n")
        handle.write("These values are after resampling to the lithography unit size, before BMP offset/normalization.\n")
        handle.write(f"height_min_m: {stats['export_height_min_m']}\n")
        handle.write(f"height_max_m: {stats['export_height_max_m']}\n")
        handle.write(f"height_peak_to_valley_m: {stats['export_height_peak_to_valley_m']}\n")
        handle.write(f"height_min_um: {stats['export_height_min_m'] * 1.0e6}\n")
        handle.write(f"height_max_um: {stats['export_height_max_m'] * 1.0e6}\n")
        handle.write(f"height_peak_to_valley_um: {stats['export_height_peak_to_valley_m'] * 1.0e6}\n\n")

        handle.write("BMP Encoding\n")
        handle.write("------------\n")
        handle.write("type: uint8 grayscale\n")
        handle.write(f"normalize_range: {normalize_range}\n")
        handle.write("encoding_source_image: resampled export height map\n")
        handle.write(f"height_offset_m: {stats['bmp_height_offset_m']}\n")
        handle.write("gray_0_height_after_offset_m: 0.0\n")
        handle.write(f"gray_255_height_after_offset_m: {stats['bmp_height_max_after_offset_m']}\n")
        handle.write(f"height_offset_um: {stats['bmp_height_offset_m'] * 1.0e6}\n")
        handle.write("gray_0_height_after_offset_um: 0.0\n")
        handle.write(f"gray_255_height_after_offset_um: {stats['bmp_height_max_after_offset_m'] * 1.0e6}\n\n")

        handle.write("Optics\n")
        handle.write("------\n")
        for key in (
            "wave_resolution",
            "optical_pixel_size",
            "sensor_pixel_size",
            "wavelengths",
            "phase_plate_refractive_indices",
            "frequency_range",
            "focal_length",
            "aperture_size",
            "distance_phase_plate_lens",
            "distance_lens_cmos",
        ):
            handle.write(f"{key}: {optics_cfg[key]}\n")


if __name__ == "__main__":
    main()
