import argparse
from pathlib import Path

import numpy as np
import torch

from deepoptics.training.runtime import build_optical_system, load_config_for_checkpoint, load_phase_plate_checkpoint


UNIT_FACTORS = {
    "m": 1.0,
    "mm": 1.0e3,
    "um": 1.0e6,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained phase plate run as a solid binary STL.")
    parser.add_argument("--run-id", required=True, help="Saved run id, or a direct path to a saved run directory.")
    parser.add_argument("--runs-root", type=Path, default=Path("outputs"), help="Root containing run directories.")
    parser.add_argument("--run-dir", type=Path, help="Explicit run directory. Use this if the run id exists under multiple roots.")
    parser.add_argument("--checkpoint-name", default="best.pt", help="Checkpoint filename inside the run directory.")
    parser.add_argument("--output", type=Path, default=Path("outputs/stl"), help="Output root directory.")
    parser.add_argument("--base-thickness-um", type=float, default=0.6, help="Solid base thickness below the phase relief.")
    parser.add_argument("--stl-unit", choices=sorted(UNIT_FACTORS), default="um", help="Coordinate unit written into the unitless STL.")
    parser.add_argument("--crop-size", type=int, help="Optional centered square crop size in height-map pixels.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run_id, args.runs_root, args.run_dir)
    run_id = run_dir.name
    config = load_config_for_checkpoint(None, run_dir)
    device = torch.device(args.device)
    optical = build_optical_system(config).to(device)
    checkpoint_path = load_phase_plate_checkpoint(optical.optical_plate, run_dir, device, args.checkpoint_name)

    with torch.no_grad():
        height_map_m = optical.optical_plate.height_map().detach().cpu().numpy().astype(np.float32)
    original_shape = tuple(height_map_m.shape)
    height_map_m = center_crop(height_map_m, args.crop_size) if args.crop_size is not None else height_map_m

    output_dir = args.output / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    stl_path = output_dir / "phase_plate.stl"
    params_path = output_dir / "params.txt"
    stats = export_height_map_stl(
        height_map_m=height_map_m,
        output_path=stl_path,
        pixel_size_m=float(config["optics"]["optical_pixel_size"]),
        base_thickness_m=args.base_thickness_um * 1.0e-6,
        stl_unit=args.stl_unit,
        original_shape=original_shape,
        crop_size=args.crop_size,
    )
    save_params(params_path, config, run_id, run_dir, checkpoint_path, args.base_thickness_um, args.stl_unit, args.crop_size, stats)

    print(f"run_id: {run_id}")
    print(f"run_dir: {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"stl: {stl_path}")
    print(f"params: {params_path}")
    print(f"original_shape: {stats['original_shape']}")
    print(f"height_shape: {stats['height_shape']}")
    print(f"crop_size: {args.crop_size}")
    print(f"triangle_count: {stats['triangle_count']}")
    print(f"stl_unit: {args.stl_unit}")
    print(f"mesh_extent_{args.stl_unit}: {stats['mesh_extent_unit']}")
    print(f"height_peak_to_valley_um: {stats['height_peak_to_valley_m'] * 1.0e6}")


def resolve_run_dir(run_id: str, runs_root: Path, run_dir: Path | None) -> Path:
    if run_dir is not None:
        path = run_dir
        if not path.is_dir():
            raise FileNotFoundError(f"Run directory not found: {path}")
        return path

    run_path = Path(run_id)
    if run_path.is_dir():
        return run_path

    candidates = []
    direct = runs_root / run_id
    if direct.is_dir():
        candidates.append(direct)
    candidates.extend(path for path in runs_root.glob(f"*/{run_id}") if path.is_dir())
    candidates = sorted(set(candidates))

    if not candidates:
        raise FileNotFoundError(f"No run directory found for run_id={run_id} under {runs_root}")
    if len(candidates) > 1:
        options = "\n".join(f"- {candidate}" for candidate in candidates)
        raise ValueError(f"Multiple run directories found for run_id={run_id}. Use --run-dir.\n{options}")
    return candidates[0]


def export_height_map_stl(
    height_map_m: np.ndarray,
    output_path: Path,
    pixel_size_m: float,
    base_thickness_m: float,
    stl_unit: str,
    original_shape: tuple[int, int] | None = None,
    crop_size: int | None = None,
) -> dict:
    validate_height_map(height_map_m)
    if pixel_size_m <= 0:
        raise ValueError(f"pixel_size_m must be positive, got {pixel_size_m}")
    if base_thickness_m < 0:
        raise ValueError(f"base_thickness_m must be non-negative, got {base_thickness_m}")

    height, width = height_map_m.shape
    unit_factor = UNIT_FACTORS[stl_unit]
    z_min = float(height_map_m.min())
    z_max = float(height_map_m.max())
    z_top = (height_map_m - z_min + base_thickness_m).astype(np.float32) * unit_factor
    x = (np.arange(width, dtype=np.float32) * pixel_size_m * unit_factor).astype(np.float32)
    y = (np.arange(height, dtype=np.float32) * pixel_size_m * unit_factor).astype(np.float32)
    triangle_count = count_triangles(height, width)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as handle:
        write_header(handle, triangle_count)
        write_top_bottom_surfaces(handle, x, y, z_top)
        write_side_surfaces(handle, x, y, z_top)

    return {
        "original_shape": original_shape or (height, width),
        "height_shape": (height, width),
        "crop_size": crop_size,
        "triangle_count": triangle_count,
        "pixel_size_m": pixel_size_m,
        "base_thickness_m": base_thickness_m,
        "height_min_m": z_min,
        "height_max_m": z_max,
        "height_peak_to_valley_m": z_max - z_min,
        "top_z_min_m": base_thickness_m,
        "top_z_max_m": base_thickness_m + z_max - z_min,
        "mesh_extent_m": ((width - 1) * pixel_size_m, (height - 1) * pixel_size_m, base_thickness_m + z_max - z_min),
        "mesh_extent_unit": (
            (width - 1) * pixel_size_m * unit_factor,
            (height - 1) * pixel_size_m * unit_factor,
            (base_thickness_m + z_max - z_min) * unit_factor,
        ),
    }


def center_crop(array: np.ndarray, size: int) -> np.ndarray:
    if size <= 0:
        raise ValueError(f"--crop-size must be positive, got {size}")
    if size < 2:
        raise ValueError(f"--crop-size must be at least 2 for STL export, got {size}")

    height, width = array.shape
    if size > height or size > width:
        raise ValueError(f"--crop-size {size} is larger than height map shape {array.shape}")

    top = (height - size) // 2
    left = (width - size) // 2
    return array[top : top + size, left : left + size]


def validate_height_map(height_map_m: np.ndarray) -> None:
    if height_map_m.ndim != 2:
        raise ValueError(f"Expected a 2D height map, got shape {height_map_m.shape}")
    if min(height_map_m.shape) < 2:
        raise ValueError(f"Height map must be at least 2x2, got shape {height_map_m.shape}")
    if not np.isfinite(height_map_m).all():
        raise ValueError("Height map contains NaN or Inf")


def count_triangles(height: int, width: int) -> int:
    top_bottom = 4 * (height - 1) * (width - 1)
    sides = 4 * ((height - 1) + (width - 1))
    return top_bottom + sides


def write_header(handle, triangle_count: int) -> None:
    header = b"DeepOptics phase plate solid STL"
    handle.write(header.ljust(80, b" "))
    handle.write(np.array([triangle_count], dtype="<u4").tobytes())


def write_top_bottom_surfaces(handle, x: np.ndarray, y: np.ndarray, z_top: np.ndarray) -> None:
    height, width = z_top.shape
    for row in range(height - 1):
        x0 = x[:-1]
        x1 = x[1:]
        y0 = np.full(width - 1, y[row], dtype=np.float32)
        y1 = np.full(width - 1, y[row + 1], dtype=np.float32)

        z00 = z_top[row, :-1]
        z10 = z_top[row, 1:]
        z01 = z_top[row + 1, :-1]
        z11 = z_top[row + 1, 1:]

        top_triangles = np.empty((2 * (width - 1), 3, 3), dtype=np.float32)
        top_triangles[0::2, 0] = stack_points(x0, y0, z00)
        top_triangles[0::2, 1] = stack_points(x1, y0, z10)
        top_triangles[0::2, 2] = stack_points(x1, y1, z11)
        top_triangles[1::2, 0] = stack_points(x0, y0, z00)
        top_triangles[1::2, 1] = stack_points(x1, y1, z11)
        top_triangles[1::2, 2] = stack_points(x0, y1, z01)
        write_triangles(handle, top_triangles)

        zeros = np.zeros(width - 1, dtype=np.float32)
        bottom_triangles = np.empty_like(top_triangles)
        bottom_triangles[0::2, 0] = stack_points(x0, y0, zeros)
        bottom_triangles[0::2, 1] = stack_points(x1, y1, zeros)
        bottom_triangles[0::2, 2] = stack_points(x1, y0, zeros)
        bottom_triangles[1::2, 0] = stack_points(x0, y0, zeros)
        bottom_triangles[1::2, 1] = stack_points(x0, y1, zeros)
        bottom_triangles[1::2, 2] = stack_points(x1, y1, zeros)
        write_triangles(handle, bottom_triangles)


def write_side_surfaces(handle, x: np.ndarray, y: np.ndarray, z_top: np.ndarray) -> None:
    write_vertical_y_side(handle, x, y[0], z_top[0], outward="negative")
    write_vertical_y_side(handle, x, y[-1], z_top[-1], outward="positive")
    write_vertical_x_side(handle, x[0], y, z_top[:, 0], outward="negative")
    write_vertical_x_side(handle, x[-1], y, z_top[:, -1], outward="positive")


def write_vertical_y_side(handle, x: np.ndarray, y_value: float, z_edge: np.ndarray, outward: str) -> None:
    x0 = x[:-1]
    x1 = x[1:]
    y0 = np.full(len(x0), y_value, dtype=np.float32)
    zeros = np.zeros(len(x0), dtype=np.float32)
    z0 = z_edge[:-1]
    z1 = z_edge[1:]

    triangles = np.empty((2 * len(x0), 3, 3), dtype=np.float32)
    if outward == "negative":
        triangles[0::2, 0] = stack_points(x0, y0, zeros)
        triangles[0::2, 1] = stack_points(x1, y0, zeros)
        triangles[0::2, 2] = stack_points(x1, y0, z1)
        triangles[1::2, 0] = stack_points(x0, y0, zeros)
        triangles[1::2, 1] = stack_points(x1, y0, z1)
        triangles[1::2, 2] = stack_points(x0, y0, z0)
    else:
        triangles[0::2, 0] = stack_points(x0, y0, zeros)
        triangles[0::2, 1] = stack_points(x1, y0, z1)
        triangles[0::2, 2] = stack_points(x1, y0, zeros)
        triangles[1::2, 0] = stack_points(x0, y0, zeros)
        triangles[1::2, 1] = stack_points(x0, y0, z0)
        triangles[1::2, 2] = stack_points(x1, y0, z1)
    write_triangles(handle, triangles)


def write_vertical_x_side(handle, x_value: float, y: np.ndarray, z_edge: np.ndarray, outward: str) -> None:
    y0 = y[:-1]
    y1 = y[1:]
    x0 = np.full(len(y0), x_value, dtype=np.float32)
    zeros = np.zeros(len(y0), dtype=np.float32)
    z0 = z_edge[:-1]
    z1 = z_edge[1:]

    triangles = np.empty((2 * len(y0), 3, 3), dtype=np.float32)
    if outward == "negative":
        triangles[0::2, 0] = stack_points(x0, y0, zeros)
        triangles[0::2, 1] = stack_points(x0, y1, z1)
        triangles[0::2, 2] = stack_points(x0, y1, zeros)
        triangles[1::2, 0] = stack_points(x0, y0, zeros)
        triangles[1::2, 1] = stack_points(x0, y0, z0)
        triangles[1::2, 2] = stack_points(x0, y1, z1)
    else:
        triangles[0::2, 0] = stack_points(x0, y0, zeros)
        triangles[0::2, 1] = stack_points(x0, y1, zeros)
        triangles[0::2, 2] = stack_points(x0, y1, z1)
        triangles[1::2, 0] = stack_points(x0, y0, zeros)
        triangles[1::2, 1] = stack_points(x0, y1, z1)
        triangles[1::2, 2] = stack_points(x0, y0, z0)
    write_triangles(handle, triangles)


def stack_points(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.stack((x, y, z), axis=-1)


def write_triangles(handle, triangles: np.ndarray) -> None:
    records = np.zeros(
        len(triangles),
        dtype=[
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute_byte_count", "<u2"),
        ],
    )
    records["normal"] = triangle_normals(triangles)
    records["vertices"] = triangles
    handle.write(records.tobytes())


def triangle_normals(triangles: np.ndarray) -> np.ndarray:
    vectors_a = triangles[:, 1] - triangles[:, 0]
    vectors_b = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(vectors_a, vectors_b)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)


def save_params(
    output_path: Path,
    config: dict,
    run_id: str,
    run_dir: Path,
    checkpoint_path: Path,
    base_thickness_um: float,
    stl_unit: str,
    crop_size: int | None,
    stats: dict,
) -> None:
    optics_cfg = config["optics"]
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("Phase Plate STL Export Parameters\n")
        handle.write("=================================\n\n")
        handle.write(f"run_id: {run_id}\n")
        handle.write(f"run_dir: {run_dir}\n")
        handle.write(f"checkpoint: {checkpoint_path}\n")
        handle.write("output_stl: phase_plate.stl\n")
        handle.write(f"stl_format: binary\n")
        handle.write(f"stl_unit: {stl_unit}\n")
        handle.write(f"original_shape: {stats['original_shape']}\n")
        handle.write(f"crop_size: {crop_size}\n")
        handle.write(f"height_shape: {stats['height_shape']}\n")
        handle.write(f"triangle_count: {stats['triangle_count']}\n\n")

        handle.write("Geometry\n")
        handle.write("--------\n")
        handle.write(f"pixel_size_m: {stats['pixel_size_m']}\n")
        handle.write(f"pixel_size_um: {stats['pixel_size_m'] * 1.0e6}\n")
        handle.write(f"base_thickness_m: {stats['base_thickness_m']}\n")
        handle.write(f"base_thickness_um: {base_thickness_um}\n")
        handle.write(f"mesh_extent_m: {stats['mesh_extent_m']}\n")
        handle.write(f"mesh_extent_{stl_unit}: {stats['mesh_extent_unit']}\n\n")

        handle.write("Original Height Map\n")
        handle.write("-------------------\n")
        handle.write("The STL top surface uses height_map - min(height_map) + base_thickness.\n")
        handle.write(f"height_min_m: {stats['height_min_m']}\n")
        handle.write(f"height_max_m: {stats['height_max_m']}\n")
        handle.write(f"height_peak_to_valley_m: {stats['height_peak_to_valley_m']}\n")
        handle.write(f"height_min_um: {stats['height_min_m'] * 1.0e6}\n")
        handle.write(f"height_max_um: {stats['height_max_m'] * 1.0e6}\n")
        handle.write(f"height_peak_to_valley_um: {stats['height_peak_to_valley_m'] * 1.0e6}\n")
        handle.write(f"top_z_min_m: {stats['top_z_min_m']}\n")
        handle.write(f"top_z_max_m: {stats['top_z_max_m']}\n")
        handle.write(f"top_z_min_um: {stats['top_z_min_m'] * 1.0e6}\n")
        handle.write(f"top_z_max_um: {stats['top_z_max_m'] * 1.0e6}\n\n")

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
