import argparse
import copy
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from deepoptics.optics.math_utils import psf_to_otf
from deepoptics.training.runtime import build_optical_system, load_config_for_checkpoint, resolve_checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize phase plate height and PSF/OTF from an optics config.")
    parser.add_argument("--config", type=Path, help="Path to YAML config. Optional when --checkpoint is a run directory with config.yaml.")
    parser.add_argument("--checkpoint", type=Path, help="Path to best.pt/latest.pt, a run directory, or a legacy checkpoint.")
    parser.add_argument("--checkpoint-name", default="best.pt", help="Checkpoint filename to use when --checkpoint is a run directory.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", help="Optional output directory name under --output.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--depths-m",
        nargs="+",
        type=float,
        help="PSF depths in meters. Overrides optics.depth_bins_m from the config.",
    )
    parser.add_argument("--psf-crop-radius", type=int, default=15, help="Half-width of the displayed PSF crop.")
    parser.add_argument("--surface-stride", type=int, default=1, help="Pixel stride used to render the 3D surface.")
    parser.add_argument("--z-scale", type=float, default=2.5e6, help="Visual Z-axis scale for the 3D height map.")
    parser.add_argument("--show-3d", action="store_true", help="Open the interactive PyVista window after saving it.")
    args = parser.parse_args()

    config = copy.deepcopy(load_config_for_checkpoint(args.config, args.checkpoint))
    if args.depths_m is not None:
        if any(depth <= 0 for depth in args.depths_m):
            parser.error("--depths-m values must all be positive")
        config["optics"]["depth_bins_m"] = args.depths_m
    if args.psf_crop_radius <= 0:
        parser.error("--psf-crop-radius must be positive")
    if args.surface_stride <= 0:
        parser.error("--surface-stride must be positive")
    device = torch.device(args.device)
    optical = build_optical_system(config).to(device)
    if args.checkpoint is not None:
        load_optical_checkpoint(optical, args.checkpoint, args.checkpoint_name, device)
    optical.eval()
    run_id = args.run_id or infer_run_id(args.checkpoint)
    output_dir = args.output / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        height_map = optical.optical_plate.height_map().detach().cpu().numpy()
        psfs, _ = optical.compute_psf_and_reg(device)

    save_height_map(height_map, output_dir / "phase_plate_height.png")
    save_height_surface(
        height_map,
        output_dir / "phase_plate_height_3d.png",
        args.surface_stride,
        args.z_scale,
        args.show_3d,
    )
    save_phase_map(
        height_map,
        optical.wavelengths,
        optical.phase_plate_refractive_indices,
        output_dir / "phase_plate_phase.png",
    )
    save_psf_grid(
        psfs.detach().cpu(),
        optical.depth_bins_m,
        optical.wavelengths,
        output_dir / "psf_grid.png",
        args.psf_crop_radius,
    )
    save_otf_grid(psfs.detach().cpu(), optical.depth_bins_m, optical.wavelengths, output_dir / "otf_grid.png")
    print(f"Saved optical visualizations to {output_dir}")


def infer_run_id(checkpoint: Path | None) -> str:
    if checkpoint is None:
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    if checkpoint.is_dir():
        return checkpoint.name
    if checkpoint.stem in {"best", "latest"}:
        return checkpoint.parent.name
    return checkpoint.stem


def load_optical_checkpoint(optical, checkpoint: Path, checkpoint_name: str, device: torch.device) -> None:
    path = resolve_checkpoint_path(checkpoint, checkpoint_name)
    state = torch.load(path, map_location=device)
    if "optical_plate" in state:
        optical.optical_plate.load_state_dict(state["optical_plate"])
        return

    state_dict = state.get("model", state.get("state_dict", state))
    if any(key.startswith("optical.") for key in state_dict):
        optical_state = {
            key.removeprefix("optical."): value
            for key, value in state_dict.items()
            if key.startswith("optical.")
        }
        optical.load_state_dict(optical_state, strict=False)
        return

    optical.load_state_dict(state_dict, strict=False)


def save_height_map(height_map: np.ndarray, output: Path) -> None:
    crop_size = 400
    height, width = height_map.shape
    if height < crop_size or width < crop_size:
        raise ValueError(f"Height map shape {height_map.shape} is smaller than the {crop_size}-pixel crop")
    y_start = (height - crop_size) // 2
    x_start = (width - crop_size) // 2
    y_end = y_start + crop_size
    x_end = x_start + crop_size
    height_um = height_map[y_start:y_end, x_start:x_end] * 1.0e6
    fig, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(
        height_um,
        cmap="viridis",
        extent=(x_start, x_end, y_end, y_start),
    )
    axis.set_title("Height Map", fontsize=24)
    axis.tick_params(axis="both", labelsize=24)
    colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Height (meters)", fontsize=24)
    colorbar.ax.yaxis.get_offset_text().set_fontsize(24)
    colorbar.ax.tick_params(labelsize=24)
    fig.subplots_adjust(left=0.20, right=0.80, top=0.88, bottom=0.12)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def save_height_surface(
    height_map: np.ndarray,
    output: Path,
    stride: int,
    z_scale: float,
    show: bool,
) -> None:
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError("PyVista is required for the 3D height map. Install it with `pip install pyvista`.") from exc

    sampled = height_map[::stride, ::stride]
    height, width = sampled.shape
    plane = pv.Plane(
        center=(width * stride / 2, height * stride / 2, 0),
        i_size=width * stride,
        j_size=height * stride,
        i_resolution=width - 1,
        j_resolution=height - 1,
    )
    plane.point_data["height_m"] = sampled.flatten(order="F")
    surface = plane.warp_by_scalar("height_m", factor=1)

    plotter = pv.Plotter(off_screen=not show, window_size=(1200, 900))
    plotter.add_mesh(
        surface,
        scalars="height_m",
        cmap="coolwarm",
        smooth_shading=True,
        scalar_bar_args={"title": "Height (meters)"},
    )
    plotter.set_scale(zscale=z_scale)
    plotter.add_axes(xlabel="x (pixels)", ylabel="y (pixels)", zlabel="height (m)")
    plotter.add_text("Phase Plate Height - 3D Surface", font_size=14, position="upper_edge")
    plotter.view_isometric()
    plotter.show(screenshot=str(output), auto_close=True)


def save_phase_map(height_map: np.ndarray, wavelengths, refractive_indices, output: Path) -> None:
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    refractive_indices = np.asarray(refractive_indices, dtype=np.float64)
    phase = 2.0 * np.pi * (refractive_indices[:, None, None] - 1.0) * height_map[None, :, :] / wavelengths[:, None, None]
    wrapped_phase = np.angle(np.exp(1j * phase))

    channels = len(wavelengths)
    fig, axes = plt.subplots(1, channels, figsize=(5 * channels, 4.5), squeeze=False)
    for channel, axis in enumerate(axes[0]):
        image = axis.imshow(wrapped_phase[channel], cmap="twilight", vmin=-np.pi, vmax=np.pi)
        wavelength_nm = wavelengths[channel] * 1.0e9
        axis.set_title(f"{wavelength_nm:.0f} nm")
        axis.set_xlabel("x pixel")
        axis.set_ylabel("y pixel")
        colorbar = fig.colorbar(image, ax=axis)
        colorbar.set_label("phase (rad)")
    fig.suptitle("Wrapped Phase Modulation")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def save_psf_grid(psfs: torch.Tensor, depths_m, wavelengths, output: Path, crop_radius: int) -> None:
    depths, channels, height, width = psfs.shape
    fig, axes = plt.subplots(
        channels,
        depths,
        figsize=(3 * depths, 9),
        constrained_layout=True,
        squeeze=False,
    )
    cy, cx = height // 2, width // 2
    radius = min(crop_radius, cy, cx)
    channel_labels = ("R", "G", "B")
    for depth in range(depths):
        for channel in range(channels):
            axis = axes[channel, depth]
            axis.imshow(
                psfs[depth, channel, cy - radius : cy + radius, cx - radius : cx + radius],
                cmap="gray",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            if depth == 0:
                label = channel_labels[channel] if channel < len(channel_labels) else str(channel)
                axis.set_ylabel(label, rotation=0, labelpad=20, fontsize=18, va="center")
            if channel == 0:
                axis.set_title(f"{float(depths_m[depth])} m", fontsize=18)
    fig.suptitle("PSFs: PRETRAIN", fontsize=18)
    fig.text(0.99, 0.99, f"Crop Size: {radius} pixels", fontsize=18, ha="right", va="top")
    fig.savefig(output, dpi=200)
    plt.close(fig)


def save_otf_grid(psfs: torch.Tensor, depths_m, wavelengths, output: Path) -> None:
    depths, channels, _, _ = psfs.shape
    fig, axes = plt.subplots(channels, depths, figsize=(3 * depths, 3 * channels), squeeze=False)
    for depth in range(depths):
        otf = psf_to_otf(psfs[depth]).abs()
        for channel in range(channels):
            axes[channel, depth].imshow(torch.fft.fftshift(torch.log1p(otf[channel])).numpy(), cmap="magma")
            axes[channel, depth].set_xticks([])
            axes[channel, depth].set_yticks([])
            if depth == 0:
                axes[channel, depth].set_ylabel(f"{float(wavelengths[channel]) * 1e9:.0f} nm", fontsize=12)
            if channel == 0:
                axes[channel, depth].set_title(f"{float(depths_m[depth]):.3f} m", fontsize=13)
    fig.suptitle("Log OTF Magnitude by Depth and Wavelength", fontsize=16)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
