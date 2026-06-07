import argparse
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
    args = parser.parse_args()

    config = load_config_for_checkpoint(args.config, args.checkpoint)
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
    save_phase_map(
        height_map,
        optical.wavelengths,
        optical.phase_plate_refractive_indices,
        output_dir / "phase_plate_phase.png",
    )
    save_psf_grid(psfs.detach().cpu(), output_dir / "psf_grid.png")
    save_otf_grid(psfs.detach().cpu(), output_dir / "otf_grid.png")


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
    height_um = height_map * 1.0e6
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(height_um, cmap="viridis")
    axis.set_title("Phase Plate Height")
    axis.set_xlabel("x pixel")
    axis.set_ylabel("y pixel")
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label("height (um)")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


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


def save_psf_grid(psfs: torch.Tensor, output: Path) -> None:
    depths, channels, height, width = psfs.shape
    fig, axes = plt.subplots(channels, depths, figsize=(3 * depths, 3 * channels), squeeze=False)
    cy, cx = height // 2, width // 2
    radius = min(40, cy, cx)
    for depth in range(depths):
        for channel in range(channels):
            axes[channel, depth].imshow(psfs[depth, channel, cy - radius : cy + radius, cx - radius : cx + radius], cmap="gray")
            axes[channel, depth].axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def save_otf_grid(psfs: torch.Tensor, output: Path) -> None:
    depths, channels, _, _ = psfs.shape
    fig, axes = plt.subplots(channels, depths, figsize=(3 * depths, 3 * channels), squeeze=False)
    for depth in range(depths):
        otf = psf_to_otf(psfs[depth]).abs()
        for channel in range(channels):
            axes[channel, depth].imshow(torch.fft.fftshift(torch.log1p(otf[channel])).numpy(), cmap="magma")
            axes[channel, depth].axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
