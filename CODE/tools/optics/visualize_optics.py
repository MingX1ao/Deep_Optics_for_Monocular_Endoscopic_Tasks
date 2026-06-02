import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from deepoptics.optics.math_utils import psf_to_otf
from deepoptics.training.runtime import build_model, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize phase plate height and PSF/OTF from an end2end config.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    if config["mode"] != "end2end":
        raise ValueError("visualize_optics requires an end2end config")
    config["device"] = args.device
    device = torch.device(args.device)
    model = build_model(config).to(device)
    if args.checkpoint is not None:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        height_map = model.optical.optical_plate.height_map().detach().cpu().numpy()
        psfs, _ = model.optical.compute_psf_and_reg(device)

    save_height_map(height_map, args.output / "phase_plate_height.png")
    save_psf_grid(psfs.detach().cpu(), args.output / "psf_grid.png")
    save_otf_grid(psfs.detach().cpu(), args.output / "otf_grid.png")


def save_height_map(height_map: np.ndarray, output: Path) -> None:
    plt.imsave(output, height_map, cmap="viridis")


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
