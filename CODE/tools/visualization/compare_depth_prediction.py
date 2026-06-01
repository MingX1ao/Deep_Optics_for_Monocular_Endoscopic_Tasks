import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_rgb(path: Path) -> np.ndarray:
    image = np.load(path)
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.max() <= 1.0:
        image = image * 255.0
    return image.astype(np.uint8)


def compare_depth(gt_path: Path, pred_path: Path, rgb_path: Path, output_path: Path) -> None:
    gt = np.load(gt_path).astype(np.float32)
    pred = np.load(pred_path).astype(np.float32)
    if pred.ndim == 3:
        pred = np.squeeze(pred)
    rgb = load_rgb(rgb_path)

    valid = np.isfinite(gt) & (gt > 0)
    vmin, vmax = np.percentile(gt[valid], [1, 99]) if valid.any() else (0.0, 1.0)
    gt_plot = np.where(valid, gt, np.nan)
    pred_plot = np.where(valid, pred, np.nan)

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="black")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(gt_plot, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0].set_title("GT")
    axes[1].imshow(pred_plot, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title("Prediction")
    axes[2].imshow(rgb)
    axes[2].set_title("RGB")
    for axis in axes:
        axis.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save side-by-side GT/pred/RGB visualization.")
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    compare_depth(args.gt, args.pred, args.rgb, args.output)


if __name__ == "__main__":
    main()
