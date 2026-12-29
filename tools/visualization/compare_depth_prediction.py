import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_rgb(path: Path) -> np.ndarray:
    if path.suffix == ".png":
        return np.asarray(Image.open(path).convert("RGB"))
    image = np.load(path)
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.max() <= 1.0:
        image = image * 255.0
    return image.astype(np.uint8)


def compare_depth(gt_path: Path, pred_path: Path, rgb_path: Path, output_path: Path, gt_unit: str = "mm") -> None:
    gt = np.load(gt_path).astype(np.float32).squeeze()
    if gt_unit == "mm":
        gt *= 1e-3
    pred = np.load(pred_path).astype(np.float32).squeeze()
    rgb = load_rgb(rgb_path)

    valid = np.isfinite(gt) & (gt > 0)
    vmin, vmax = np.percentile(gt[valid], [1, 99]) if valid.any() else (0.0, 1.0)
    gt_plot = np.where(valid, gt, np.nan)
    pred_plot = np.where(valid, pred, np.nan)

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="black")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    for axis, values, title in zip(axes[1:], (gt_plot, pred_plot), ("Reference", "Prediction")):
        image = axis.imshow(values * 1e3, cmap=cmap, vmin=vmin * 1e3, vmax=vmax * 1e3)
        axis.set_title(title)
    fig.colorbar(image, ax=axes[1:], label="Depth (mm)", shrink=0.8)
    for axis in axes:
        axis.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save side-by-side GT/pred/RGB visualization.")
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--gt-unit", choices=("mm", "m"), default="mm")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    compare_depth(args.gt, args.pred, args.rgb, args.output, args.gt_unit)


if __name__ == "__main__":
    main()
