import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_depth_preview(depth_path: Path, output_path: Path, cmap: str) -> None:
    depth = np.load(depth_path).astype(np.float32)
    if depth.ndim == 3:
        depth = np.squeeze(depth)
    valid = np.isfinite(depth) & (depth > 0)
    if valid.any():
        vmin, vmax = np.percentile(depth[valid], [1, 99])
    else:
        vmin, vmax = 0.0, 1.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(output_path, depth, cmap=cmap, vmin=vmin, vmax=vmax)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save a colormap preview for one depth .npy file.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cmap", default="magma")
    args = parser.parse_args()

    save_depth_preview(args.input, args.output, args.cmap)


if __name__ == "__main__":
    main()
