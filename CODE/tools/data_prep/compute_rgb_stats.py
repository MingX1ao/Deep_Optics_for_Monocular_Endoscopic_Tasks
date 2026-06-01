import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm


def compute_rgb_stats(image_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    files = sorted(image_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {image_dir}")

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sum_sq = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for path in tqdm(files, desc="RGB stats"):
        image = np.load(path)
        if image.ndim == 3 and image.shape[-1] == 3:
            image = image.transpose(2, 0, 1)
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"Expected [3,H,W] or [H,W,3], got {image.shape} in {path}")

        image = image.astype(np.float64)
        _, height, width = image.shape
        pixel_count += height * width
        channel_sum += image.sum(axis=(1, 2))
        channel_sum_sq += np.square(image).sum(axis=(1, 2))

    mean = channel_sum / pixel_count / 255.0
    std = np.sqrt(channel_sum_sq / pixel_count - np.square(channel_sum / pixel_count)) / 255.0
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute RGB channel mean/std for .npy images.")
    parser.add_argument("--input", required=True, type=Path, help="Directory containing RGB .npy files.")
    args = parser.parse_args()

    mean, std = compute_rgb_stats(args.input)
    print("mean:", mean.tolist())
    print("std:", std.tolist())


if __name__ == "__main__":
    main()
