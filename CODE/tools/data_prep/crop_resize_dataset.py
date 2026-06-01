import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def center_crop(array: np.ndarray, crop_h: int, crop_w: int) -> np.ndarray:
    height, width = array.shape[-2], array.shape[-1]
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    if top < 0 or left < 0:
        raise ValueError(f"Crop {(crop_h, crop_w)} is larger than input {(height, width)}")
    return array[..., top : top + crop_h, left : left + crop_w]


def process_dataset(input_dir: Path, output_dir: Path, crop_size: tuple[int, int], output_size: tuple[int, int]) -> None:
    rgb_dir = input_dir / "RGB"
    depth_dir = input_dir / "DEPTH"
    out_rgb = output_dir / "RGB"
    out_depth = output_dir / "DEPTH"
    out_rgb.mkdir(parents=True, exist_ok=True)
    out_depth.mkdir(parents=True, exist_ok=True)

    files = sorted(rgb_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No RGB .npy files found in {rgb_dir}")

    crop_h, crop_w = crop_size
    out_h, out_w = output_size

    for rgb_path in tqdm(files, desc="Crop/resize"):
        depth_path = depth_dir / f"{rgb_path.stem}_depth.npy"
        if not depth_path.exists():
            raise FileNotFoundError(f"Missing depth file: {depth_path}")

        rgb = np.load(rgb_path)
        depth = np.load(depth_path)
        if rgb.ndim == 3 and rgb.shape[-1] == 3:
            rgb = rgb.transpose(2, 0, 1)

        rgb_crop = center_crop(rgb, crop_h, crop_w)
        depth_crop = center_crop(depth, crop_h, crop_w)

        rgb_hwc = rgb_crop.transpose(1, 2, 0)
        rgb_resized = cv2.resize(rgb_hwc, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        depth_resized = cv2.resize(depth_crop.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        np.save(out_rgb / rgb_path.name, rgb_resized.transpose(2, 0, 1).astype(rgb.dtype))
        np.save(out_depth / f"{rgb_path.stem}_depth.npy", depth_resized.astype(depth.dtype))


def main() -> None:
    parser = argparse.ArgumentParser(description="Center-crop RGB/depth .npy pairs and resize them.")
    parser.add_argument("--input", required=True, type=Path, help="Dataset directory with RGB/ and DEPTH/.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--crop-height", required=True, type=int)
    parser.add_argument("--crop-width", required=True, type=int)
    parser.add_argument("--output-height", required=True, type=int)
    parser.add_argument("--output-width", required=True, type=int)
    args = parser.parse_args()

    process_dataset(
        args.input,
        args.output,
        crop_size=(args.crop_height, args.crop_width),
        output_size=(args.output_height, args.output_width),
    )


if __name__ == "__main__":
    main()
