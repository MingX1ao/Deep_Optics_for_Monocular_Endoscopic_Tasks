import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def inpaint_image(image: np.ndarray, valid_mask: np.ndarray, radius: int) -> np.ndarray:
    if image.ndim == 3 and image.shape[0] == 3:
        channels_first = True
        image_hwc = image.transpose(1, 2, 0)
    elif image.ndim == 3 and image.shape[-1] == 3:
        channels_first = False
        image_hwc = image
    else:
        raise ValueError(f"Expected RGB image, got {image.shape}")

    inpaint_mask = (valid_mask == 0).astype(np.uint8) * 255
    result = cv2.inpaint(image_hwc.astype(np.uint8), inpaint_mask, radius, cv2.INPAINT_TELEA)
    return result.transpose(2, 0, 1) if channels_first else result


def process(rgb_dir: Path, mask_dir: Path, output_dir: Path, radius: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(rgb_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No RGB .npy files found in {rgb_dir}")

    for rgb_path in tqdm(files, desc="Inpaint reflections"):
        mask_path = mask_dir / f"{rgb_path.stem}_mask.npy"
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask: {mask_path}")
        result = inpaint_image(np.load(rgb_path), np.load(mask_path), radius)
        np.save(output_dir / f"{rgb_path.stem}_inpainted.npy", result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inpaint reflection regions using OpenCV Telea.")
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--radius", default=3, type=int)
    args = parser.parse_args()

    process(args.rgb, args.mask, args.output, args.radius)


if __name__ == "__main__":
    main()
