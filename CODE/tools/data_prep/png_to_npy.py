import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", path.name)]


def convert_png_to_npy(input_dir: Path, output_dir: Path, channels_first: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob("*.png"), key=natural_key)
    if not files:
        raise FileNotFoundError(f"No .png files found in {input_dir}")

    for path in tqdm(files, desc="PNG to NPY"):
        image = np.array(Image.open(path).convert("RGB"))
        if channels_first:
            image = image.transpose(2, 0, 1)
        np.save(output_dir / f"{path.stem}.npy", image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PNG RGB images to .npy arrays.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--channels-last", action="store_true", help="Save as [H,W,3] instead of [3,H,W].")
    args = parser.parse_args()

    convert_png_to_npy(args.input, args.output, channels_first=not args.channels_last)


if __name__ == "__main__":
    main()
