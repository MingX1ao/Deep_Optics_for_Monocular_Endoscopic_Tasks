import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def reflection_mask(image: np.ndarray, temperature: float, threshold: float) -> np.ndarray:
    if image.ndim == 3 and image.shape[-1] == 3:
        image = image.transpose(2, 0, 1)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected [3,H,W] or [H,W,3], got {image.shape}")

    tensor = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
    tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min()).clamp_min(1e-8)
    luminance = (
        0.299 * tensor[:, 0:1].pow(2.2)
        + 0.587 * tensor[:, 1:2].pow(2.2)
        + 0.114 * tensor[:, 2:3].pow(2.2)
    ).pow(1 / 2.2)
    max_channel = tensor.max(dim=1, keepdim=True).values
    min_channel = tensor.min(dim=1, keepdim=True).values
    chroma = max_channel - min_channel

    bright = torch.sigmoid((luminance - 0.5) * temperature)
    low_chroma = 1.0 - torch.sigmoid((chroma - 0.15) * temperature)
    reflection_prob = bright * low_chroma
    valid_mask = (1.0 - reflection_prob >= threshold).to(torch.uint8)
    return valid_mask.squeeze().numpy()


def process(input_dir: Path, output_dir: Path, temperature: float, threshold: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {input_dir}")

    for path in tqdm(files, desc="Reflection mask"):
        mask = reflection_mask(np.load(path), temperature, threshold)
        np.save(output_dir / f"{path.stem}_mask.npy", mask)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate valid-pixel masks for specular highlights.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--temperature", default=20.0, type=float)
    parser.add_argument("--threshold", default=0.5, type=float)
    args = parser.parse_args()

    process(args.input, args.output, args.temperature, args.threshold)


if __name__ == "__main__":
    main()
