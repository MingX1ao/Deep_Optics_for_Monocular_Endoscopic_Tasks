import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm


def check_nan_inf(input_dir: Path) -> None:
    files = sorted(input_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {input_dir}")

    bad_files = []
    for path in tqdm(files, desc="NaN/Inf check"):
        array = np.load(path)
        if np.isnan(array).any() or np.isinf(array).any():
            bad_files.append(path)

    if bad_files:
        for path in bad_files:
            print(path)
        raise SystemExit(f"Found {len(bad_files)} files with NaN or Inf")
    print("No NaN or Inf found.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check .npy files for NaN or Inf.")
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    check_nan_inf(args.input)


if __name__ == "__main__":
    main()
