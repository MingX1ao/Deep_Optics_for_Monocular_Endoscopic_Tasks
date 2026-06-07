import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


def collect_depth_values(input_dir: Path, max_files: int | None, scale: float) -> np.ndarray:
    files = sorted(input_dir.glob("*.npy"))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No .npy files found in {input_dir}")

    values = []
    for path in tqdm(files, desc="Depth stats"):
        depth = np.load(path).astype(np.float32) * scale
        valid = np.isfinite(depth) & (depth > 0)
        values.append(depth[valid])
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and optionally plot depth distribution.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--bins", default=100, type=int)
    parser.add_argument("--range-min", default=0.0, type=float)
    parser.add_argument("--range-max", default=0.2, type=float)
    parser.add_argument("--scale", default=1.0, type=float, help="Scale applied after loading depth files.")
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()

    values = collect_depth_values(args.input, args.max_files, args.scale)
    print("count:", int(values.size))
    print("mean:", float(values.mean()))
    print("std:", float(values.std()))
    print("min:", float(values.min()))
    print("max:", float(values.max()))

    if args.plot is not None:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        plt.hist(values, bins=args.bins, range=(args.range_min, args.range_max))
        plt.xlabel("Depth (m)")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(args.plot, dpi=200)


if __name__ == "__main__":
    main()
