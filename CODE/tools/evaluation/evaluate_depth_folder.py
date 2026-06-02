import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deepoptics.training.runtime import depth_metrics


def evaluate_folder(gt_dir: Path, pred_dir: Path, output_csv: Path | None) -> pd.DataFrame:
    rows = []
    for gt_path in sorted(gt_dir.glob("*_depth.npy")):
        pred_path = pred_dir / gt_path.name.replace("_depth.npy", "_predicted_depth.npy")
        if not pred_path.exists():
            continue

        depth = np.load(gt_path).astype(np.float32)
        pred = np.load(pred_path).astype(np.float32)
        if pred.ndim == 3:
            pred = np.squeeze(pred)

        valid_mask = np.isfinite(depth) & np.isfinite(pred) & (depth > 0) & (pred > 0)
        row = {"sample": gt_path.name}
        row.update(depth_metrics(depth, pred, valid_mask))
        rows.append(row)

    if not rows:
        raise FileNotFoundError(f"No paired depth files found in {gt_dir} and {pred_dir}")

    frame = pd.DataFrame(rows)
    mean_row = {"sample": "mean"}
    mean_row.update({column: frame[column].mean() for column in frame.columns if column != "sample"})
    frame = pd.concat([frame, pd.DataFrame([mean_row])], ignore_index=True)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_csv, index=False, float_format="%.6f")

    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predicted depth .npy files against ground truth.")
    parser.add_argument("--gt", required=True, type=Path, help="Directory containing *_depth.npy files.")
    parser.add_argument("--pred", required=True, type=Path, help="Directory containing *_predicted_depth.npy files.")
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()

    frame = evaluate_folder(args.gt, args.pred, args.output_csv)
    print(frame.tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
