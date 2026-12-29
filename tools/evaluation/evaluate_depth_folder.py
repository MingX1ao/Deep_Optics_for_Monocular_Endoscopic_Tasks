import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deepoptics.training.runtime import depth_metrics


def evaluate_folder(
    gt_dir: Path,
    pred_dir: Path,
    output_csv: Path | None,
    gt_unit: str = "mm",
    max_valid_depth_m: float = 0.2,
) -> pd.DataFrame:
    """Evaluate a single case and split, with predictions in meters."""
    rows = []
    for gt_path in sorted(gt_dir.glob("*.npy")):
        pred_path = pred_dir / f"{gt_path.stem}_predicted_depth.npy"
        depth = np.load(gt_path).astype(np.float32).squeeze()
        if gt_unit == "mm":
            depth *= 1e-3
        pred = np.load(pred_path).astype(np.float32).squeeze()
        valid_mask = np.isfinite(depth) & (depth > 0) & (depth < max_valid_depth_m)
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
    parser.add_argument("--gt", required=True, type=Path, help="Directory of reference depth maps for one split.")
    parser.add_argument("--pred", required=True, type=Path, help="Directory containing *_predicted_depth.npy files.")
    parser.add_argument("--gt-unit", choices=("mm", "m"), default="mm")
    parser.add_argument("--max-valid-depth-m", type=float, default=0.2)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()

    frame = evaluate_folder(args.gt, args.pred, args.output_csv, args.gt_unit, args.max_valid_depth_m)
    print(frame.tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
