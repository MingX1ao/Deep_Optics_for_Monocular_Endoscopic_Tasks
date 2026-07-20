from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def read_segment(path: Path, start_ns: int, end_ns: int) -> tuple[np.ndarray, np.ndarray]:
    points: list[list[float]] = []
    rotations: list[list[list[float]]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            timestamp = int(row["camera_timestamp_ns"])
            if not start_ns <= timestamp <= end_ns:
                continue
            points.append([float(row["tx"]), float(row["ty"]), float(row["tz"])])
            rotations.append(
                [
                    [float(row[f"r{row_index}{column_index}"]) for column_index in range(3)]
                    for row_index in range(3)
                ]
            )
    return np.asarray(points), np.asarray(rotations)


def fit_circle(points: np.ndarray, rotations: np.ndarray) -> dict[str, object]:
    if len(points) < 10:
        raise ValueError("A roll segment must contain at least 10 synchronized poses")
    mean = points.mean(axis=0)
    _, _, right = np.linalg.svd(points - mean, full_matrices=False)
    basis = right[:2].T
    normal = right[2]
    planar = (points - mean) @ basis
    system = np.column_stack(
        [2.0 * planar[:, 0], 2.0 * planar[:, 1], np.ones(len(planar))]
    )
    target = np.sum(planar * planar, axis=1)
    solution = np.linalg.lstsq(system, target, rcond=None)[0]
    center_2d = solution[:2]
    radius = float(np.sqrt(solution[2] + center_2d @ center_2d))
    center_3d = mean + basis @ center_2d
    radial_error = np.linalg.norm(planar - center_2d, axis=1) - radius
    plane_error = (points - center_3d) @ normal
    mean_forward = rotations[:, :3, 2].mean(axis=0)
    mean_forward /= np.linalg.norm(mean_forward)
    if np.dot(mean_forward, normal) < 0:
        normal = -normal
    return {
        "sample_count": len(points),
        "radius_mm": radius,
        "center_ndi_mm": center_3d.tolist(),
        "circle_normal_ndi": normal.tolist(),
        "radial_rmse_mm": float(np.sqrt(np.mean(radial_error**2))),
        "plane_rmse_mm": float(np.sqrt(np.mean(plane_error**2))),
        "forward_normal_alignment": float(np.dot(mean_forward, normal)),
    }


def parse_segment(value: str) -> tuple[str, int, int]:
    try:
        label, start, end = value.split(",")
        return label, int(start), int(end)
    except ValueError as error:
        raise argparse.ArgumentTypeError("segment must be LABEL,START_NS,END_NS") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit NDI position circles during camera roll")
    parser.add_argument("--sync-events", type=Path, required=True)
    parser.add_argument("--segment", action="append", type=parse_segment, required=True)
    args = parser.parse_args()
    for label, start, end in args.segment:
        result = fit_circle(*read_segment(args.sync_events, start, end))
        print(label)
        for key, value in result.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
