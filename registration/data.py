from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from scipy.io import loadmat

from .geometry import validate_rigid_transform


@dataclass(frozen=True)
class CameraCalibration:
    source_size: tuple[int, int]
    image_size: tuple[int, int]
    intrinsic: np.ndarray
    distortion: np.ndarray


@dataclass(frozen=True)
class FrameRecord:
    episode_index: int
    frame_index: int
    image_path: Path
    camera_timestamp_ns: int
    sync_delta_ms: float
    ndi_from_tool: np.ndarray


def load_camera_calibration(
    path: str | Path, image_config: dict[str, Any]
) -> CameraCalibration:
    values = loadmat(path, squeeze_me=True, struct_as_record=False)
    required = {"K_opencv", "image_size", "radial", "tangential"}
    missing = required.difference(values)
    if missing:
        raise KeyError(f"Camera MAT file is missing fields: {sorted(missing)}")

    intrinsic = np.asarray(values["K_opencv"], dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.allclose(intrinsic[2], [0, 0, 1]):
        raise ValueError("K_opencv must be an OpenCV 3x3 intrinsic matrix")
    mat_size = tuple(int(value) for value in np.ravel(values["image_size"]))
    configured_size = (
        int(image_config["source_width"]),
        int(image_config["source_height"]),
    )
    if mat_size != configured_size:
        raise ValueError(
            f"Calibration image_size {mat_size} does not match configured size {configured_size}"
        )

    radial = np.ravel(values["radial"]).astype(np.float64)
    tangential = np.ravel(values["tangential"]).astype(np.float64)
    if radial.shape != (3,) or tangential.shape != (2,):
        raise ValueError("Expected radial=(k1,k2,k3) and tangential=(p1,p2)")
    distortion = np.array(
        [radial[0], radial[1], tangential[0], tangential[1], radial[2]],
        dtype=np.float64,
    )
    return CameraCalibration(
        source_size=configured_size,
        image_size=configured_size,
        intrinsic=intrinsic,
        distortion=distortion,
    )


def undistort_image(image: np.ndarray, calibration: CameraCalibration) -> np.ndarray:
    if image is None:
        raise ValueError("Cannot undistort an empty image")
    expected_width, expected_height = calibration.source_size
    if image.shape[:2] != (expected_height, expected_width):
        raise ValueError(
            f"Expected source image {(expected_height, expected_width)}, got {image.shape[:2]}"
        )
    return cv2.undistort(
        image,
        calibration.intrinsic,
        calibration.distortion,
        None,
        calibration.intrinsic,
    )


def read_episode_frames(dataset_dir: Path, episode_index: int) -> list[FrameRecord]:
    episode_dir = dataset_dir / f"episode_{episode_index:04d}"
    csv_path = episode_dir / "csv" / "sync_events.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing synchronized trajectory: {csv_path}")

    records: list[FrameRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = [
                [float(row["r00"]), float(row["r01"]), float(row["r02"])],
                [float(row["r10"]), float(row["r11"]), float(row["r12"])],
                [float(row["r20"]), float(row["r21"]), float(row["r22"])],
            ]
            matrix[:3, 3] = [float(row["tx"]), float(row["ty"]), float(row["tz"])]
            image_path = dataset_dir / Path(row["image_path"])
            records.append(
                FrameRecord(
                    episode_index=int(row["episode_index"]),
                    frame_index=int(row["frame_index"]),
                    image_path=image_path,
                    camera_timestamp_ns=int(row["camera_timestamp_ns"]),
                    sync_delta_ms=float(row["dt_camera_ndi_ms"]),
                    ndi_from_tool=validate_rigid_transform(
                        matrix, f"NDI pose episode {episode_index} frame {row['frame_index']}"
                    ),
                )
            )
    if not records:
        raise ValueError(f"No synchronized frames found in {csv_path}")
    return records


def read_episode_set(
    dataset_dir: Path, episode_indices: Iterable[int]
) -> dict[int, list[FrameRecord]]:
    return {
        int(episode): read_episode_frames(dataset_dir, int(episode))
        for episode in episode_indices
    }


def camera_pose_lookup(
    records_by_episode: dict[int, list[FrameRecord]],
    orientation_source: str,
    tool_from_camera_opencv_mm: np.ndarray,
) -> dict[tuple[int, int], np.ndarray]:
    if orientation_source != "ndi_z_rotation_minimizing_with_tool_from_camera":
        raise ValueError(f"Unsupported orientation_source: {orientation_source!r}")
    tool_from_camera = validate_rigid_transform(
        np.asarray(tool_from_camera_opencv_mm, dtype=np.float64),
        "T_tool_from_camera_opencv_mm",
    )
    poses: dict[tuple[int, int], np.ndarray] = {}
    for episode, records in records_by_episode.items():
        for record, ndi_from_tool in zip(
            records, rotation_minimizing_tool_poses(records), strict=True
        ):
            poses[(episode, record.frame_index)] = validate_rigid_transform(
                ndi_from_tool @ tool_from_camera,
                "T_ndi_from_camera_opencv_mm",
            )
    return poses


def rotation_minimizing_tool_poses(records: list[FrameRecord]) -> list[np.ndarray]:
    """Reconstruct zero-twist tool poses from the observable NDI +Z directions."""
    if not records:
        return []

    directions = np.asarray(
        [record.ndi_from_tool[:3, 2] for record in records], dtype=np.float64
    )
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("NDI pose contains an invalid local +Z direction")
    directions /= norms[:, None]

    first_x = records[0].ndi_from_tool[:3, 0].astype(np.float64, copy=True)
    first_x -= directions[0] * np.dot(directions[0], first_x)
    first_x_norm = np.linalg.norm(first_x)
    if first_x_norm < 1e-8:
        raise ValueError("First NDI pose cannot anchor the rotation-minimizing frame")
    x_axis = first_x / first_x_norm

    poses: list[np.ndarray] = []
    previous_z = directions[0]
    for index, (record, z_axis) in enumerate(zip(records, directions, strict=True)):
        if index > 0:
            transport = _shortest_arc_rotation(previous_z, z_axis, x_axis)
            x_axis = transport @ x_axis
            x_axis -= z_axis * np.dot(z_axis, x_axis)
            x_norm = np.linalg.norm(x_axis)
            if x_norm < 1e-8:
                raise ValueError("Rotation-minimizing frame became degenerate")
            x_axis /= x_norm

        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        rotation = np.column_stack((x_axis, y_axis, z_axis))
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        pose[:3, 3] = record.ndi_from_tool[:3, 3]
        poses.append(validate_rigid_transform(pose, "zero-twist T_ndi_from_tool"))
        previous_z = z_axis
    return poses


def _shortest_arc_rotation(
    source: np.ndarray, target: np.ndarray, fallback_axis: np.ndarray
) -> np.ndarray:
    cross = np.cross(source, target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    sine = float(np.linalg.norm(cross))
    if sine < 1e-12:
        if cosine > 0.0:
            return np.eye(3, dtype=np.float64)
        axis = fallback_axis - source * np.dot(source, fallback_axis)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)

    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + skew + skew @ skew / (1.0 + cosine)
