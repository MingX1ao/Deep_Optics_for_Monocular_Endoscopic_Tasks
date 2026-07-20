from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from scipy.io import loadmat

from .geometry import convert_ndi_pose_handedness, validate_rigid_transform


@dataclass(frozen=True)
class CameraCalibration:
    source_size: tuple[int, int]
    crop_size: tuple[int, int]
    crop_origin: tuple[int, int]
    intrinsic_source: np.ndarray
    intrinsic_crop: np.ndarray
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

    crop = int(image_config["crop_size"])
    origin_x = (configured_size[0] - crop) // 2
    origin_y = (configured_size[1] - crop) // 2
    intrinsic_crop = intrinsic.copy()
    intrinsic_crop[0, 2] -= origin_x
    intrinsic_crop[1, 2] -= origin_y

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
        crop_size=(crop, crop),
        crop_origin=(origin_x, origin_y),
        intrinsic_source=intrinsic,
        intrinsic_crop=intrinsic_crop,
        distortion=distortion,
    )


def center_crop(image: np.ndarray, calibration: CameraCalibration) -> np.ndarray:
    if image is None:
        raise ValueError("Cannot crop an empty image")
    expected_width, expected_height = calibration.source_size
    if image.shape[:2] != (expected_height, expected_width):
        raise ValueError(
            f"Expected source image {(expected_height, expected_width)}, got {image.shape[:2]}"
        )
    x, y = calibration.crop_origin
    width, height = calibration.crop_size
    return image[y : y + height, x : x + width].copy()


def crop_then_undistort(
    image: np.ndarray, calibration: CameraCalibration
) -> np.ndarray:
    cropped = center_crop(image, calibration)
    return cv2.undistort(
        cropped,
        calibration.intrinsic_crop,
        calibration.distortion,
        None,
        calibration.intrinsic_crop,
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


def read_group_frames(
    dataset_dir: Path, episode_indices: Iterable[int]
) -> dict[int, list[FrameRecord]]:
    return {
        int(episode): read_episode_frames(dataset_dir, int(episode))
        for episode in episode_indices
    }


def camera_pose_lookup(
    records_by_episode: dict[int, list[FrameRecord]],
    reflection_axis: str,
    orientation_source: str,
) -> dict[tuple[int, int], np.ndarray]:
    if orientation_source != "handedness_corrected_ndi":
        raise ValueError(f"Unsupported orientation_source: {orientation_source!r}")
    return {
        (episode, record.frame_index): convert_ndi_pose_handedness(
            record.ndi_from_tool, reflection_axis
        )
        for episode, records in records_by_episode.items()
        for record in records
    }
