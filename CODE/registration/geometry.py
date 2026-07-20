from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation


def validate_rigid_transform(matrix: np.ndarray, name: str = "transform") -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{name} has an invalid homogeneous last row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3):
        raise ValueError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-3):
        raise ValueError(f"{name} rotation determinant is not +1")
    return matrix


def correction_matrix(
    parameters: Iterable[float], pivot_model_mm: Iterable[float]
) -> np.ndarray:
    params = np.asarray(list(parameters), dtype=np.float64)
    if params.shape != (6,):
        raise ValueError("Correction parameters must be [tx, ty, tz, rx, ry, rz]")
    pivot = np.asarray(list(pivot_model_mm), dtype=np.float64)
    rotation = Rotation.from_euler("xyz", params[3:], degrees=True).as_matrix()

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = params[:3] + pivot - rotation @ pivot
    return transform


def correction_parameters(
    transform: np.ndarray, pivot_model_mm: Iterable[float]
) -> np.ndarray:
    transform = validate_rigid_transform(transform, "correction transform")
    pivot = np.asarray(list(pivot_model_mm), dtype=np.float64)
    if pivot.shape != (3,):
        raise ValueError("pivot_model_mm must have shape (3,)")
    rotation = transform[:3, :3]
    translation = transform[:3, 3] - pivot + rotation @ pivot
    angles = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
    return np.concatenate([translation, angles])


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    transform = validate_rigid_transform(transform)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    return (transform[:3, :3] @ points.T).T + transform[:3, 3]


def convert_ndi_pose_handedness(
    ndi_from_tool: np.ndarray, reflection_axis: str
) -> np.ndarray:
    """Convert NDI rotation handedness while preserving calibrated positions."""
    ndi_from_tool = validate_rigid_transform(ndi_from_tool, "T_ndi_from_tool")
    axis_indices = {"x": 0, "y": 1, "z": 2}
    try:
        axis_index = axis_indices[reflection_axis.lower()]
    except (AttributeError, KeyError) as error:
        raise ValueError("reflection_axis must be one of: x, y, z") from error

    reflection = np.eye(3, dtype=np.float64)
    reflection[axis_index, axis_index] = -1.0
    converted = ndi_from_tool.copy()
    converted[:3, :3] = reflection @ ndi_from_tool[:3, :3] @ reflection
    return validate_rigid_transform(converted, "T_ndi_from_tool_opencv_handedness")


def model_from_camera_pose(
    model_from_ndi: np.ndarray,
    ndi_from_camera: np.ndarray,
) -> np.ndarray:
    return validate_rigid_transform(
        validate_rigid_transform(model_from_ndi, "T_model_from_ndi")
        @ validate_rigid_transform(ndi_from_camera, "T_ndi_from_camera"),
        "T_model_from_camera",
    )


def load_initial_model_from_ndi(path: str | Path) -> tuple[np.ndarray, dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    convention = metadata.get("pose_pair_convention", "")
    expected = "model_from_ndi @ T_ndi_tool"
    if expected not in convention:
        raise ValueError(
            "Unexpected initial matrix convention. Expected model_from_ndi @ T_ndi_tool, "
            f"got: {convention!r}"
        )
    if metadata.get("with_scaling") is not False:
        raise ValueError("Initial calibration must be rigid (with_scaling=false)")
    matrix = validate_rigid_transform(
        np.asarray(metadata["model_from_ndi"], dtype=np.float64),
        "T_model_from_ndi_initial_mm",
    )
    return matrix, metadata


def matrix_to_list(matrix: np.ndarray) -> list[list[float]]:
    return validate_rigid_transform(matrix).tolist()
