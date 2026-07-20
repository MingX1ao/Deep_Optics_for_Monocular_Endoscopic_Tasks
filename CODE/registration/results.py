from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import matrix_to_list, validate_rigid_transform


MATRIX_CONVENTION = (
    "T_model_from_camera_i = T_model_from_ndi @ "
    "handedness_corrected(T_ndi_from_tool_i); selected initial trajectory segments "
    "do not use D1/D2 motor rotation; tool position is treated as camera position "
    "and translation is unchanged"
)


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.write("\n")
    temporary_path.replace(output_path)


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_matrix(payload: dict[str, Any], key: str) -> np.ndarray:
    if key not in payload:
        raise KeyError(f"Result file is missing matrix {key!r}")
    return validate_rigid_transform(np.asarray(payload[key], dtype=np.float64), key)


def manual_result_payload(
    *,
    config_path: Path,
    initial_path: Path,
    initial: np.ndarray,
    correction: np.ndarray,
    final: np.ndarray,
    parameters: np.ndarray,
    pivot_model_mm: np.ndarray,
    session_start: np.ndarray | None = None,
    session_correction: np.ndarray | None = None,
    session_parameters: np.ndarray | None = None,
    resumed_from: Path | None = None,
) -> dict[str, Any]:
    session_start = initial if session_start is None else session_start
    session_correction = correction if session_correction is None else session_correction
    session_parameters = parameters if session_parameters is None else session_parameters
    payload = {
        "format": "deepoptics-manual-registration-v1",
        "created_at_utc": timestamp_utc(),
        "config_path": str(config_path),
        "initial_registration_path": str(initial_path),
        "matrix_convention": MATRIX_CONVENTION,
        "translation_unit": "millimeter",
        "rotation_parameterization": "extrinsic xyz Euler angles in degrees",
        "correction_composition": (
            "T_model_from_ndi_after_manual_mm = "
            "T_manual_correction_in_model_frame_mm @ T_model_from_ndi_initial_mm"
        ),
        "pivot_model_mm": np.asarray(pivot_model_mm, dtype=float).tolist(),
        "manual_parameters_tx_ty_tz_mm_rx_ry_rz_deg": np.asarray(
            parameters, dtype=float
        ).tolist(),
        "session_parameters_tx_ty_tz_mm_rx_ry_rz_deg": np.asarray(
            session_parameters, dtype=float
        ).tolist(),
        "T_model_from_ndi_initial_mm": matrix_to_list(initial),
        "T_model_from_ndi_session_start_mm": matrix_to_list(session_start),
        "T_manual_session_correction_in_model_frame_mm": matrix_to_list(
            session_correction
        ),
        "T_manual_correction_in_model_frame_mm": matrix_to_list(correction),
        "T_model_from_ndi_after_manual_mm": matrix_to_list(final),
    }
    if resumed_from is not None:
        payload["resumed_from"] = str(resumed_from)
    return payload
