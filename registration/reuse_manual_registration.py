from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG_PATH, ensure_output_dir, load_config
from .geometry import correction_parameters, load_initial_model_from_ndi
from .results import (
    MATRIX_CONVENTION,
    load_matrix,
    manual_result_payload,
    read_json,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reuse a manual rigid registration for the configured dataset"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    source_value = args.source or config.get("manual_registration_seed_path")
    if source_value is None:
        raise ValueError(
            "No manual registration seed is configured; provide --source"
        )
    source = source_value.resolve()
    output = (
        args.output or ensure_output_dir(config) / "registration_manual.json"
    ).resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Manual result already exists: {output}")

    source_payload = read_json(source)
    if source_payload.get("format") != "deepoptics-manual-registration-v1":
        raise ValueError(f"Unsupported source manual result: {source}")
    if source_payload.get("matrix_convention") != MATRIX_CONVENTION:
        raise ValueError(
            "The source manual result uses a stale coordinate convention; "
            "rerun manual registration"
        )
    initial, _ = load_initial_model_from_ndi(config["initial_registration_path"])
    source_initial = load_matrix(source_payload, "T_model_from_ndi_initial_mm")
    if not np.allclose(source_initial, initial, atol=1e-6):
        raise ValueError("The source manual result uses a different initial calibration")

    correction = load_matrix(
        source_payload, "T_manual_correction_in_model_frame_mm"
    )
    final = load_matrix(source_payload, "T_model_from_ndi_after_manual_mm")
    pivot = np.asarray(source_payload["pivot_model_mm"], dtype=np.float64)
    parameters = correction_parameters(correction, pivot)
    payload = manual_result_payload(
        config_path=config["config_path"],
        initial_path=config["initial_registration_path"],
        initial=initial,
        correction=correction,
        final=final,
        parameters=parameters,
        pivot_model_mm=pivot,
        session_start=final,
        session_correction=np.eye(4),
        session_parameters=np.zeros(6),
    )
    payload["reused_from_manual_result"] = str(source)
    payload["target_dataset_dir"] = str(config["dataset_dir"])
    write_json(output, payload)
    print(f"Reused manual registration: {source}")
    print(f"Saved current manual result: {output}")


if __name__ == "__main__":
    main()
