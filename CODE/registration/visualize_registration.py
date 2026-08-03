from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_CONFIG_PATH, ensure_output_dir, load_config
from .data import (
    CameraCalibration,
    undistort_image,
    camera_pose_lookup,
    load_camera_calibration,
    read_episode_set,
)
from .depth_estimation import robust_normalize
from .geometry import model_from_camera_pose
from .renderer import MeshDepthRenderer
from .results import MATRIX_CONVENTION, load_matrix, read_json


def load_registration_result(
    path: Path, expected_format: str, matrix_key: str
) -> tuple[dict[str, Any], np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Registration result does not exist: {path}")
    payload = read_json(path)
    if payload.get("format") != expected_format:
        raise ValueError(f"Unexpected registration result format: {path}")
    if expected_format.startswith("deepoptics-fine-registration-"):
        if payload.get("status") != "complete":
            raise ValueError(f"Fine registration is not complete: {path}")
    if payload.get("matrix_convention") != MATRIX_CONVENTION:
        raise ValueError(
            f"Registration result uses a stale coordinate convention: {path}"
        )
    return payload, load_matrix(payload, matrix_key)


def render_comparison_video(
    *,
    episode_indices: list[int],
    config: dict[str, Any],
    calibration: CameraCalibration,
    manual_model_from_ndi: np.ndarray,
    fine_model_from_ndi: np.ndarray,
    output_path: Path,
    fps: float,
    frame_step: int,
    codec: str,
    orientation_source: str,
    tool_from_camera_opencv_mm: np.ndarray,
    max_frames: int | None = None,
) -> int:
    if frame_step <= 0:
        raise ValueError("frame_step must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if len(codec) != 4:
        raise ValueError("The OpenCV video codec must contain exactly four characters")

    records_by_episode = read_episode_set(config["dataset_dir"], episode_indices)
    camera_poses = camera_pose_lookup(
        records_by_episode,
        orientation_source,
        tool_from_camera_opencv_mm,
    )
    records = [
        record
        for episode in episode_indices
        for record in records_by_episode[int(episode)][::frame_step]
    ]
    if max_frames is not None:
        records = records[:max_frames]
    if not records:
        raise ValueError("No frames selected")

    width, height = calibration.image_size
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.stem + ".tmp" + output_path.suffix)
    writer = cv2.VideoWriter(
        str(temporary_path),
        cv2.VideoWriter_fourcc(*codec),
        fps,
        (width * 3, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not create video: {temporary_path}")

    render_settings = config["render"]
    written = 0
    try:
        with MeshDepthRenderer(
            config["mesh_path"],
            calibration,
            render_settings["near_mm"],
            render_settings["far_mm"],
            render_settings["pixel_transform"],
        ) as renderer:
            for index, record in enumerate(records, start=1):
                source = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
                if source is None:
                    print(f"Skipping unreadable image: {record.image_path}")
                    continue
                real = undistort_image(source, calibration)
                manual_depth = renderer.render(
                    model_from_camera_pose(
                        manual_model_from_ndi,
                        camera_poses[(record.episode_index, record.frame_index)],
                    )
                )
                fine_depth = renderer.render(
                    model_from_camera_pose(
                        fine_model_from_ndi,
                        camera_poses[(record.episode_index, record.frame_index)],
                    )
                )
                header = (
                    f"episode {record.episode_index:04d} | "
                    f"frame {record.frame_index:06d}"
                )
                panels = [
                    _label(real, "real undistorted", header),
                    _label(
                        _colorize_inverse_depth(manual_depth, (height, width)),
                        "manual registration",
                    ),
                    _label(
                        _colorize_inverse_depth(fine_depth, (height, width)),
                        "fine registration",
                    ),
                ]
                writer.write(np.hstack(panels))
                written += 1
                if index == 1 or index % 100 == 0 or index == len(records):
                    print(f"Rendered {index}/{len(records)} frames")
    finally:
        writer.release()

    if written == 0:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError("No video frames were written")
    temporary_path.replace(output_path)
    return written


def _colorize_inverse_depth(
    depth: np.ndarray | None, image_shape: tuple[int, int]
) -> np.ndarray:
    if depth is None:
        return np.zeros((*image_shape, 3), dtype=np.uint8)
    valid = depth > 0
    inverse = np.zeros_like(depth, dtype=np.float32)
    inverse[valid] = 1.0 / depth[valid]
    normalized = robust_normalize(inverse, valid)
    return cv2.applyColorMap(
        (normalized * 255).astype(np.uint8), cv2.COLORMAP_MAGMA
    )


def _label(image: np.ndarray, label: str, header: str | None = None) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(
        result,
        label,
        (5, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if header:
        cv2.putText(
            result,
            header,
            (5, result.shape[0] - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render real/manual/fine registration comparison videos"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manual-result", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--frame-step", type=int, default=None)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional preview limit; omit for the formal full videos",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    registration_dir = ensure_output_dir(config)
    output_dir = args.output_dir or registration_dir / "videos"
    manual_path = args.manual_result or registration_dir / "registration_manual.json"
    _, manual = load_registration_result(
        manual_path,
        "deepoptics-manual-registration-v1",
        "T_model_from_ndi_after_manual_mm",
    )
    calibration = load_camera_calibration(config["camera_params_path"], config["image"])

    settings = config["visualization"]
    fps = float(args.fps if args.fps is not None else settings["fps"])
    frame_step = int(
        args.frame_step if args.frame_step is not None else settings["frame_step"]
    )
    codec = str(settings["codec"])

    fine_path = registration_dir / "registration_fine.json"
    fine_payload, fine = load_registration_result(
        fine_path,
        "deepoptics-fine-registration-v1",
        "T_model_from_ndi_final_mm",
    )
    if set(int(value) for value in fine_payload.get("episode_indices", [])) != set(
        config["episodes"]
    ):
        raise ValueError(f"Fine result episodes do not match config: {fine_path}")
    result_coordinates = fine_payload.get("coordinate_system", {})
    expected_source = config["coordinate_system"]["orientation_source"]
    if result_coordinates.get("orientation_source") != expected_source:
        raise ValueError(
            "Fine result uses a different orientation source; rerun fine "
            f"registration: {fine_path}"
        )
    expected_extrinsic = np.asarray(
        config["coordinate_system"]["T_tool_from_camera_opencv_mm"],
        dtype=np.float64,
    )
    result_extrinsic = np.asarray(
        result_coordinates.get("T_tool_from_camera_opencv_mm", []),
        dtype=np.float64,
    )
    if result_extrinsic.shape != (4, 4) or not np.allclose(
        result_extrinsic, expected_extrinsic, atol=1e-9
    ):
        raise ValueError(
            "Fine result uses a different tool-from-camera transform; rerun fine "
            f"registration: {fine_path}"
        )
    if (
        fine_payload.get("image_processing", {}).get("render_pixel_transform")
        != config["render"]["pixel_transform"]
    ):
        raise ValueError(
            "Fine result uses a different render pixel transform; rerun fine "
            f"registration: {fine_path}"
        )
    output_path = output_dir / "registration_comparison.mp4"
    frame_count = render_comparison_video(
        episode_indices=config["episodes"],
        config=config,
        calibration=calibration,
        manual_model_from_ndi=manual,
        fine_model_from_ndi=fine,
        output_path=output_path,
        fps=fps,
        frame_step=frame_step,
        codec=codec,
        orientation_source=expected_source,
        tool_from_camera_opencv_mm=expected_extrinsic,
        max_frames=args.max_frames,
    )
    print(f"Saved {frame_count}-frame comparison video: {output_path}")


if __name__ == "__main__":
    main()
