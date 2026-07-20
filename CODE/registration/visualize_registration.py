from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_CONFIG_PATH, ensure_output_dir, load_config
from .data import (
    CameraCalibration,
    crop_then_undistort,
    camera_pose_lookup,
    load_camera_calibration,
    read_group_frames,
)
from .depth_estimation import robust_normalize
from .geometry import model_from_camera_pose
from .renderer import MeshDepthRenderer
from .results import load_matrix, read_json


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
    return payload, load_matrix(payload, matrix_key)


def render_group_video(
    *,
    group_name: str,
    episode_indices: list[int],
    config: dict[str, Any],
    calibration: CameraCalibration,
    manual_model_from_ndi: np.ndarray,
    fine_model_from_ndi: np.ndarray,
    output_path: Path,
    fps: float,
    frame_step: int,
    codec: str,
    handedness_axis: str,
    orientation_source: str,
    max_frames: int | None = None,
) -> int:
    if frame_step <= 0:
        raise ValueError("frame_step must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if len(codec) != 4:
        raise ValueError("The OpenCV video codec must contain exactly four characters")

    records_by_episode = read_group_frames(config["dataset_dir"], episode_indices)
    camera_poses = camera_pose_lookup(
        records_by_episode, handedness_axis, orientation_source
    )
    records = [
        record
        for episode in episode_indices
        for record in records_by_episode[int(episode)][::frame_step]
    ]
    if max_frames is not None:
        records = records[:max_frames]
    if not records:
        raise ValueError(f"No frames selected for {group_name}")

    width, height = calibration.crop_size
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
        ) as renderer:
            for index, record in enumerate(records, start=1):
                source = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
                if source is None:
                    print(f"Skipping unreadable image: {record.image_path}")
                    continue
                real = crop_then_undistort(source, calibration)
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
                    f"{group_name} | episode {record.episode_index:04d} | "
                    f"frame {record.frame_index:06d}"
                )
                panels = [
                    _label(real, "real crop + undistort", header),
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
                    print(f"{group_name}: rendered {index}/{len(records)} frames")
    finally:
        writer.release()

    if written == 0:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"No video frames were written for {group_name}")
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
    parser.add_argument(
        "--group",
        action="append",
        default=None,
        help="Episode key from config.json; repeat for multiple episodes (default: all)",
    )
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

    selected_groups = args.group or list(config["groups"])
    unknown = set(selected_groups).difference(config["groups"])
    if unknown:
        raise ValueError(f"Unknown registration groups: {sorted(unknown)}")
    settings = config["visualization"]
    fps = float(args.fps if args.fps is not None else settings["fps"])
    frame_step = int(
        args.frame_step if args.frame_step is not None else settings["frame_step"]
    )
    codec = str(settings["codec"])

    for group_name in selected_groups:
        fine_path = registration_dir / f"registration_fine_{group_name}.json"
        fine_payload, fine = load_registration_result(
            fine_path,
            "deepoptics-fine-registration-v4-initial-segments",
            "T_model_from_ndi_final_mm",
        )
        if fine_payload.get("group_name") != group_name:
            raise ValueError(f"Fine result group mismatch: {fine_path}")
        result_coordinates = fine_payload.get("coordinate_system", {})
        expected_axis = config["coordinate_system"]["handedness_reflection_axis"]
        if result_coordinates.get("handedness_reflection_axis") != expected_axis:
            raise ValueError(
                f"Fine result was not generated with the configured {expected_axis!r}-axis "
                f"handedness conversion; rerun fine registration: {fine_path}"
            )
        expected_source = config["coordinate_system"]["orientation_source"]
        if result_coordinates.get("orientation_source") != expected_source:
            raise ValueError(
                "Fine result uses a different orientation source; rerun fine "
                f"registration: {fine_path}"
            )
        if result_coordinates.get("motor_rotation_used") is not False:
            raise ValueError(
                "Fine result uses motor rotation; rerun "
                f"fine registration: {fine_path}"
            )
        output_path = output_dir / f"registration_comparison_{group_name}.mp4"
        frame_count = render_group_video(
            group_name=group_name,
            episode_indices=config["groups"][group_name],
            config=config,
            calibration=calibration,
            manual_model_from_ndi=manual,
            fine_model_from_ndi=fine,
            output_path=output_path,
            fps=fps,
            frame_step=frame_step,
            codec=codec,
            handedness_axis=config["coordinate_system"][
                "handedness_reflection_axis"
            ],
            orientation_source=expected_source,
            max_frames=args.max_frames,
        )
        print(f"Saved {frame_count}-frame comparison video: {output_path}")


if __name__ == "__main__":
    main()
