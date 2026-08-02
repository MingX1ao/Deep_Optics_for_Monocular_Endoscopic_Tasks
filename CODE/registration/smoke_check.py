from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_CONFIG_PATH, load_config
from .data import (
    undistort_image,
    camera_pose_lookup,
    load_camera_calibration,
    read_episode_set,
)
from .geometry import load_initial_model_from_ndi, model_from_camera_pose
from .renderer import MeshDepthRenderer


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate registration inputs without a GUI")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    config = load_config(args.config)
    calibration = load_camera_calibration(
        config["camera_params_path"], config["image"]
    )
    initial, metadata = load_initial_model_from_ndi(
        config["initial_registration_path"]
    )
    print(
        "Initial rigid transform determinant: "
        f"{float(np.linalg.det(initial[:3, :3])):.6f}"
    )
    print(f"Initial calibration pair count: {metadata.get('pair_count', 'unknown')}")
    print(f"Image size: {calibration.image_size}")
    print(f"Principal point: {tuple(calibration.intrinsic[:2, 2])}")

    total = 0
    first_camera_pose = None
    records = read_episode_set(config["dataset_dir"], config["episodes"])
    coordinates = config["coordinate_system"]
    camera_poses = camera_pose_lookup(
        records,
        coordinates["handedness_reflection_axis"],
        coordinates["orientation_source"],
        coordinates["T_tool_from_camera_opencv_mm"],
    )
    for episode_index in config["episodes"]:
        episode_records = records[episode_index]
        count = len(episode_records)
        total += count
        first = episode_records[0]
        processed = undistort_image(
            cv2.imread(str(first.image_path), cv2.IMREAD_COLOR), calibration
        )
        expected_width, expected_height = calibration.image_size
        if processed.shape != (expected_height, expected_width, 3):
            raise ValueError(f"Unexpected processed image shape: {processed.shape}")
        if first_camera_pose is None:
            first_camera_pose = camera_poses[(first.episode_index, first.frame_index)]
        print(f"episode_{episode_index:04d}: synchronized_frames={count}")
    render_settings = config["render"]
    with MeshDepthRenderer(
        config["mesh_path"],
        calibration,
        render_settings["near_mm"],
        render_settings["far_mm"],
    ) as renderer:
        depth = renderer.render(model_from_camera_pose(initial, first_camera_pose))
    if depth is None:
        raise RuntimeError("The fused-pose depth render is empty")
    print(f"Selected-pose rendered pixels: {np.count_nonzero(depth > 0)}")
    print(f"Total synchronized frames: {total}")
    print("Registration input smoke check passed.")


if __name__ == "__main__":
    main()
