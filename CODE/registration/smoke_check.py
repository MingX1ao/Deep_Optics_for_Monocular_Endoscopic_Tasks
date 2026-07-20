from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_CONFIG_PATH, load_config
from .data import (
    crop_then_undistort,
    camera_pose_lookup,
    load_camera_calibration,
    read_group_frames,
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
    print(f"Crop origin: {calibration.crop_origin}")
    print(f"Crop size: {calibration.crop_size}")
    print(f"Cropped principal point: {tuple(calibration.intrinsic_crop[:2, 2])}")

    total = 0
    first_camera_pose = None
    for group_name, episode_indices in config["groups"].items():
        records = read_group_frames(config["dataset_dir"], episode_indices)
        coordinates = config["coordinate_system"]
        camera_poses = camera_pose_lookup(
            records,
            coordinates["handedness_reflection_axis"],
            coordinates["orientation_source"],
        )
        count = sum(len(items) for items in records.values())
        total += count
        first = records[episode_indices[0]][0]
        processed = crop_then_undistort(
            cv2.imread(str(first.image_path), cv2.IMREAD_COLOR), calibration
        )
        if processed.shape != (200, 200, 3):
            raise ValueError(f"Unexpected processed image shape: {processed.shape}")
        if first_camera_pose is None:
            first_camera_pose = camera_poses[(first.episode_index, first.frame_index)]
        print(f"{group_name}: episodes={episode_indices}, synchronized_frames={count}")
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
