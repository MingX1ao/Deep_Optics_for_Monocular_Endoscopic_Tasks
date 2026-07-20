from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_CONFIG_PATH, load_config
from .data import (
    FrameRecord,
    camera_pose_lookup,
    crop_then_undistort,
    load_camera_calibration,
    read_group_frames,
)
from .geometry import model_from_camera_pose
from .renderer import MeshDepthRenderer
from .results import load_matrix, read_json, timestamp_utc, write_json


COLLECTION_FORMAT = "deepoptics-registered-rgb-depth-v1"
FINE_RESULT_FORMAT = "deepoptics-fine-registration-v4-initial-segments"


def _fine_result_path(config: dict[str, Any], episode_index: int) -> Path:
    return config["output_dir"] / f"registration_fine_episode_{episode_index:04d}.json"


def _load_episode_registration(
    config: dict[str, Any], episode_index: int
) -> tuple[Path, np.ndarray]:
    path = _fine_result_path(config, episode_index)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing fine registration for episode {episode_index}: {path}"
        )
    payload = read_json(path)
    if payload.get("format") != FINE_RESULT_FORMAT:
        raise ValueError(f"Unsupported fine registration format: {path}")
    if payload.get("status") != "complete":
        raise ValueError(f"Fine registration is not complete: {path}")
    if [int(value) for value in payload.get("episode_indices", [])] != [episode_index]:
        raise ValueError(f"Fine registration does not belong to episode {episode_index}: {path}")
    return path, load_matrix(payload, "T_model_from_ndi_final_mm")


def _prepare_split_dir(path: Path) -> tuple[Path, Path]:
    image_dir = path / "images"
    depth_dir = path / "depths"
    image_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    return image_dir, depth_dir


def _prepare_staging_dir(output_dir: Path) -> Path:
    staging_dir = output_dir.with_name(f".{output_dir.name}.tmp")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {output_dir}")
    if staging_dir.exists():
        raise FileExistsError(
            f"A previous incomplete collection exists: {staging_dir}"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir()
    return staging_dir


def _split_config(
    case_name: str, split_name: str, episodes: list[int], crop_size: tuple[int, int]
) -> dict[str, Any]:
    width, height = crop_size
    return {
        "format": COLLECTION_FORMAT,
        "data_keys": {
            "case_id": case_name,
            "dataset_id": "0719_registered",
            "dataset_split": split_name,
        },
        "resolution": {"height": height, "width": width},
        "depth": {
            "storage": "float32 numpy array",
            "unit": "millimeter",
            "invalid_value": 0.0,
        },
        "source_episodes": episodes,
    }


def _ordered_records(
    records_by_episode: dict[int, list[FrameRecord]], episodes: list[int]
) -> list[FrameRecord]:
    return [record for episode in episodes for record in records_by_episode[episode]]


def collect_dataset(
    config: dict[str, Any], output_dir: Path, dry_run: bool = False
) -> dict[str, dict[str, int]]:
    collection = config.get("collection")
    if not collection:
        raise ValueError("Registration config does not define a collection block")

    calibration = load_camera_calibration(config["camera_params_path"], config["image"])
    coordinates = config["coordinate_system"]
    all_episodes = sorted(
        {
            int(episode)
            for splits in collection["cases"].values()
            for episodes in splits.values()
            for episode in episodes
        }
    )
    source_dataset_dir = collection["source_dataset_dir"]
    records_by_episode = read_group_frames(source_dataset_dir, all_episodes)
    camera_poses = camera_pose_lookup(
        records_by_episode,
        coordinates["handedness_reflection_axis"],
        coordinates["orientation_source"],
    )
    registrations = {
        episode: _load_episode_registration(config, episode)
        for episode in all_episodes
    }
    counts = {
        case_name: {
            split_name: sum(len(records_by_episode[int(ep)]) for ep in episodes)
            for split_name, episodes in splits.items()
        }
        for case_name, splits in collection["cases"].items()
    }
    if dry_run:
        return counts

    staging_dir = _prepare_staging_dir(output_dir)
    with MeshDepthRenderer(
        config["mesh_path"],
        calibration,
        near_mm=config["render"]["near_mm"],
        far_mm=config["render"]["far_mm"],
    ) as renderer:
        for case_name, splits in collection["cases"].items():
            for split_name, configured_episodes in splits.items():
                episodes = [int(episode) for episode in configured_episodes]
                split_dir = staging_dir / case_name / split_name
                image_dir, depth_dir = _prepare_split_dir(split_dir)
                split_config = _split_config(
                    case_name, split_name, episodes, calibration.crop_size
                )
                write_json(split_dir / "config.yml", split_config)
                samples: list[dict[str, Any]] = []
                split_records = _ordered_records(records_by_episode, episodes)
                print(
                    f"Collecting {case_name}/{split_name}: "
                    f"{len(split_records)} frames"
                )

                for output_index, record in enumerate(split_records):
                    source = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
                    if source is None:
                        raise FileNotFoundError(f"Failed to read RGB image: {record.image_path}")
                    image = crop_then_undistort(source, calibration)
                    registration_path, model_from_ndi = registrations[record.episode_index]
                    model_from_camera = model_from_camera_pose(
                        model_from_ndi,
                        camera_poses[(record.episode_index, record.frame_index)],
                    )
                    depth = renderer.render(model_from_camera)
                    if depth is None:
                        raise RuntimeError(
                            "Rendered depth is empty for "
                            f"episode {record.episode_index} frame {record.frame_index}"
                        )
                    depth = np.asarray(depth, dtype=np.float32)
                    depth[~np.isfinite(depth) | (depth <= 0)] = 0.0

                    stem = f"frame_{output_index:06d}"
                    image_path = image_dir / f"{stem}.png"
                    depth_path = depth_dir / f"{stem}.npy"
                    if not cv2.imwrite(str(image_path), image):
                        raise OSError(f"Failed to write RGB image: {image_path}")
                    np.save(depth_path, depth, allow_pickle=False)
                    samples.append(
                        {
                            "sample_id": stem,
                            "episode_index": record.episode_index,
                            "source_frame_index": record.frame_index,
                            "source_image_path": str(record.image_path),
                            "camera_timestamp_ns": record.camera_timestamp_ns,
                            "sync_delta_ms": record.sync_delta_ms,
                            "registration_path": str(registration_path),
                            "valid_depth_pixels": int(np.count_nonzero(depth)),
                        }
                    )
                    completed = output_index + 1
                    if completed % 50 == 0 or completed == len(split_records):
                        print(
                            f"  {case_name}/{split_name}: "
                            f"{completed}/{len(split_records)}"
                        )

                write_json(
                    split_dir / "metadata.json",
                    {
                        "format": COLLECTION_FORMAT,
                        "status": "complete",
                        "created_at_utc": timestamp_utc(),
                        "config": split_config,
                        "registration_config_path": str(config["config_path"]),
                        "registration_dataset_dir": str(config["dataset_dir"]),
                        "source_dataset_dir": str(source_dataset_dir),
                        "mesh_path": str(config["mesh_path"]),
                        "camera_params_path": str(config["camera_params_path"]),
                        "image_processing": {
                            "operation_order": ["center_crop", "undistort"],
                            "source_size": list(calibration.source_size),
                            "crop_origin_xy": list(calibration.crop_origin),
                            "crop_size": list(calibration.crop_size),
                            "K_opencv_after_crop": calibration.intrinsic_crop.tolist(),
                            "distortion_k1_k2_p1_p2_k3": calibration.distortion.tolist(),
                        },
                        "registrations": {
                            f"episode_{episode:04d}": {
                                "path": str(registrations[episode][0]),
                                "T_model_from_ndi_final_mm": registrations[
                                    episode
                                ][1].tolist(),
                            }
                            for episode in episodes
                        },
                        "frame_count": len(samples),
                        "samples": samples,
                    },
                )
    staging_dir.replace(output_dir)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect paired registered RGB images and virtual depth maps"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override collection.output_dir from the registration config",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print split counts without rendering or writing",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else config["collection"]["output_dir"]
    )
    counts = collect_dataset(config, output_dir, dry_run=args.dry_run)
    for case_name, splits in counts.items():
        print(
            f"{case_name}: "
            + ", ".join(f"{name}={count}" for name, count in splits.items())
        )
    if not args.dry_run:
        print(f"Saved registered dataset: {output_dir}")


if __name__ == "__main__":
    main()
