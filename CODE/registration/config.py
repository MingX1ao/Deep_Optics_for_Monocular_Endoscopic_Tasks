from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")
DEFAULT_COLLECTION_CONFIG_PATH = Path(__file__).with_name("collection_config.json")
EPISODE_DIRECTORY_PATTERN = re.compile(r"episode_(\d+)$")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    for key in (
        "dataset_dir",
        "mesh_path",
        "camera_params_path",
        "initial_registration_path",
        "output_dir",
    ):
        value = Path(config[key])
        config[key] = value if value.is_absolute() else PROJECT_ROOT / value

    manual_seed = config.get("manual_registration_seed_path")
    if manual_seed:
        seed_path = Path(manual_seed)
        config["manual_registration_seed_path"] = (
            seed_path if seed_path.is_absolute() else PROJECT_ROOT / seed_path
        )
    else:
        config["manual_registration_seed_path"] = None

    cache_value = config["fine"].get("huggingface_cache_dir")
    if cache_value:
        cache_dir = Path(cache_value)
        config["fine"]["huggingface_cache_dir"] = (
            cache_dir if cache_dir.is_absolute() else PROJECT_ROOT / cache_dir
        )

    config["episodes"] = discover_episode_indices(config["dataset_dir"])
    config["config_path"] = config_path
    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    required_files = (
        "mesh_path",
        "camera_params_path",
        "initial_registration_path",
    )
    for key in required_files:
        if not config[key].is_file():
            raise FileNotFoundError(f"Configured {key} does not exist: {config[key]}")
    if not config["dataset_dir"].is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {config['dataset_dir']}")

    image = config["image"]
    width = int(image["source_width"])
    height = int(image["source_height"])
    if width <= 0 or height <= 0:
        raise ValueError("image source dimensions must be positive")

    coordinates = config["coordinate_system"]
    if coordinates.get("orientation_source") != (
        "ndi_z_rotation_minimizing_with_tool_from_camera"
    ):
        raise ValueError("coordinate_system.orientation_source is unsupported")
    tool_from_camera = np.asarray(
        coordinates.get("T_tool_from_camera_opencv_mm"), dtype=np.float64
    )
    if tool_from_camera.shape != (4, 4):
        raise ValueError(
            "coordinate_system.T_tool_from_camera_opencv_mm must have shape (4, 4)"
        )
    if not np.all(np.isfinite(tool_from_camera)):
        raise ValueError("T_tool_from_camera_opencv_mm contains non-finite values")
    if not np.allclose(tool_from_camera[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("T_tool_from_camera_opencv_mm has an invalid last row")
    rotation = tool_from_camera[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8):
        raise ValueError("T_tool_from_camera_opencv_mm rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-8):
        raise ValueError("T_tool_from_camera_opencv_mm rotation determinant is not +1")

    if config["render"].get("pixel_transform") not in {"none", "rotate_180"}:
        raise ValueError(
            "render.pixel_transform must be one of: none, rotate_180"
        )

    if not config["episodes"]:
        raise ValueError(
            f"No episode_XXXX directories found in {config['dataset_dir']}"
        )


def discover_episode_indices(dataset_dir: str | Path) -> list[int]:
    root = Path(dataset_dir)
    episodes: list[int] = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        match = EPISODE_DIRECTORY_PATTERN.fullmatch(path.name)
        if match is not None:
            episodes.append(int(match.group(1)))
    if len(episodes) != len(set(episodes)):
        raise ValueError(f"Duplicate numeric episode directories found in {root}")
    return sorted(episodes)


def ensure_output_dir(config: dict[str, Any]) -> Path:
    output_dir = config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_collection_config(
    path: str | Path = DEFAULT_COLLECTION_CONFIG_PATH,
) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    for key in ("source_dataset_dir", "output_dir"):
        value = Path(config[key])
        config[key] = value if value.is_absolute() else PROJECT_ROOT / value
    config["config_path"] = config_path

    if not str(config.get("dataset_id", "")).strip():
        raise ValueError("collection dataset_id must not be empty")
    source_dir = config["source_dataset_dir"]
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Collection source dataset does not exist: {source_dir}")
    collected_episodes: list[int] = []
    cases = config.get("cases", {})
    if not cases:
        raise ValueError("collection cases must not be empty")
    for case_name, splits in cases.items():
        if set(splits) != {"train", "val"}:
            raise ValueError(f"Collection case {case_name!r} must define train and val")
        for split_name, episodes in splits.items():
            if not episodes:
                raise ValueError(f"Collection case {case_name!r} has an empty {split_name}")
            for episode in episodes:
                episode_index = int(episode)
                episode_dir = source_dir / f"episode_{episode_index:04d}"
                if not episode_dir.is_dir():
                    raise FileNotFoundError(f"Collection episode does not exist: {episode_dir}")
                collected_episodes.append(episode_index)
    if len(collected_episodes) != len(set(collected_episodes)):
        raise ValueError("An episode may occur only once in collection cases")
    return config
