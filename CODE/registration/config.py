from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    for key in (
        "dataset_dir",
        "mesh_path",
        "camera_params_path",
        "initial_registration_path",
        "manual_registration_seed_path",
        "output_dir",
    ):
        value = Path(config[key])
        config[key] = value if value.is_absolute() else PROJECT_ROOT / value

    cache_value = config["fine"].get("huggingface_cache_dir")
    if cache_value:
        cache_dir = Path(cache_value)
        config["fine"]["huggingface_cache_dir"] = (
            cache_dir if cache_dir.is_absolute() else PROJECT_ROOT / cache_dir
        )

    config["config_path"] = config_path
    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    required_files = (
        "mesh_path",
        "camera_params_path",
        "initial_registration_path",
        "manual_registration_seed_path",
    )
    for key in required_files:
        if not config[key].is_file():
            raise FileNotFoundError(f"Configured {key} does not exist: {config[key]}")
    if not config["dataset_dir"].is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {config['dataset_dir']}")

    image = config["image"]
    crop_size = int(image["crop_size"])
    width = int(image["source_width"])
    height = int(image["source_height"])
    if crop_size <= 0 or crop_size > min(width, height):
        raise ValueError("image.crop_size must fit inside the source image")
    if (width - crop_size) % 2 or (height - crop_size) % 2:
        raise ValueError("The configured center crop must have integral pixel offsets")

    coordinates = config["coordinate_system"]
    if coordinates.get("orientation_source") != "handedness_corrected_ndi":
        raise ValueError("coordinate_system.orientation_source is unsupported")

    episode_ids = [episode for group in config["groups"].values() for episode in group]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("An episode may belong to only one fine-registration group")
    for episode in episode_ids:
        episode_dir = config["dataset_dir"] / f"episode_{int(episode):04d}"
        if not episode_dir.is_dir():
            raise FileNotFoundError(f"Configured episode does not exist: {episode_dir}")


def ensure_output_dir(config: dict[str, Any]) -> Path:
    output_dir = config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
