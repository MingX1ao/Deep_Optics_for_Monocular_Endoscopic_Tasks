from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DEFAULT_CONFIG_PATH, ensure_output_dir, load_config
from .data import (
    CameraCalibration,
    FrameRecord,
    crop_then_undistort,
    camera_pose_lookup,
    load_camera_calibration,
    read_group_frames,
)
from .depth_estimation import RelativeDepthEstimator, robust_normalize
from .geometry import (
    correction_matrix,
    matrix_to_list,
    model_from_camera_pose,
    validate_rigid_transform,
)
from .renderer import MeshDepthRenderer
from .results import MATRIX_CONVENTION, load_matrix, read_json, timestamp_utc, write_json


@dataclass(frozen=True)
class KeyframeObservation:
    record: FrameRecord
    ndi_from_camera: np.ndarray
    image_bgr: np.ndarray
    relative_depth: np.ndarray
    valid_mask: np.ndarray
    gradient_x: np.ndarray
    gradient_y: np.ndarray
    gradient_magnitude: np.ndarray


def select_keyframes(
    records_by_episode: dict[int, list[FrameRecord]],
    calibration: CameraCalibration,
    settings: dict[str, Any],
) -> list[tuple[FrameRecord, np.ndarray]]:
    selected: list[tuple[FrameRecord, np.ndarray]] = []
    count = int(settings["per_episode"])
    max_sync = float(settings["max_abs_sync_ms"])
    min_mean = float(settings["min_mean_intensity"])
    max_mean = float(settings["max_mean_intensity"])

    for episode, all_records in records_by_episode.items():
        candidates = [
            record
            for record in all_records
            if abs(record.sync_delta_ms) <= max_sync and record.image_path.is_file()
        ]
        if len(candidates) < count:
            raise ValueError(
                f"Episode {episode:04d} has only {len(candidates)} frames after sync filtering"
            )
        targets = np.linspace(0, len(candidates) - 1, count)
        used: set[int] = set()
        for target in targets:
            order = sorted(range(len(candidates)), key=lambda index: abs(index - target))
            choice = None
            for index in order:
                if index in used:
                    continue
                record = candidates[index]
                source = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
                if source is None:
                    continue
                processed = crop_then_undistort(source, calibration)
                mean_intensity = float(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY).mean())
                if min_mean <= mean_intensity <= max_mean:
                    choice = (index, record, processed)
                    break
            if choice is None:
                raise ValueError(f"Could not select a valid keyframe in episode {episode:04d}")
            used.add(choice[0])
            selected.append((choice[1], choice[2]))
    return selected


def prepare_observations(
    selected: list[tuple[FrameRecord, np.ndarray]],
    camera_poses: dict[tuple[int, int], np.ndarray],
    estimator: RelativeDepthEstimator,
    cache_dir: Path,
    settings: dict[str, Any],
) -> list[KeyframeObservation]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    observations: list[KeyframeObservation] = []
    for index, (record, image) in enumerate(selected, start=1):
        cache_path = cache_dir / (
            f"episode_{record.episode_index:04d}_frame_{record.frame_index:06d}.npy"
        )
        if cache_path.is_file():
            relative_depth = np.load(cache_path).astype(np.float32)
        else:
            print(
                f"Estimating relative depth {index}/{len(selected)}: "
                f"episode {record.episode_index:04d} frame {record.frame_index:06d}"
            )
            relative_depth = estimator.estimate(image).astype(np.float32)
            np.save(cache_path, relative_depth)
        if relative_depth.shape != image.shape[:2]:
            raise ValueError(f"Cached depth has incorrect shape: {cache_path}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        valid = (
            (gray >= int(settings["dark_threshold"]))
            & (gray <= int(settings["specular_threshold"]))
        )
        normalized = robust_normalize(relative_depth, valid)
        smoothed = cv2.GaussianBlur(normalized, (5, 5), 1.2)
        gradient_x = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gradient_x, gradient_y)
        observations.append(
            KeyframeObservation(
                record=record,
                ndi_from_camera=camera_poses[
                    (record.episode_index, record.frame_index)
                ],
                image_bgr=image,
                relative_depth=normalized,
                valid_mask=valid,
                gradient_x=gradient_x,
                gradient_y=gradient_y,
                gradient_magnitude=magnitude,
            )
        )
    return observations


class GroupObjective:
    def __init__(
        self,
        observations: list[KeyframeObservation],
        renderer: MeshDepthRenderer,
        manual_model_from_ndi: np.ndarray,
        pivot_model_mm: np.ndarray,
        settings: dict[str, Any],
    ) -> None:
        self.observations = observations
        self.renderer = renderer
        self.manual = validate_rigid_transform(manual_model_from_ndi)
        self.pivot = np.asarray(pivot_model_mm, dtype=np.float64)
        self.settings = settings
        self.evaluation_count = 0

    def physical_parameters(self, normalized: np.ndarray) -> np.ndarray:
        normalized = np.asarray(normalized, dtype=np.float64)
        scales = np.array(
            [float(self.settings["translation_scale_mm"])] * 3
            + [float(self.settings["rotation_scale_deg"])] * 3
        )
        return normalized * scales

    def matrix_for(self, normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        physical = self.physical_parameters(normalized)
        correction = correction_matrix(physical, self.pivot)
        final = correction @ self.manual
        return physical, correction, final

    def __call__(self, normalized: np.ndarray) -> float:
        _, _, model_from_ndi = self.matrix_for(normalized)
        losses = [
            self.frame_loss(observation, model_from_ndi)
            for observation in self.observations
        ]
        self.evaluation_count += 1
        return float(np.mean(losses))

    def frame_loss(
        self,
        observation: KeyframeObservation,
        model_from_ndi: np.ndarray,
    ) -> float:
        model_from_camera = model_from_camera_pose(
            model_from_ndi,
            observation.ndi_from_camera,
        )
        rendered = self.renderer.render(model_from_camera)
        if rendered is None:
            return 3.0
        render_mask = rendered > 0
        pixel_count = int(np.count_nonzero(render_mask))
        minimum_pixels = int(self.settings["minimum_rendered_pixels"])
        if pixel_count < minimum_pixels:
            return 2.0 + (minimum_pixels - pixel_count) / max(minimum_pixels, 1)
        minimum_depth = float(rendered[render_mask].min())
        if minimum_depth < float(self.settings["near_collision_mm"]):
            return 2.5

        inverse_depth = np.zeros_like(rendered)
        inverse_depth[render_mask] = 1.0 / rendered[render_mask]
        inverse_depth = robust_normalize(inverse_depth, render_mask)
        inverse_depth = cv2.GaussianBlur(inverse_depth, (5, 5), 1.2)
        combined = render_mask & observation.valid_mask
        if np.count_nonzero(combined) < minimum_pixels:
            return 2.0

        correlation = _masked_correlation(
            observation.relative_depth, inverse_depth, combined
        )
        render_gx = cv2.Sobel(inverse_depth, cv2.CV_32F, 1, 0, ksize=3)
        render_gy = cv2.Sobel(inverse_depth, cv2.CV_32F, 0, 1, ksize=3)
        render_magnitude = cv2.magnitude(render_gx, render_gy)
        gradient_similarity = _gradient_similarity(
            observation, render_gx, render_gy, render_magnitude, combined
        )
        coverage = np.count_nonzero(combined) / max(
            np.count_nonzero(observation.valid_mask), 1
        )
        correlation_loss = 0.5 * (1.0 - correlation)
        gradient_loss = 0.5 * (1.0 - gradient_similarity)
        coverage_loss = max(0.0, 0.65 - coverage) / 0.65
        return float(0.55 * correlation_loss + 0.35 * gradient_loss + 0.10 * coverage_loss)


def _masked_correlation(first: np.ndarray, second: np.ndarray, mask: np.ndarray) -> float:
    x = first[mask].astype(np.float64)
    y = second[mask].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator < 1e-8:
        return -1.0
    return float(np.clip(np.dot(x, y) / denominator, -1.0, 1.0))


def _gradient_similarity(
    observation: KeyframeObservation,
    render_gx: np.ndarray,
    render_gy: np.ndarray,
    render_magnitude: np.ndarray,
    mask: np.ndarray,
) -> float:
    if np.count_nonzero(mask) < 100:
        return -1.0
    real_threshold = np.percentile(observation.gradient_magnitude[mask], 70)
    render_threshold = np.percentile(render_magnitude[mask], 70)
    strong = (
        mask
        & (observation.gradient_magnitude >= real_threshold)
        & (render_magnitude >= render_threshold)
    )
    if np.count_nonzero(strong) < 50:
        return -1.0
    dot = observation.gradient_x * render_gx + observation.gradient_y * render_gy
    denominator = observation.gradient_magnitude * render_magnitude + 1e-8
    cosine = dot / denominator
    return float(np.clip(np.mean(cosine[strong]), -1.0, 1.0))


def run_group(
    group_name: str,
    episode_indices: list[int],
    config: dict[str, Any],
    calibration: CameraCalibration,
    manual_payload: dict[str, Any],
    estimator: RelativeDepthEstimator,
) -> Path:
    import cma

    output_dir = ensure_output_dir(config)
    records = read_group_frames(config["dataset_dir"], episode_indices)
    coordinates = config["coordinate_system"]
    camera_poses = camera_pose_lookup(
        records,
        coordinates["handedness_reflection_axis"],
        coordinates["orientation_source"],
    )
    selected = select_keyframes(records, calibration, config["keyframes"])
    observations = prepare_observations(
        selected,
        camera_poses,
        estimator,
        output_dir / "relative_depth_cache",
        config["fine"],
    )
    manual = load_matrix(manual_payload, "T_model_from_ndi_after_manual_mm")
    pivot = np.asarray(manual_payload["pivot_model_mm"], dtype=np.float64)
    render_settings = config["render"]

    with MeshDepthRenderer(
        config["mesh_path"],
        calibration,
        render_settings["near_mm"],
        render_settings["far_mm"],
    ) as renderer:
        objective = GroupObjective(
            observations,
            renderer,
            manual,
            pivot,
            config["fine"],
        )
        fine = config["fine"]
        translation_normalized_bound = float(fine["translation_bound_mm"]) / float(
            fine["translation_scale_mm"]
        )
        rotation_normalized_bound = float(fine["rotation_bound_deg"]) / float(
            fine["rotation_scale_deg"]
        )
        bounds = [translation_normalized_bound] * 3 + [rotation_normalized_bound] * 3
        options = {
            "bounds": [[-value for value in bounds], bounds],
            "maxiter": int(fine["max_iterations"]),
            "popsize": int(fine["population_size"]),
            "seed": int(fine["seed"]),
            "verb_disp": 1,
            "verbose": 1,
        }
        optimizer = cma.CMAEvolutionStrategy(
            np.zeros(6, dtype=np.float64), float(fine["sigma0"]), options
        )
        generation = 0
        while not optimizer.stop():
            candidates = optimizer.ask()
            losses = [objective(candidate) for candidate in candidates]
            optimizer.tell(candidates, losses)
            optimizer.disp()
            generation += 1
            _write_group_result(
                output_dir / f"registration_fine_{group_name}.progress.json",
                group_name,
                episode_indices,
                config,
                calibration,
                manual,
                objective,
                np.asarray(optimizer.result.xbest),
                float(optimizer.result.fbest),
                generation,
                complete=False,
                keyframes=observations,
            )

        best = np.asarray(optimizer.result.xbest)
        best_loss = float(optimizer.result.fbest)
        final_path = output_dir / f"registration_fine_{group_name}.json"
        _write_group_result(
            final_path,
            group_name,
            episode_indices,
            config,
            calibration,
            manual,
            objective,
            best,
            best_loss,
            generation,
            complete=True,
            keyframes=observations,
        )
        _, _, final_matrix = objective.matrix_for(best)
        _save_diagnostics(
            output_dir / f"diagnostics_{group_name}",
            observations,
            renderer,
            manual,
            final_matrix,
        )
    return final_path


def _write_group_result(
    path: Path,
    group_name: str,
    episode_indices: list[int],
    config: dict[str, Any],
    calibration: CameraCalibration,
    manual: np.ndarray,
    objective: GroupObjective,
    normalized: np.ndarray,
    loss: float,
    generation: int,
    complete: bool,
    keyframes: list[KeyframeObservation],
) -> None:
    physical, correction, final = objective.matrix_for(normalized)
    payload = {
        "format": "deepoptics-fine-registration-v4-initial-segments",
        "status": "complete" if complete else "in_progress",
        "updated_at_utc": timestamp_utc(),
        "config_path": str(config["config_path"]),
        "group_name": group_name,
        "episode_indices": episode_indices,
        "matrix_convention": MATRIX_CONVENTION,
        "translation_unit": "millimeter",
        "scale_optimized": False,
        "coordinate_system": {
            "tool_is_camera": config["coordinate_system"]["tool_is_camera"],
            "handedness_reflection_axis": config["coordinate_system"][
                "handedness_reflection_axis"
            ],
            "rotation_conversion": "R_corrected = S_axis @ R_ndi @ S_axis",
            "translation_conversion": "unchanged",
            "orientation_source": config["coordinate_system"]["orientation_source"],
            "position_offset_validation": config["coordinate_system"].get(
                "position_offset_validation"
            ),
            "motor_rotation_used": False,
        },
        "trajectory_selection": {
            "dataset_dir": str(config["dataset_dir"]),
            "manifest": str(config["dataset_dir"] / "selection_manifest.json"),
        },
        "correction_composition": (
            "T_model_from_ndi_final_mm = T_fine_correction_in_model_frame_mm "
            "@ T_model_from_ndi_after_manual_mm"
        ),
        "image_processing": {
            "operation_order": ["center_crop", "undistort", "depth_estimation"],
            "source_size": list(calibration.source_size),
            "crop_origin_xy": list(calibration.crop_origin),
            "crop_size": list(calibration.crop_size),
            "K_opencv_after_crop": calibration.intrinsic_crop.tolist(),
            "distortion_k1_k2_p1_p2_k3": calibration.distortion.tolist(),
        },
        "optimization": {
            "generation": generation,
            "evaluation_count": objective.evaluation_count,
            "best_loss": loss,
            "normalized_parameters": normalized.tolist(),
            "physical_parameters_tx_ty_tz_mm_rx_ry_rz_deg": physical.tolist(),
        },
        "keyframes": [
            {
                "episode_index": item.record.episode_index,
                "frame_index": item.record.frame_index,
                "image_path": str(item.record.image_path),
                "sync_delta_ms": item.record.sync_delta_ms,
            }
            for item in keyframes
        ],
        "pivot_model_mm": objective.pivot.tolist(),
        "T_model_from_ndi_after_manual_mm": matrix_to_list(manual),
        "T_fine_correction_in_model_frame_mm": matrix_to_list(correction),
        "T_model_from_ndi_final_mm": matrix_to_list(final),
    }
    write_json(path, payload)


def _save_diagnostics(
    output_dir: Path,
    observations: list[KeyframeObservation],
    renderer: MeshDepthRenderer,
    manual: np.ndarray,
    final: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for observation in observations:
        before = renderer.render(
            model_from_camera_pose(
                manual, observation.ndi_from_camera
            )
        )
        after = renderer.render(
            model_from_camera_pose(
                final, observation.ndi_from_camera
            )
        )
        panels = [
            _label(observation.image_bgr, "real crop + undistort"),
            _label(_colorize(observation.relative_depth), "relative depth"),
            _label(
                _colorize_inverse_depth(before, observation.image_bgr.shape[:2]),
                "manual render",
            ),
            _label(
                _colorize_inverse_depth(after, observation.image_bgr.shape[:2]),
                "fine render",
            ),
        ]
        combined = np.hstack(panels)
        path = output_dir / (
            f"episode_{observation.record.episode_index:04d}_"
            f"frame_{observation.record.frame_index:06d}.png"
        )
        cv2.imwrite(str(path), combined)


def _colorize(values: np.ndarray) -> np.ndarray:
    normalized = robust_normalize(values)
    return cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)


def _colorize_inverse_depth(
    depth: np.ndarray | None, image_shape: tuple[int, int]
) -> np.ndarray:
    if depth is None:
        return np.zeros((*image_shape, 3), dtype=np.uint8)
    mask = depth > 0
    inverse = np.zeros_like(depth)
    inverse[mask] = 1.0 / depth[mask]
    return _colorize(robust_normalize(inverse, mask))


def _label(image: np.ndarray, label: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(
        result, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run independent rigid fine registration per episode"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manual-result", type=Path, default=None)
    parser.add_argument(
        "--group", action="append", default=None,
        help="Episode key from config.json; repeat to run more than one (default: all)",
    )
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = ensure_output_dir(config)
    manual_path = args.manual_result or output_dir / "registration_manual.json"
    if not manual_path.is_file():
        raise FileNotFoundError(
            f"Manual registration is required before fine registration: {manual_path}"
        )
    manual_payload = read_json(manual_path)
    if manual_payload.get("format") != "deepoptics-manual-registration-v1":
        raise ValueError(f"Unsupported manual registration file: {manual_path}")
    calibration = load_camera_calibration(config["camera_params_path"], config["image"])

    selected_groups = args.group or list(config["groups"])
    unknown = set(selected_groups).difference(config["groups"])
    if unknown:
        raise ValueError(f"Unknown registration groups: {sorted(unknown)}")
    estimator = RelativeDepthEstimator(
        config["fine"]["model_id"],
        config["fine"]["huggingface_cache_dir"],
        local_files_only=args.local_files_only,
    )
    for group_name in selected_groups:
        result = run_group(
            group_name,
            config["groups"][group_name],
            config,
            calibration,
            manual_payload,
            estimator,
        )
        print(f"Saved fine registration: {result}")


if __name__ == "__main__":
    main()
