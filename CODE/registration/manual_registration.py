from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

from .config import DEFAULT_CONFIG_PATH, ensure_output_dir, load_config
from .data import FrameRecord, camera_pose_lookup, read_episode_set
from .geometry import (
    correction_parameters,
    correction_matrix,
    load_initial_model_from_ndi,
    transform_points,
)
from .results import (
    MATRIX_CONVENTION,
    load_matrix,
    manual_result_payload,
    read_json,
    write_json,
)


class ManualRegistration:
    def __init__(
        self, config: dict, output_path: Path, resume_path: Path | None = None
    ) -> None:
        self.config = config
        self.output_path = output_path
        self.initial, _ = load_initial_model_from_ndi(
            config["initial_registration_path"]
        )
        self.resume_path = resume_path
        self.session_start = self.initial
        self.previous_correction = np.eye(4, dtype=np.float64)
        if resume_path is not None:
            self._load_resume_result(resume_path)
        self.parameters = np.zeros(6, dtype=np.float64)
        self.translation_step = float(config["manual"]["translation_step_mm"])
        self.rotation_step = float(config["manual"]["rotation_step_deg"])

        mesh = o3d.io.read_triangle_mesh(str(config["mesh_path"]), enable_post_processing=True)
        if mesh.is_empty():
            raise ValueError(f"Failed to load mesh: {config['mesh_path']}")
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.72, 0.72, 0.72])
        self.mesh = mesh
        self.pivot = np.asarray(mesh.get_axis_aligned_bounding_box().get_center())

        records_by_episode = read_episode_set(
            config["dataset_dir"], config["episodes"]
        )
        coordinates = config["coordinate_system"]
        camera_poses = camera_pose_lookup(
            records_by_episode,
            coordinates["orientation_source"],
            coordinates["T_tool_from_camera_opencv_mm"],
        )
        sample_count = int(config["manual"]["frame_sample_count"])
        self.sampled_records = self._sample_records(records_by_episode, sample_count)
        self.base_trajectory_points = np.vstack(
            [
                (
                    self.session_start
                    @ camera_poses[(record.episode_index, record.frame_index)]
                )[:3, 3]
                for record in self.sampled_records
            ]
        )

        self.trajectory = self._make_trajectory(
            self.base_trajectory_points, self.sampled_records
        )

        self.visualizer = o3d.visualization.VisualizerWithKeyCallback()
        if not self.visualizer.create_window(
            window_name="DeepOptics Manual Registration", width=1280, height=800
        ):
            raise RuntimeError("Open3D could not create the manual registration window")
        self.visualizer.add_geometry(self.mesh)
        self.visualizer.add_geometry(self.trajectory)
        self._configure_rendering()
        self._register_callbacks()

    def _load_resume_result(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Manual registration to resume does not exist: {path}")
        payload = read_json(path)
        if payload.get("format") != "deepoptics-manual-registration-v1":
            raise ValueError(f"Unsupported manual registration file: {path}")
        if payload.get("matrix_convention") != MATRIX_CONVENTION:
            raise ValueError(
                f"Manual registration uses a stale coordinate convention: {path}"
            )
        saved_initial = load_matrix(payload, "T_model_from_ndi_initial_mm")
        if not np.allclose(saved_initial, self.initial, atol=1e-6):
            raise ValueError(
                "The saved manual result was created from a different initial calibration"
            )
        self.session_start = load_matrix(
            payload, "T_model_from_ndi_after_manual_mm"
        )
        self.previous_correction = load_matrix(
            payload, "T_manual_correction_in_model_frame_mm"
        )

    @staticmethod
    def _sample_records(
        records_by_episode: dict[int, list[FrameRecord]], sample_count: int
    ) -> list[FrameRecord]:
        sampled: list[FrameRecord] = []
        for episode in sorted(records_by_episode):
            records = records_by_episode[episode]
            indices = np.linspace(0, len(records) - 1, min(sample_count, len(records)), dtype=int)
            sampled.extend(records[index] for index in indices)
        return sampled

    @staticmethod
    def _make_trajectory(
        points: np.ndarray, records: list[FrameRecord]
    ) -> o3d.geometry.LineSet:
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(
            [
                [index, index + 1]
                for index in range(len(points) - 1)
                if records[index].episode_index == records[index + 1].episode_index
            ]
        )
        line_set.paint_uniform_color([0.1, 0.35, 1.0])
        return line_set

    def _configure_rendering(self) -> None:
        options = self.visualizer.get_render_option()
        options.background_color = np.asarray([1.0, 1.0, 1.0])
        options.mesh_show_back_face = True
        options.mesh_show_wireframe = False
        options.line_width = 2.0

    def _register_callbacks(self) -> None:
        bindings = {
            "Q": (0, 1), "A": (0, -1),
            "W": (1, 1), "S": (1, -1),
            "E": (2, 1), "D": (2, -1),
            "R": (3, 1), "F": (3, -1),
            "T": (4, 1), "G": (4, -1),
            "Y": (5, 1), "H": (5, -1),
        }
        for key, (index, direction) in bindings.items():
            self.visualizer.register_key_callback(
                ord(key),
                lambda _vis, i=index, d=direction: self._adjust(i, d),
            )
        self.visualizer.register_key_callback(ord("Z"), self._halve_steps)
        self.visualizer.register_key_callback(ord("X"), self._double_steps)
        self.visualizer.register_key_callback(ord("C"), self._reset)
        self.visualizer.register_key_callback(257, self._save)

    def _current_correction(self) -> np.ndarray:
        return correction_matrix(self.parameters, self.pivot)

    def _update(self) -> None:
        correction = self._current_correction()
        self.trajectory.points = o3d.utility.Vector3dVector(
            transform_points(correction, self.base_trajectory_points)
        )
        self.visualizer.update_geometry(self.trajectory)
        print(
            "parameters [mm, deg] = "
            + np.array2string(self.parameters, precision=3, suppress_small=True)
        )

    def _adjust(self, index: int, direction: int) -> bool:
        step = self.translation_step if index < 3 else self.rotation_step
        self.parameters[index] += direction * step
        self._update()
        return False

    def _halve_steps(self, _vis) -> bool:
        self.translation_step *= 0.5
        self.rotation_step *= 0.5
        self._print_steps()
        return False

    def _double_steps(self, _vis) -> bool:
        self.translation_step *= 2.0
        self.rotation_step *= 2.0
        self._print_steps()
        return False

    def _reset(self, _vis) -> bool:
        self.parameters.fill(0.0)
        self._update()
        return False

    def _print_steps(self) -> None:
        print(
            f"steps: translation={self.translation_step:.4g} mm, "
            f"rotation={self.rotation_step:.4g} deg"
        )

    def _save(self, _vis) -> bool:
        session_correction = self._current_correction()
        cumulative_correction = session_correction @ self.previous_correction
        final = session_correction @ self.session_start
        cumulative_parameters = correction_parameters(
            cumulative_correction, self.pivot
        )
        payload = manual_result_payload(
            config_path=self.config["config_path"],
            initial_path=self.config["initial_registration_path"],
            initial=self.initial,
            correction=cumulative_correction,
            final=final,
            parameters=cumulative_parameters,
            pivot_model_mm=self.pivot,
            session_start=self.session_start,
            session_correction=session_correction,
            session_parameters=self.parameters,
            resumed_from=self.resume_path,
        )
        write_json(self.output_path, payload)
        print(f"Saved manual registration: {self.output_path}")
        return False

    def run(self) -> None:
        if self.resume_path is not None:
            print(f"Resuming from manual registration: {self.resume_path}")
        print(
            "Translation Q/A W/S E/D | Rotation R/F T/G Y/H | "
            "Z smaller steps | X larger steps | C reset | Enter save | Esc quit"
        )
        self._print_steps()
        self.visualizer.run()
        self.visualizer.destroy_window()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manually refine model-from-NDI registration")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Start from the previous manual result at the output path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output = args.output or ensure_output_dir(config) / "registration_manual.json"
    output = output.resolve()
    app = ManualRegistration(config, output, output if args.resume else None)
    app.run()


if __name__ == "__main__":
    main()
