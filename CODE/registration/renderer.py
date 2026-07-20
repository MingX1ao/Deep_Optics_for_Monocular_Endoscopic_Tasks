from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from .data import CameraCalibration
from .geometry import validate_rigid_transform


class MeshDepthRenderer:
    """Reusable Open3D pinhole depth renderer in millimeter model units."""

    def __init__(
        self,
        mesh_path: str | Path,
        calibration: CameraCalibration,
        near_mm: float,
        far_mm: float,
    ) -> None:
        self.width, self.height = calibration.crop_size
        self.intrinsic_matrix = calibration.intrinsic_crop
        self.near_mm = float(near_mm)
        self.far_mm = float(far_mm)

        mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=True)
        if mesh.is_empty():
            raise ValueError(f"Failed to load mesh: {mesh_path}")
        mesh.compute_vertex_normals()

        self.visualizer = o3d.visualization.Visualizer()
        created = self.visualizer.create_window(
            window_name="DeepOptics depth renderer",
            width=self.width,
            height=self.height,
            visible=False,
        )
        if not created:
            raise RuntimeError("Open3D could not create an invisible rendering window")
        self.visualizer.add_geometry(mesh)
        options = self.visualizer.get_render_option()
        options.background_color = np.zeros(3)
        options.mesh_show_back_face = True
        self.view_control = self.visualizer.get_view_control()

        fx = float(self.intrinsic_matrix[0, 0])
        fy = float(self.intrinsic_matrix[1, 1])
        cx = float(self.intrinsic_matrix[0, 2])
        cy = float(self.intrinsic_matrix[1, 2])
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, fx, fy, cx, cy
        )

    def render(self, model_from_camera: np.ndarray) -> np.ndarray | None:
        model_from_camera = validate_rigid_transform(
            model_from_camera, "T_model_from_camera"
        )
        parameters = o3d.camera.PinholeCameraParameters()
        parameters.intrinsic = self.intrinsic
        parameters.extrinsic = np.linalg.inv(model_from_camera)
        accepted = self.view_control.convert_from_pinhole_camera_parameters(
            parameters, allow_arbitrary=True
        )
        if not accepted:
            return None
        self.visualizer.poll_events()
        self.view_control.set_constant_z_near(self.near_mm)
        self.view_control.set_constant_z_far(self.far_mm)
        self.visualizer.update_renderer()
        depth = np.asarray(
            self.visualizer.capture_depth_float_buffer(do_render=True),
            dtype=np.float32,
        ).copy()
        if depth.shape != (self.height, self.width) or not np.any(depth > 0):
            return None
        return depth

    def close(self) -> None:
        if getattr(self, "visualizer", None) is not None:
            self.visualizer.destroy_window()
            self.visualizer = None

    def __enter__(self) -> "MeshDepthRenderer":
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()

