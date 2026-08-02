from __future__ import annotations

import unittest

import numpy as np

from registration.config import (
    discover_episode_indices,
    load_collection_config,
    load_config,
)
from registration.data import (
    camera_pose_lookup,
    load_camera_calibration,
    read_episode_set,
)
from registration.geometry import (
    convert_ndi_pose_handedness,
    correction_parameters,
    correction_matrix,
    load_initial_model_from_ndi,
)
from registration.results import load_matrix, read_json
from scipy.spatial.transform import Rotation


class RegistrationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()
        cls.collection = load_collection_config()

    def test_full_frame_keeps_calibrated_principal_point(self) -> None:
        calibration = load_camera_calibration(
            self.config["camera_params_path"], self.config["image"]
        )
        np.testing.assert_allclose(
            calibration.intrinsic[:2, 2],
            [202.83835512352803, 199.10456446276822],
        )
        self.assertEqual(calibration.image_size, (400, 400))

    def test_correction_rotation_keeps_pivot_fixed(self) -> None:
        pivot = np.array([6.0, -2.0, 11.0])
        transform = correction_matrix([0, 0, 0, 10, -5, 3], pivot)
        transformed = transform[:3, :3] @ pivot + transform[:3, 3]
        np.testing.assert_allclose(transformed, pivot, atol=1e-10)

    def test_correction_parameters_round_trip(self) -> None:
        pivot = np.array([6.0, -2.0, 11.0])
        parameters = np.array([1.5, -0.5, 2.0, 7.0, -4.0, 2.5])
        transform = correction_matrix(parameters, pivot)
        recovered = correction_parameters(transform, pivot)
        np.testing.assert_allclose(recovered, parameters, atol=1e-10)

    def test_initial_transform_is_rigid(self) -> None:
        matrix, metadata = load_initial_model_from_ndi(
            self.config["initial_registration_path"]
        )
        self.assertAlmostEqual(float(np.linalg.det(matrix[:3, :3])), 1.0, places=6)
        self.assertFalse(metadata["with_scaling"])

    def test_x_handedness_conversion_reverses_z_rotation(self) -> None:
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", 20, degrees=True).as_matrix()
        converted = convert_ndi_pose_handedness(pose, "x")
        angle = Rotation.from_matrix(converted[:3, :3]).as_euler(
            "xyz", degrees=True
        )[2]
        self.assertAlmostEqual(float(angle), -20.0, places=8)
        self.assertAlmostEqual(float(np.linalg.det(converted[:3, :3])), 1.0)

    def test_tool_from_camera_extrinsic_matches_measured_axes(self) -> None:
        transform = np.asarray(
            self.config["coordinate_system"]["T_tool_from_camera_opencv_mm"],
            dtype=np.float64,
        )
        np.testing.assert_allclose(transform[:3, 0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(transform[:3, 1], [0.0, 0.0, -1.0])
        np.testing.assert_allclose(transform[:3, 2], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(transform[:3, 3], [-1.245, -2.4, 0.529])
        self.assertAlmostEqual(float(np.linalg.det(transform[:3, :3])), 1.0)

    def test_discovered_episodes_cover_real_data(self) -> None:
        records = read_episode_set(
            self.config["dataset_dir"], self.config["episodes"]
        )
        counts = {episode: len(items) for episode, items in records.items()}
        self.assertEqual(
            counts,
            {0: 1039, 1: 955, 2: 1133, 3: 1337},
        )

    def test_episodes_are_discovered_from_dataset_directories(self) -> None:
        self.assertEqual(self.config["episodes"], [0, 1, 2, 3])
        self.assertEqual(
            discover_episode_indices(self.config["dataset_dir"]),
            self.config["episodes"],
        )

    def test_collection_uses_full_episodes_and_fixed_splits(self) -> None:
        collection = self.collection
        self.assertEqual(
            collection["cases"],
            {
                "dataset_0000_0001_0002_0003": {
                    "train": [0, 1, 2],
                    "val": [3],
                }
            },
        )
        self.assertEqual(
            collection["source_dataset_dir"].name, "0721_test"
        )

    def test_manual_registration_matches_configured_initial(self) -> None:
        manual = read_json(self.config["manual_registration_seed_path"])
        initial, _ = load_initial_model_from_ndi(
            self.config["initial_registration_path"]
        )
        np.testing.assert_allclose(
            load_matrix(manual, "T_model_from_ndi_initial_mm"), initial, atol=1e-6
        )
        self.assertIn("T_model_from_camera_i", manual["matrix_convention"])

    def test_camera_poses_cover_episodes_and_are_rigid(self) -> None:
        episodes = self.config["episodes"]
        records = read_episode_set(self.config["dataset_dir"], episodes)
        coordinates = self.config["coordinate_system"]
        poses = camera_pose_lookup(
            records,
            coordinates["handedness_reflection_axis"],
            coordinates["orientation_source"],
            coordinates["T_tool_from_camera_opencv_mm"],
        )
        self.assertEqual(len(poses), sum(len(items) for items in records.values()))
        determinants = [np.linalg.det(pose[:3, :3]) for pose in poses.values()]
        np.testing.assert_allclose(determinants, 1.0, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
