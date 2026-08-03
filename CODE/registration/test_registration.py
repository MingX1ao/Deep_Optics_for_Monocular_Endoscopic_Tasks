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
    rotation_minimizing_tool_poses,
)
from registration.geometry import (
    correction_parameters,
    correction_matrix,
    load_initial_model_from_ndi,
)
from registration.results import MATRIX_CONVENTION, load_matrix, read_json
from registration.renderer import rotate_180_principal_point, rotate_image_180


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

    def test_render_rotation_preserves_camera_principal_point(self) -> None:
        width, height = 400, 400
        camera_point = (202.83835512352803, 199.10456446276822)
        render_point = rotate_180_principal_point(
            width, height, *camera_point
        )
        np.testing.assert_allclose(
            rotate_180_principal_point(width, height, *render_point),
            camera_point,
        )
        image = np.arange(12).reshape(3, 4)
        np.testing.assert_array_equal(
            rotate_image_180(image),
            image[::-1, ::-1],
        )
        self.assertEqual(self.config["render"]["pixel_transform"], "rotate_180")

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

    def test_tool_from_camera_extrinsic_has_no_axis_transform(self) -> None:
        transform = np.asarray(
            self.config["coordinate_system"]["T_tool_from_camera_opencv_mm"],
            dtype=np.float64,
        )
        np.testing.assert_allclose(transform[:3, 0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(transform[:3, 1], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(transform[:3, 2], [0.0, 0.0, 1.0])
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

    def test_existing_manual_registration_is_stale(self) -> None:
        manual = read_json(self.config["manual_registration_seed_path"])
        initial, _ = load_initial_model_from_ndi(
            self.config["initial_registration_path"]
        )
        np.testing.assert_allclose(
            load_matrix(manual, "T_model_from_ndi_initial_mm"), initial, atol=1e-6
        )
        self.assertNotEqual(manual["matrix_convention"], MATRIX_CONVENTION)

    def test_camera_poses_preserve_ndi_z_and_remove_local_roll(self) -> None:
        episodes = self.config["episodes"]
        records = read_episode_set(self.config["dataset_dir"], episodes)
        coordinates = self.config["coordinate_system"]
        poses = camera_pose_lookup(
            records,
            coordinates["orientation_source"],
            coordinates["T_tool_from_camera_opencv_mm"],
        )
        self.assertEqual(len(poses), sum(len(items) for items in records.values()))
        determinants = [np.linalg.det(pose[:3, :3]) for pose in poses.values()]
        np.testing.assert_allclose(determinants, 1.0, atol=1e-3)
        for episode_records in records.values():
            reconstructed = rotation_minimizing_tool_poses(episode_records)
            raw_z = np.asarray(
                [record.ndi_from_tool[:3, 2] for record in episode_records]
            )
            raw_z /= np.linalg.norm(raw_z, axis=1, keepdims=True)
            reconstructed_rotations = np.asarray(
                [pose[:3, :3] for pose in reconstructed]
            )
            np.testing.assert_allclose(
                reconstructed_rotations[:, :, 2], raw_z, atol=1e-10
            )
            relative = np.einsum(
                "nij,njk->nik",
                reconstructed_rotations[:-1].transpose(0, 2, 1),
                reconstructed_rotations[1:],
            )
            local_z_rotation = relative[:, 1, 0] - relative[:, 0, 1]
            np.testing.assert_allclose(local_z_rotation, 0.0, atol=1e-10)

    def test_recorded_advance_direction_is_local_positive_z(self) -> None:
        records = read_episode_set(
            self.config["dataset_dir"], self.config["episodes"]
        )
        coordinates = self.config["coordinate_system"]
        poses = camera_pose_lookup(
            records,
            coordinates["orientation_source"],
            coordinates["T_tool_from_camera_opencv_mm"],
        )
        local_displacements = []
        lag = 20
        for episode_records in records.values():
            rotations = np.asarray(
                [
                    poses[(record.episode_index, record.frame_index)][:3, :3]
                    for record in episode_records
                ]
            )
            translations = np.asarray(
                [record.ndi_from_tool[:3, 3] for record in episode_records]
            )
            world_displacements = translations[lag:] - translations[:-lag]
            local_displacements.append(
                np.einsum(
                    "nij,nj->ni",
                    rotations[:-lag].transpose(0, 2, 1),
                    world_displacements,
                )
            )
        displacement = np.vstack(local_displacements)
        rms = np.sqrt(np.mean(displacement**2, axis=0))
        self.assertGreater(rms[2], 2.0 * max(rms[0], rms[1]))
        self.assertGreater(float(np.median(displacement[:, 2])), 0.0)


if __name__ == "__main__":
    unittest.main()
