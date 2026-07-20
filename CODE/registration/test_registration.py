from __future__ import annotations

import json
import unittest

import numpy as np

from registration.config import load_config
from registration.data import (
    camera_pose_lookup,
    load_camera_calibration,
    read_group_frames,
)
from registration.geometry import (
    convert_ndi_pose_handedness,
    correction_parameters,
    correction_matrix,
    load_initial_model_from_ndi,
)
from registration.results import MATRIX_CONVENTION, load_matrix, read_json
from scipy.spatial.transform import Rotation


class RegistrationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()

    def test_center_crop_updates_principal_point(self) -> None:
        calibration = load_camera_calibration(
            self.config["camera_params_path"], self.config["image"]
        )
        np.testing.assert_allclose(
            calibration.intrinsic_crop[:2, 2],
            calibration.intrinsic_source[:2, 2] - [100.0, 100.0],
        )
        self.assertEqual(calibration.crop_size, (200, 200))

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

    def test_episode_groups_cover_real_data(self) -> None:
        counts = {}
        for name, episodes in self.config["groups"].items():
            records = read_group_frames(self.config["dataset_dir"], episodes)
            counts[name] = sum(len(items) for items in records.values())
        self.assertEqual(
            counts,
            {
                "episode_0000": 231,
                "episode_0001": 116,
                "episode_0003": 134,
                "episode_0004": 124,
                "episode_0005": 127,
                "episode_0007": 103,
            },
        )

    def test_collection_uses_truncated_episodes_and_fixed_splits(self) -> None:
        collection = self.config["collection"]
        self.assertEqual(
            collection["cases"],
            {
                "group_0000_0001_0007": {"train": [0, 1], "val": [7]},
                "group_0003_0004_0005": {"train": [3, 4], "val": [5]},
            },
        )
        self.assertEqual(
            collection["source_dataset_dir"].name, "0719_test_initial_segments"
        )

    def test_initial_segment_manifest_matches_selected_endpoints(self) -> None:
        path = self.config["dataset_dir"] / "selection_manifest.json"
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        endpoints = {
            int(item["episode_index"]): int(item["last_frame_index_inclusive"])
            for item in manifest["episodes"]
        }
        self.assertEqual(endpoints, {0: 230, 1: 115, 3: 133, 4: 123, 5: 126, 7: 102})
        self.assertEqual(sum(item["frame_count"] for item in manifest["episodes"]), 835)

    def test_reused_manual_registration_preserves_final_matrix(self) -> None:
        source = read_json(self.config["manual_registration_seed_path"])
        reused_path = self.config["output_dir"] / "registration_manual.json"
        reused = read_json(reused_path)
        np.testing.assert_allclose(
            load_matrix(reused, "T_model_from_ndi_after_manual_mm"),
            load_matrix(source, "T_model_from_ndi_after_manual_mm"),
            atol=0.0,
        )
        self.assertEqual(reused["matrix_convention"], MATRIX_CONVENTION)
        self.assertEqual(
            reused["reused_from_manual_result"],
            str(self.config["manual_registration_seed_path"]),
        )

    def test_camera_poses_cover_group_and_are_rigid(self) -> None:
        episodes = self.config["groups"]["episode_0000"]
        records = read_group_frames(self.config["dataset_dir"], episodes)
        coordinates = self.config["coordinate_system"]
        poses = camera_pose_lookup(
            records,
            coordinates["handedness_reflection_axis"],
            coordinates["orientation_source"],
        )
        self.assertEqual(len(poses), sum(len(items) for items in records.values()))
        determinants = [np.linalg.det(pose[:3, :3]) for pose in poses.values()]
        np.testing.assert_allclose(determinants, 1.0, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
