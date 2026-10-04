"""CPU integration checks for epoch checkpoints and their exported images."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import yaml


CODE_ROOT = Path(__file__).resolve().parents[1]


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ablation = load_script("ablation_test_script", CODE_ROOT / "scripts/run_phase_plate_ablation.py")
visualization = load_script(
    "ablation_visualization_test_script", CODE_ROOT / "tools/visualization/visualize_phase_plate_ablation.py",
)


def tiny_model(config):
    model = torch.nn.Conv2d(3, 1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.fill_(np.log(0.02))
    return model


class EpochAblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="ablation_epoch_test_")
        cls.addClassCleanup(cls.temp.cleanup)
        torch.set_num_threads(1)
        root = Path(cls.temp.name)
        cls.run_dir = root / "run"
        cls.run_dir.mkdir()
        cls.dataset = root / "dataset"
        cls.stems = ("frame_000003", "frame_000017")
        cls.cases = {"with_phase_plate": "custom_with", "without_phase_plate": "custom_without"}
        for case in cls.cases.values():
            for split in ("trainset", "held_out"):
                folder = cls.dataset / case / split
                (folder / "images").mkdir(parents=True)
                (folder / "depths").mkdir()
                for stem in cls.stems:
                    Image.new("RGB", (20, 18), (25, 70, 100)).save(folder / "images" / f"{stem}.png")
                    depth = np.full((18, 20), 40.0, dtype=np.float32)
                    depth[0, :3] = (0, 200, np.nan)
                    np.save(folder / "depths" / f"{stem}.npy", depth)
        checkpoint_dir = root / "pretrained"
        checkpoint_dir.mkdir()
        checkpoint = checkpoint_dir / "best.pt"
        torch.save({"model": tiny_model({}).state_dict()}, checkpoint)
        (checkpoint_dir / "config.yaml").write_text(yaml.safe_dump({"model": {}}))
        cls.args = argparse.Namespace(
            checkpoint=checkpoint, dataset_root=cls.dataset, with_phase_plate_case="custom_with",
            without_phase_plate_case="custom_without", train_split="trainset", test_split="held_out",
            metrics_script=CODE_ROOT.parents[0] / "tmp/evaluate_effects.py", epochs=10,
            save_epochs=[2, 5, 10], lr=0.03, weight_decay=0.0, batch_size=2, num_workers=0,
            grad_clip=1.0, seed=7777, devices=["cpu"], amp=False, depth_unit_scale=0.001,
            max_valid_depth_m=0.2, invalid_depth_value_m=0.2,
        )
        cls.config = ablation.make_model_config({"model": {}}, cls.args)
        ablation.save_experiment_config(cls.run_dir, cls.args, cls.config)
        cls.experiment_config = yaml.safe_load((cls.run_dir / "config.yaml").read_text())
        original_evaluate = ablation.evaluate_model
        cls.summaries = {}
        with patch.object(ablation, "build_model", tiny_model), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for index, (label, case) in enumerate(cls.cases.items()):
                # A known early minimum checks that best.pt is not overwritten by the final epoch.
                losses = iter([0.9, 0.6, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0])

                def evaluate_with_known_loss(*args, **kwargs):
                    rows, metrics, _ = original_evaluate(*args, **kwargs)
                    return rows, metrics, next(losses)

                with patch.object(ablation, "evaluate_model", evaluate_with_known_loss):
                    _, summary = ablation.run_experiment_arm(label, case, "cpu", index, cls.args, cls.config, cls.run_dir)
                cls.summaries[label] = summary
            ablation.write_summary(cls.run_dir, cls.summaries)
            with patch.object(sys, "argv", ["visualize", "--run-dir", str(cls.run_dir)]):
                visualization.main()

    def test_snapshots_match_predictions_and_latest(self):
        for label, case in self.cases.items():
            arm = self.run_dir / label
            latest = torch.load(arm / "latest.pt", map_location="cpu", weights_only=False)
            best = torch.load(arm / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(latest["epoch"], 10)
            self.assertEqual(best["epoch"], 2)
            self.assertEqual(best["val_loss"], 0.2)
            dataset = ablation.build_case_dataset(self.config, case, "held_out")
            for epoch in (2, 5, 10):
                snapshot = torch.load(arm / f"epoch_{epoch:03d}.pt", map_location="cpu", weights_only=False)
                self.assertEqual(snapshot["epoch"], epoch)
                self.assertEqual(len(snapshot["history"]), epoch + 1)
                model = tiny_model({})
                model.load_state_dict(snapshot["model"])
                with torch.inference_mode():
                    for sample in dataset:
                        stem = Path(sample["sample_id"]).name
                        expected = ablation.predict_depth_log(model, sample["image"][None]).exp()[0, 0].numpy()
                        saved = np.load(arm / f"epoch_{epoch:03d}_predictions" / f"{stem}_predicted_depth.npy")
                        np.testing.assert_allclose(saved, expected, rtol=1e-6)
                comparison = best if epoch == 2 else latest if epoch == 10 else None
                if comparison is not None:
                    for key in snapshot["model"]:
                        torch.testing.assert_close(snapshot["model"][key], comparison["model"][key])
            self.assertFalse((arm / "epoch_003.pt").exists())
            self.assertEqual(self.summaries[label]["best_epoch"], 2)

    def test_png_layout_colors_and_sample_ids(self):
        cmap = visualization.matplotlib.colormaps["magma"]
        samples_by_arm = {
            label: visualization.collect_epoch_samples(
                self.run_dir, self.dataset, self.experiment_config, label,
            )
            for label in visualization.ARM_NAMES
        }
        vmin, vmax, _ = visualization.color_range(samples_by_arm, 0.001, 0.2, None, None)
        for label in self.cases:
            output = self.run_dir / "visualizations" / label
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"baseline", "rgb", "gt_depth", "fine_tuned"},
            )
            for kind in ("baseline", "rgb", "gt_depth"):
                self.assertEqual(
                    {path.name for path in (output / kind).iterdir()},
                    {f"{stem}.png" for stem in self.stems},
                )
                with Image.open(output / kind / f"{self.stems[0]}.png") as image:
                    self.assertEqual(image.size, (20, 18))
            for epoch in (2, 5, 10):
                folder = output / "fine_tuned" / f"epoch_{epoch:03d}"
                self.assertEqual({path.name for path in folder.iterdir()}, {f"{stem}.png" for stem in self.stems})
                with Image.open(folder / f"{self.stems[0]}.png") as image:
                    self.assertEqual(image.size, (20, 18))
                rgb = np.asarray(Image.open(output / "rgb" / f"{self.stems[0]}.png"))
                self.assertTrue(np.all(rgb == (25, 70, 100)))
                gt = np.asarray(Image.open(output / "gt_depth" / f"{self.stems[0]}.png"))
                np.testing.assert_array_equal(gt[1, 1], cmap(1.0, bytes=True)[:3])
                for kind in ("gt_depth", "baseline"):
                    image = np.asarray(Image.open(output / kind / f"{self.stems[0]}.png"))
                    np.testing.assert_array_equal(image[0, :3], np.broadcast_to(cmap(0.0, bytes=True)[:3], (3, 3)))
                depth = np.load(self.run_dir / label / f"epoch_{epoch:03d}_predictions" / f"{self.stems[0]}_predicted_depth.npy")
                expected = visualization.depth_image(depth, np.isfinite(depth), cmap, vmin, vmax)
                fine_tuned = np.asarray(Image.open(folder / f"{self.stems[0]}.png"))
                np.testing.assert_array_equal(fine_tuned[1, 1], np.asarray(expected)[1, 1])

    def test_epoch_metrics_and_deltas(self):
        summary = json.loads((self.run_dir / "summary.json").read_text())
        self.assertEqual(set(summary["epoch_delta_with_minus_without"]), {"2", "5", "10"})
        for epoch in ("2", "5", "10"):
            self.assertTrue(all(value == 0 for value in summary["epoch_delta_with_minus_without"][epoch].values()))
        with (self.run_dir / "summary.csv").open(newline="") as handle:
            labels = {row["experiment"] for row in csv.DictReader(handle)}
        for label in self.cases:
            for epoch in (2, 5, 10):
                self.assertIn(f"{label}_epoch_{epoch:03d}", labels)

    def test_missing_snapshot_rejected_and_legacy_epoch_preserved(self):
        label = "with_phase_plate"
        arm = self.run_dir / label
        original = arm / "epoch_005_predictions"
        hidden = arm / "hidden_005_predictions"
        original.rename(hidden)
        try:
            with self.assertRaisesRegex(FileNotFoundError, "Missing saved epoch predictions"):
                visualization.collect_epoch_samples(self.run_dir, self.dataset, self.experiment_config, label)
        finally:
            hidden.rename(original)
        legacy_config = {**self.experiment_config, "training": {"epochs": 10}}
        renamed = []
        try:
            for epoch in (2, 5, 10):
                source = arm / f"epoch_{epoch:03d}_predictions"
                destination = arm / f"hidden_{epoch:03d}_predictions"
                source.rename(destination)
                renamed.append((source, destination))
            with redirect_stdout(io.StringIO()):
                samples = visualization.collect_epoch_samples(self.run_dir, self.dataset, legacy_config, label)
            self.assertEqual(set(samples), {10})
            self.assertEqual(samples[10][0].fine_tuned.parent, arm / "predictions")
        finally:
            for source, destination in renamed:
                destination.rename(source)


if __name__ == "__main__":
    unittest.main()
