"""Run the two training stages and depth estimation on a tiny synthetic scene."""

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import yaml


def make_scene(root: Path) -> None:
    y, x = np.mgrid[:32, :32]
    train = [(dx, dy) for dx in range(-7, 8, 2) for dy in range(-6, 7, 3)]
    for split, offsets in {"train": train, "test": [(-4, 2), (4, -2)]}.items():
        folder = root / "scene" / split
        (folder / "images").mkdir(parents=True)
        (folder / "depths").mkdir()
        for index, (dx, dy) in enumerate(offsets):
            disk = (x - 16 - dx) ** 2 + (y - 16 - dy) ** 2 < 64
            texture = ((x // 3 + y // 3) % 2) * 64
            rgb = np.stack([64 + 160 * disk, 32 + texture, 32 + 5 * y], axis=-1)
            depth_mm = np.where(disk, 15, 40 + x)
            Image.fromarray(rgb.astype("uint8")).save(folder / "images" / f"{index}.png")
            np.save(folder / "depths" / f"{index}.npy", depth_mm.astype("float32"))


def make_config(name: str, run: Path) -> Path:
    config = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    config["device"] = "cpu"
    config["data"].update(dataset_root=str(run), cases=["scene"], batch_size=2, num_workers=0)
    config["optics"].update(wave_resolution=[128, 128], sensor_resolution=[32, 32],
                            depth_bins_m=[0.015, 0.045, 0.065])
    if name == "end2end":
        config["model"].update(num_conv=1, num_channels=4)
        config["training"].update(epochs=8, lr_cnn=0.02, save_dir=str(run))
    else:
        config["pretraining"].update(epochs=1, save_dir=str(run))
    path = run / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def main() -> None:
    run = Path("outputs/demo") / datetime.now().strftime("%Y%m%d_%H%M%S")
    make_scene(run)
    phase = make_config("phase_pretrain", run)
    joint = make_config("end2end", run)
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", MPLBACKEND="Agg")

    def run_script(script, *args):
        subprocess.run([sys.executable, script, *args], check=True)

    run_script("scripts/pretrain_phase_plate.py", "--config", phase, "--run-id", "plate")
    run_script("scripts/train.py", "--config", joint, "--run-id", "joint",
               "--phase-plate-checkpoint", run / "plate")
    run_script("scripts/infer.py", "--checkpoint", run / "joint", "--split", "test",
               "--output", run / "predictions", "--save-cmos", run / "cmos")
    run_script("tools/evaluation/evaluate_depth_folder.py", "--gt", run / "scene/test/depths",
               "--pred", run / "predictions/scene/test", "--output-csv", run / "metrics.csv")
    run_script("tools/visualization/compare_depth_prediction.py", "--gt", run / "scene/test/depths/0.npy",
               "--pred", run / "predictions/scene/test/0_predicted_depth.npy",
               "--rgb", run / "cmos/scene/test/0_cmos.npy", "--output", run / "comparison.png")
    print(f"Synthetic example saved to {run}")


if __name__ == "__main__":
    main()
