import argparse
import random
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from deepoptics.optics.math_utils import depth_indices
from deepoptics.training.runtime import build_dataset, build_optical_system, load_config_for_checkpoint, resolve_checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomly compare source RGB images with CMOS images from the optical system.")
    parser.add_argument("--config", type=Path, help="Path to YAML config. Optional when --checkpoint is a run directory with config.yaml.")
    parser.add_argument("--checkpoint", type=Path, help="Path to best.pt/latest.pt, a run directory, an end2end checkpoint, or an optical state dict.")
    parser.add_argument("--checkpoint-name", default="best.pt", help="Checkpoint filename to use when --checkpoint is a run directory.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", help="Optional output directory name under --output.")
    parser.add_argument("--num-samples", "-n", type=int, default=8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="Override config device.")
    args = parser.parse_args()

    config = load_config_for_checkpoint(args.config, args.checkpoint)
    device = torch.device(args.device or config.get("device", "cpu"))
    dataset = build_dataset(config["data"], require_depth=True)
    indices = sample_indices(len(dataset), args.num_samples, args.seed if args.seed is not None else config.get("seed", 0))

    optical = build_optical_system(config).to(device)
    if args.checkpoint is not None:
        load_optical_checkpoint(optical, args.checkpoint, args.checkpoint_name, device)
    optical.eval()

    run_id = args.run_id or infer_run_id(args.checkpoint)
    output_dir = args.output / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        psfs, _ = optical.compute_psf_and_reg(device)
        for sample_number, index in enumerate(indices, start=1):
            sample = dataset[index]
            image = sample["image"].unsqueeze(0).to(device)
            depth_log = sample["depth_log"].unsqueeze(0).to(device)
            depth_index = depth_indices(depth_log, optical.depth_bins_m).unsqueeze(1)
            cmos = optical.form_cmos_image(image, psfs, depth_index)
            save_comparison(
                image.squeeze(0).cpu(),
                cmos.squeeze(0).cpu(),
                sample["sample_id"],
                output_dir / f"{sample_number:03d}_{safe_name(sample['sample_id'])}.png",
            )


def sample_indices(dataset_size: int, num_samples: int, seed: int) -> list[int]:
    if num_samples <= 0:
        raise ValueError(f"--num-samples must be positive, got {num_samples}")
    count = min(num_samples, dataset_size)
    rng = random.Random(seed)
    return rng.sample(range(dataset_size), count)


def infer_run_id(checkpoint: Path | None) -> str:
    if checkpoint is None:
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    if checkpoint.is_dir():
        return checkpoint.name
    if checkpoint.stem in {"best", "latest"}:
        return checkpoint.parent.name
    return checkpoint.stem


def load_optical_checkpoint(optical, checkpoint: Path, checkpoint_name: str, device: torch.device) -> None:
    path = resolve_checkpoint_path(checkpoint, checkpoint_name)
    state = torch.load(path, map_location=device)
    if "optical_plate" in state:
        optical.optical_plate.load_state_dict(state["optical_plate"])
        return

    state_dict = state.get("model", state.get("state_dict", state))
    if any(key.startswith("optical.") for key in state_dict):
        optical_state = {
            key.removeprefix("optical."): value
            for key, value in state_dict.items()
            if key.startswith("optical.")
        }
        optical.load_state_dict(optical_state, strict=False)
        return

    optical.load_state_dict(state_dict, strict=False)


def save_comparison(image: torch.Tensor, cmos: torch.Tensor, sample_id: str, output: Path) -> None:
    image_np = image.clamp(0, 1).permute(1, 2, 0).numpy()
    cmos_np = cmos.clamp(0, 1).permute(1, 2, 0).numpy()
    diff_np = (cmos - image).abs().clamp(0, 1).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [
        ("Original", image_np),
        ("CMOS", cmos_np),
        ("Abs Diff", diff_np),
    ]
    for axis, (title, array) in zip(axes, panels):
        axis.imshow(array)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(sample_id)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def safe_name(sample_id: str) -> str:
    return sample_id.replace("/", "__").replace("\\", "__")


if __name__ == "__main__":
    main()
