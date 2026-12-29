import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepoptics.training.runtime import (
    build_dataset,
    build_model,
    load_config_for_checkpoint,
    load_model_checkpoint_state,
    reconstruction_state,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepOptics inference.")
    parser.add_argument("--config", type=Path, help="Override the checkpoint's config.yaml.")
    parser.add_argument("--device", help="Override the YAML device, e.g. cpu or cuda:0.")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--split")
    parser.add_argument("--reconstruction-only", action="store_true",
                        help="Run the decoder directly on captured RGB without optical simulation.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-name", default="best.pt", help="Checkpoint filename to use when --checkpoint is a run directory.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--save-cmos", type=Path)
    args = parser.parse_args()

    config = load_config_for_checkpoint(args.config, args.checkpoint)
    device = torch.device(args.device or config["device"])
    if args.reconstruction_only:
        config["mode"] = "unet"
    data_cfg = config["data"]
    for key in ("dataset_root", "cases", "split"):
        if getattr(args, key) is not None:
            data_cfg[key] = getattr(args, key)
    require_depth = config["mode"] == "end2end"
    dataset = build_dataset(data_cfg, require_depth=require_depth)
    loader = DataLoader(dataset, batch_size=data_cfg["batch_size"], shuffle=False, num_workers=data_cfg["num_workers"])

    model = build_model(config).to(device)
    state = load_model_checkpoint_state(args.checkpoint, torch.device("cpu"), args.checkpoint_name)
    model.load_state_dict(state if require_depth else reconstruction_state(state))
    model.eval()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_cmos is not None:
        args.save_cmos.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference", unit="batch"):
            image = batch["image"].to(device)
            if config["mode"] == "end2end":
                depth_log = batch["depth_log"].to(device)
                pred_log, cmos, _ = model(image, depth_log)
                if args.save_cmos is not None:
                    save_cmos_batch(cmos, batch["sample_id"], args.save_cmos)
            else:
                pred_log = model(image)
            pred_m = torch.exp(pred_log) - 1e-8
            save_depth_batch(pred_m, batch["sample_id"], args.output)


def save_depth_batch(depth: torch.Tensor, sample_ids: list[str], output_dir: Path) -> None:
    for index, sample_id in enumerate(sample_ids):
        array = depth[index].squeeze(0).detach().cpu().numpy().astype(np.float16)
        path = output_dir / f"{sample_id}_predicted_depth.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)


def save_cmos_batch(cmos: torch.Tensor, sample_ids: list[str], output_dir: Path) -> None:
    for index, sample_id in enumerate(sample_ids):
        array = cmos[index].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        path = output_dir / f"{sample_id}_cmos.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)


if __name__ == "__main__":
    main()
