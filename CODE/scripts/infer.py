import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepoptics.training.runtime import DepthImageDataset, build_model, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepOptics inference.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--save-cmos", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(config["device"])
    data_cfg = config["data"]
    require_depth = config["mode"] == "end2end"
    dataset = DepthImageDataset(
        image_dir=data_cfg["image_dir"],
        depth_dir=data_cfg["depth_dir"],
        max_valid_depth_m=data_cfg["max_valid_depth_m"],
        invalid_depth_value_m=data_cfg["invalid_depth_value_m"],
        require_depth=require_depth,
    )
    loader = DataLoader(dataset, batch_size=data_cfg["batch_size"], shuffle=False, num_workers=data_cfg["num_workers"])

    model = build_model(config).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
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
        np.save(output_dir / sample_id.replace(".npy", "_predicted_depth.npy"), array)


def save_cmos_batch(cmos: torch.Tensor, sample_ids: list[str], output_dir: Path) -> None:
    for index, sample_id in enumerate(sample_ids):
        array = cmos[index].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        np.save(output_dir / sample_id.replace(".npy", "_cmos.npy"), array)


if __name__ == "__main__":
    main()
