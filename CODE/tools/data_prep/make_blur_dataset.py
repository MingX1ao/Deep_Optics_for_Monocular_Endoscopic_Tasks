import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepoptics.optics.math_utils import depth_indices
from deepoptics.training.runtime import DepthImageDataset, build_model, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CMOS/blurred images from the configured optical system.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    if config["mode"] != "end2end":
        raise ValueError("make_blur_dataset requires an end2end config")

    device = torch.device(config["device"])
    data_cfg = config["data"]
    dataset = DepthImageDataset(
        image_dir=data_cfg["image_dir"],
        depth_dir=data_cfg["depth_dir"],
        max_valid_depth_m=data_cfg["max_valid_depth_m"],
        invalid_depth_value_m=data_cfg["invalid_depth_value_m"],
        require_depth=True,
    )
    loader = DataLoader(dataset, batch_size=data_cfg["batch_size"], shuffle=False, num_workers=data_cfg["num_workers"])
    model = build_model(config).to(device)
    if args.checkpoint is not None:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        psfs, _ = model.optical.compute_psf_and_reg(device)
        for batch in tqdm(loader, desc="Generate CMOS", unit="batch"):
            image = batch["image"].to(device)
            depth_log = batch["depth_log"].to(device)
            depth_index = depth_indices(depth_log, model.optical.depth_bins_m).unsqueeze(1)
            cmos = model.optical.form_cmos_image(image, psfs, depth_index)
            for index, sample_id in enumerate(batch["sample_id"]):
                array = cmos[index].permute(1, 2, 0).cpu().numpy().astype(np.float32)
                np.save(args.output / sample_id, array)


if __name__ == "__main__":
    main()
