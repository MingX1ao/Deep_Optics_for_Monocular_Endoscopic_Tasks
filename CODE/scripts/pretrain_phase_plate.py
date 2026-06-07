import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepoptics.optics.math_utils import depth_indices
from deepoptics.training.runtime import build_dataset, build_optical_system, load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain the phase plate without a depth reconstruction network.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    device = torch.device(config["device"])
    data_cfg = config["data"]
    pretrain_cfg = config["pretraining"]

    dataset = build_dataset(data_cfg, require_depth=True)
    loader = DataLoader(
        dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )

    optical = build_optical_system(config).to(device)
    optimizer = torch.optim.Adam(
        optical.optical_plate.parameters(),
        lr=pretrain_cfg["lr"],
        weight_decay=pretrain_cfg.get("weight_decay", 0.0),
    )
    save_dir = Path(pretrain_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, pretrain_cfg["epochs"] + 1):
        progress = tqdm(loader, desc=f"Phase pretrain {epoch}/{pretrain_cfg['epochs']}", unit="batch")
        for batch in progress:
            image = batch["image"].to(device, non_blocking=True)
            depth_log = batch["depth_log"].to(device, non_blocking=True)

            psfs, phase_reg = optical.compute_psf_and_reg(device)
            depth_index = depth_indices(depth_log, optical.depth_bins_m).unsqueeze(1)
            cmos = optical.form_cmos_image(image, psfs, depth_index)
            image_loss = F.smooth_l1_loss(cmos, image, beta=pretrain_cfg.get("image_beta", 0.05))
            loss = (
                pretrain_cfg.get("image_loss_weight", 1.0) * image_loss
                + pretrain_cfg.get("phase_regularization_weight", 1.0) * phase_reg
            )

            loss.backward()
            clip_value = pretrain_cfg.get("grad_clip")
            if clip_value is not None:
                torch.nn.utils.clip_grad_norm_(optical.optical_plate.parameters(), clip_value)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(
                loss=f"{loss.item():.6f}",
                image=f"{image_loss.item():.6f}",
            )

        torch.save(optical.state_dict(), save_dir / f"phase_plate_epoch{epoch}.pth")


if __name__ == "__main__":
    main()
