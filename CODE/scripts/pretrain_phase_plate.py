import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from deepoptics.optics.math_utils import depth_indices
from deepoptics.training.runtime import build_dataset, build_optical_system, load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain the phase plate without a depth reconstruction network.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-id", help="Optional run directory name under pretraining.save_dir.")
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
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(pretrain_cfg["save_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    best_loss = float("inf")
    history = {"epoch": [], "loss": [], "image_loss": [], "phase_reg": []}
    for epoch in range(1, pretrain_cfg["epochs"] + 1):
        epoch_loss = 0.0
        epoch_image_loss = 0.0
        epoch_phase_reg = 0.0
        batch_count = 0
        progress = tqdm(loader, desc=f"Phase pretrain {epoch}/{pretrain_cfg['epochs']}", unit="batch")
        for batch_index, batch in enumerate(progress, start=1):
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
            epoch_loss += loss.item()
            epoch_image_loss += image_loss.item()
            epoch_phase_reg += phase_reg.item()
            batch_count += 1
            progress.set_postfix(
                loss=f"{loss.item():.6f}",
                image=f"{image_loss.item():.6f}",
            )
            max_batches = pretrain_cfg.get("max_batches")
            if max_batches is not None and batch_index >= max_batches:
                break

        mean_loss = epoch_loss / max(batch_count, 1)
        mean_image_loss = epoch_image_loss / max(batch_count, 1)
        mean_phase_reg = epoch_phase_reg / max(batch_count, 1)
        history["epoch"].append(epoch)
        history["loss"].append(mean_loss)
        history["image_loss"].append(mean_image_loss)
        history["phase_reg"].append(mean_phase_reg)

        checkpoint = {
            "epoch": epoch,
            "run_id": run_id,
            "optical_plate": optical.optical_plate.state_dict(),
            "optimizer": optimizer.state_dict(),
            "loss": mean_loss,
            "image_loss": mean_image_loss,
            "phase_reg": mean_phase_reg,
            "history": history,
        }
        torch.save(checkpoint, run_dir / "latest.pt")
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(checkpoint, run_dir / "best.pt")
        save_loss_curve(history, run_dir / "loss_curve.png")


def save_loss_curve(history: dict[str, list[float]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(history["epoch"], history["loss"], label="total")
    axis.plot(history["epoch"], history["image_loss"], label="image")
    axis.plot(history["epoch"], history["phase_reg"], label="phase_reg")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
