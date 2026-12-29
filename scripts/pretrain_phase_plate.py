import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import yaml

from deepoptics.optics.math_utils import depth_indices
from deepoptics.training.runtime import build_dataset, build_optical_system, load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain the phase plate without a depth reconstruction network.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", help="Override the YAML device, e.g. cpu or cuda:0.")
    parser.add_argument("--run-id", help="Optional run directory name under pretraining.save_dir.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(config["seed"])
    device = torch.device(config["device"])
    data_cfg = config["data"]
    pretrain_cfg = config["pretraining"]

    dataset = build_dataset(data_cfg, require_depth=True)
    train_set, val_set = split_dataset(dataset, data_cfg.get("val_split", 0.0), config["seed"])
    train_loader = make_loader(train_set, data_cfg, device, shuffle=True)
    val_loader = make_loader(val_set, data_cfg, device, shuffle=False) if val_set is not None else None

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
    history = {
        "epoch": [],
        "train_loss": [],
        "train_image_loss": [],
        "train_phase_reg": [],
        "val_loss": [],
        "val_image_loss": [],
        "val_phase_reg": [],
    }
    for epoch in range(1, pretrain_cfg["epochs"] + 1):
        train_metrics = train_epoch(optical, train_loader, optimizer, device, pretrain_cfg, epoch)
        val_metrics = evaluate_epoch(optical, val_loader, device, pretrain_cfg) if val_loader is not None else None
        selection_loss = val_metrics["loss"] if val_metrics is not None else train_metrics["loss"]

        history["epoch"].append(epoch)
        history["train_loss"].append(train_metrics["loss"])
        history["train_image_loss"].append(train_metrics["image_loss"])
        history["train_phase_reg"].append(train_metrics["phase_reg"])
        history["val_loss"].append(val_metrics["loss"] if val_metrics is not None else None)
        history["val_image_loss"].append(val_metrics["image_loss"] if val_metrics is not None else None)
        history["val_phase_reg"].append(val_metrics["phase_reg"] if val_metrics is not None else None)

        checkpoint = {
            "epoch": epoch,
            "run_id": run_id,
            "optical_plate": optical.optical_plate.state_dict(),
            "optimizer": optimizer.state_dict(),
            "selection_loss": selection_loss,
            "train_loss": train_metrics["loss"],
            "train_image_loss": train_metrics["image_loss"],
            "train_phase_reg": train_metrics["phase_reg"],
            "val_loss": val_metrics["loss"] if val_metrics is not None else None,
            "val_image_loss": val_metrics["image_loss"] if val_metrics is not None else None,
            "val_phase_reg": val_metrics["phase_reg"] if val_metrics is not None else None,
            "history": history,
        }
        torch.save(checkpoint, run_dir / "latest.pt")
        if selection_loss < best_loss:
            best_loss = selection_loss
            torch.save(checkpoint, run_dir / "best.pt")
        save_loss_curve(history, run_dir / "loss_curve.png")


def split_dataset(dataset, val_split: float, seed: int):
    if not 0.0 <= val_split < 1.0:
        raise ValueError(f"data.val_split must be in [0, 1), got {val_split}")

    val_count = int(len(dataset) * val_split)
    if val_count == 0:
        return dataset, None

    train_count = len(dataset) - val_count
    return random_split(
        dataset,
        [train_count, val_count],
        generator=torch.Generator().manual_seed(seed),
    )


def make_loader(dataset, data_cfg: dict, device: torch.device, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=shuffle,
        num_workers=data_cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )


def train_epoch(
    optical,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pretrain_cfg: dict,
    epoch: int,
) -> dict[str, float]:
    optical.train()
    totals = {"loss": 0.0, "image_loss": 0.0, "phase_reg": 0.0}
    batch_count = 0
    progress = tqdm(loader, desc=f"Phase pretrain {epoch}/{pretrain_cfg['epochs']}", unit="batch", leave=False)
    for batch_index, batch in enumerate(progress, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss, image_loss, phase_reg = compute_pretrain_loss(optical, batch, device, pretrain_cfg)
        loss.backward()
        clip_value = pretrain_cfg.get("grad_clip")
        if clip_value is not None:
            torch.nn.utils.clip_grad_norm_(optical.optical_plate.parameters(), clip_value)
        optimizer.step()

        totals["loss"] += loss.item()
        totals["image_loss"] += image_loss.item()
        totals["phase_reg"] += phase_reg.item()
        batch_count += 1
        progress.set_postfix(loss=f"{loss.item():.6f}", image=f"{image_loss.item():.6f}")

        max_batches = pretrain_cfg.get("max_batches")
        if max_batches is not None and batch_index >= max_batches:
            break

    return average_metrics(totals, batch_count)


@torch.inference_mode()
def evaluate_epoch(optical, loader: DataLoader, device: torch.device, pretrain_cfg: dict) -> dict[str, float]:
    optical.eval()
    totals = {"loss": 0.0, "image_loss": 0.0, "phase_reg": 0.0}
    batch_count = 0
    progress = tqdm(loader, desc="Phase validation", unit="batch", leave=False)
    for batch in progress:
        loss, image_loss, phase_reg = compute_pretrain_loss(optical, batch, device, pretrain_cfg)
        totals["loss"] += loss.item()
        totals["image_loss"] += image_loss.item()
        totals["phase_reg"] += phase_reg.item()
        batch_count += 1
        progress.set_postfix(loss=f"{loss.item():.6f}", image=f"{image_loss.item():.6f}")

    return average_metrics(totals, batch_count)


def compute_pretrain_loss(optical, batch: dict, device: torch.device, pretrain_cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    return loss, image_loss, phase_reg


def average_metrics(totals: dict[str, float], batch_count: int) -> dict[str, float]:
    return {name: value / max(batch_count, 1) for name, value in totals.items()}


def save_loss_curve(history: dict[str, list[float]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(history["epoch"], history["train_loss"], label="train_total")
    axis.plot(history["epoch"], history["train_image_loss"], label="train_image")
    axis.plot(history["epoch"], history["train_phase_reg"], label="train_phase_reg")
    if any(value is not None for value in history["val_loss"]):
        axis.plot(history["epoch"], history["val_loss"], label="val_total")
        axis.plot(history["epoch"], history["val_image_loss"], label="val_image")
        axis.plot(history["epoch"], history["val_phase_reg"], label="val_phase_reg")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
