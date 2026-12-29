from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import yaml

from .runtime import (
    build_dataset,
    build_model,
    evaluate_model,
    load_phase_plate_checkpoint,
    sanitize_gradients,
    set_seed,
    validate_phase_plate_optics_config,
)


def train(
    config: dict,
    run_id: str | None = None,
    phase_plate_checkpoint: str | Path | None = None,
    phase_plate_checkpoint_name: str = "best.pt",
) -> None:
    set_seed(config["seed"])
    device = torch.device(config["device"])

    data_cfg = config["data"]
    dataset = build_dataset(data_cfg, require_depth=True)
    validation_split = data_cfg.get("validation_split")
    if validation_split:
        validation_cfg = {**data_cfg, "split": validation_split}
        train_set = dataset
        val_set = build_dataset(validation_cfg, require_depth=True)
        val_count = len(val_set)
    else:
        val_count = int(len(dataset) * data_cfg["val_split"])
        train_count = len(dataset) - val_count
        train_set, val_set = random_split(
            dataset,
            [train_count, val_count],
            generator=torch.Generator().manual_seed(config["seed"]),
        )

    train_loader = DataLoader(
        train_set,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = (
        DataLoader(
            val_set,
            batch_size=data_cfg["batch_size"],
            shuffle=False,
            num_workers=data_cfg["num_workers"],
            pin_memory=device.type == "cuda",
        )
        if val_count > 0
        else None
    )

    model = build_model(config).to(device)
    loaded_phase_plate_path = None
    if phase_plate_checkpoint is not None:
        if config["mode"] != "end2end":
            raise ValueError("--phase-plate-checkpoint is only valid when config.mode is end2end")
        pretrain_config_path = validate_phase_plate_optics_config(config, phase_plate_checkpoint)
        loaded_phase_plate_path = load_phase_plate_checkpoint(
            model.optical.optical_plate,
            phase_plate_checkpoint,
            device,
            phase_plate_checkpoint_name,
        )
        config["phase_plate_init"] = {
            "checkpoint": str(loaded_phase_plate_path),
            "checkpoint_name": phase_plate_checkpoint_name,
            "config": str(pretrain_config_path),
        }
    training_cfg = config["training"]
    criterion = torch.nn.SmoothL1Loss(reduction="mean")
    optimizer = _make_optimizer(config, model)
    scaler = torch.amp.GradScaler(enabled=training_cfg["amp"])
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(training_cfg["save_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    best_loss = float("inf")
    history = {"epoch": [], "train_loss": [], "val_loss": []}

    for epoch in range(1, training_cfg["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{training_cfg['epochs']}", unit="batch", leave=False)
        for batch in progress:
            image = batch["image"].to(device, non_blocking=True)
            depth_log = batch["depth_log"].to(device, non_blocking=True)

            with torch.autocast(device.type, enabled=training_cfg["amp"]):
                if config["mode"] == "end2end":
                    pred_depth_log, _, phase_reg = model(image, depth_log)
                    loss = criterion(pred_depth_log, depth_log) + phase_reg * training_cfg.get("phase_regularization_weight", 1.0)
                else:
                    loss = criterion(model(image), depth_log)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            sanitize_gradients(model, training_cfg.get("grad_clip"))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss += loss.item()
            batch_count += 1
            progress.set_postfix(loss=f"{loss.item():.6f}")

        train_loss = epoch_loss / max(batch_count, 1)
        val_loss = None
        should_validate = val_count > 0 and (epoch % training_cfg["eval_interval"] == 0 or epoch == training_cfg["epochs"])
        if should_validate:
            val_loss = evaluate_model(
                model,
                val_loader,
                device=device,
                mode=config["mode"],
                amp=training_cfg["amp"],
            )
            print(f"Validation loss: {val_loss:.6f}")

        selection_loss = val_loss if val_count > 0 else train_loss
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        checkpoint = {
            "epoch": epoch,
            "run_id": run_id,
            "mode": config["mode"],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "selection_loss": selection_loss,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "history": history,
        }
        torch.save(checkpoint, run_dir / "latest.pt")
        if selection_loss is not None and selection_loss < best_loss:
            best_loss = selection_loss
            torch.save(checkpoint, run_dir / "best.pt")
        save_loss_curve(history, run_dir / "loss_curve.png")


def _make_optimizer(config: dict, model: torch.nn.Module) -> torch.optim.Optimizer:
    training_cfg = config["training"]
    if config["mode"] == "end2end":
        return torch.optim.Adam(
            [
                {"params": model.reconstruction_net.parameters(), "lr": training_cfg["lr_cnn"]},
                {"params": model.optical.parameters(), "lr": training_cfg["lr_optics"]},
            ],
            weight_decay=training_cfg["weight_decay"],
        )
    return torch.optim.Adam(
        model.parameters(),
        lr=training_cfg["lr_cnn"],
        weight_decay=training_cfg["weight_decay"],
    )


def save_loss_curve(history: dict[str, list[float | None]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(history["epoch"], history["train_loss"], label="train")
    val_points = [(epoch, loss) for epoch, loss in zip(history["epoch"], history["val_loss"]) if loss is not None]
    if val_points:
        epochs, losses = zip(*val_points)
        axis.plot(epochs, losses, label="val")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
