from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepoptics.data import DepthImageDataset

from .factory import build_model
from .gradients import sanitize_gradients
from .seed import set_seed


def train(config: dict) -> None:
    set_seed(config["seed"])
    device = torch.device(config["device"])

    data_cfg = config["data"]
    dataset = DepthImageDataset(
        image_dir=data_cfg["image_dir"],
        depth_dir=data_cfg["depth_dir"],
        max_valid_depth_m=data_cfg["max_valid_depth_m"],
        invalid_depth_value_m=data_cfg["invalid_depth_value_m"],
        require_depth=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = build_model(config).to(device)
    training_cfg = config["training"]
    criterion = torch.nn.SmoothL1Loss(reduction="mean")
    optimizer = _make_optimizer(config, model)
    scaler = torch.amp.GradScaler(enabled=training_cfg["amp"])

    for epoch in range(1, training_cfg["epochs"] + 1):
        model.train()
        progress = tqdm(loader, desc=f"Epoch {epoch}/{training_cfg['epochs']}", unit="batch")
        for batch in progress:
            image = batch["image"].to(device, non_blocking=True)
            depth_log = batch["depth_log"].to(device, non_blocking=True)

            with torch.autocast(device.type, enabled=training_cfg["amp"]):
                if config["mode"] == "end2end":
                    pred_depth_log, _, phase_reg = model(image, depth_log)
                    loss = criterion(pred_depth_log, depth_log) + phase_reg
                else:
                    pred_depth_log = model(image)
                    loss = criterion(pred_depth_log, depth_log)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            sanitize_gradients(model, training_cfg.get("grad_clip"))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{loss.item():.6f}")

        _save_checkpoint(model, training_cfg["save_dir"], epoch)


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


def _save_checkpoint(model: torch.nn.Module, save_dir: str, epoch: int) -> None:
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / f"checkpoint_epoch{epoch}.pth")
