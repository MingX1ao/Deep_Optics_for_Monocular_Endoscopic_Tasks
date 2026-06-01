import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    amp: bool,
) -> float:
    model.eval()
    criterion = torch.nn.SmoothL1Loss(reduction="mean")
    total_loss = 0.0
    total_batches = 0

    for batch in tqdm(loader, desc="Validation", unit="batch", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        depth_log = batch["depth_log"].to(device, non_blocking=True)

        with torch.autocast(device.type, enabled=amp):
            if mode == "end2end":
                pred_depth_log, _, phase_reg = model(image, depth_log)
                loss = criterion(pred_depth_log, depth_log) + phase_reg
            else:
                pred_depth_log = model(image)
                loss = criterion(pred_depth_log, depth_log)

        total_loss += loss.item()
        total_batches += 1

    model.train()
    return total_loss / max(total_batches, 1)
