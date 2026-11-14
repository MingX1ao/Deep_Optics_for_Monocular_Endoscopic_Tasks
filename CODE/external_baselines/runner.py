"""One-method worker; every seed reloads the same pretrained checkpoint."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import Clips, Frames, seed_worker
from .models import build_adapter


METRICS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3")


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_function(path):
    # Match run_phase_plate_ablation.py without importing unrelated pandas helpers.
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == "compute_depth_metrics"]
    if len(nodes) != 1:
        raise ValueError(f"Expected one compute_depth_metrics function: {path}")
    namespace = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["compute_depth_metrics"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def autocast(config, device):
    if device.type != "cuda" or config["precision"] == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[config["precision"]])


def predict(model, batch, config, device):
    image = batch["image"].to(device, non_blocking=True)
    shading = batch.get("shading")
    if shading is not None:
        shading = shading.to(device, non_blocking=True)
    with autocast(config, device):
        prediction = model(image, shading)
    prediction = prediction.float()
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Non-finite predicted depth; refusing to discard bad pixels")
    return prediction.clamp_min(1e-6)


def masked_loss(prediction, batch, device):
    valid = batch["valid_mask"].to(device, non_blocking=True)
    count = int(valid.sum().item())
    if not count:
        return None, 0
    target = batch["depth_log"].to(device, non_blocking=True)
    values = F.smooth_l1_loss(torch.log(prediction + 1e-8), target, reduction="none")
    loss = values[valid].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite supervised loss")
    return loss, count


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance(config, method, device):
    packages = {}
    for name in ("torch", "torchvision", "numpy", "xformers", "flash-attn", "mamba-ssm", "transformers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    checkpoint = Path(config[f"{method}_checkpoint"])
    paths = ([checkpoint / "dlpe/encoder.pth", checkpoint / "dlpe/depth.pth",
              checkpoint / "lum_generator/decompose_encoder.pth", checkpoint / "lum_generator/decompose.pth"]
             if method == "prism" else [checkpoint])
    return {"python": sys.executable, "packages": packages, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "pretrained_sha256": {str(path): file_hash(path) for path in paths},
            "metrics_sha256": file_hash(config["metrics_script"]),
            "determinism": "Seeded RNGs, loader generators and workers; deterministic algorithms warn_only (some CUDA kernels may remain nondeterministic)."}


def prepare_shading(config, device, datasets):
    repo = Path(config["project_root"]) / "external_repo/PRISM"
    sys.path.insert(0, str(repo))
    from preprocessing.generate_modalities import ShadingGenerator
    root = Path(config["run_dir"]) / "prism_shading_cache"
    root.mkdir(exist_ok=True)
    generator = None
    generated = 0
    for dataset in datasets:
        directory = root / dataset.split
        directory.mkdir(exist_ok=True)
        samples = dataset.samples[:1] if config["dry_run"] else dataset.samples
        for image_path, _, _ in tqdm(samples, desc=f"PRISM shading {dataset.split}"):
            output = directory / f"{image_path.stem}.png"
            if output.is_file():
                continue
            if generator is None:
                generator = ShadingGenerator(Path(config["prism_checkpoint"]) / "lum_generator", device, 288)
            with Image.open(image_path) as image:
                shading = generator(image.convert("RGB"))
            temporary = output.with_suffix(".tmp.png")
            Image.fromarray(shading).save(temporary)
            temporary.replace(output)
            generated += 1
        dataset.shading_root = root
    write_json(root / "manifest.json", {
        "generated_this_call": generated, "generator_size": 288, "range": [0, 255],
        "checkpoint_dir": config["prism_checkpoint"], "dataset": config["dataset"],
        "splits": config["splits"], "note": "Cache shared across seeds; generator frozen; no GT inputs.",
    })
    del generator
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate(model, dataset, config, device, metric_fn, directory, save_predictions, limit=None):
    directory.mkdir(parents=True, exist_ok=True)
    prediction_dir = directory / "predictions"
    if save_predictions:
        prediction_dir.mkdir(exist_ok=True)
    evaluation_data = (torch.utils.data.Subset(dataset, range(min(limit, len(dataset))))
                       if limit is not None else dataset)
    loader = DataLoader(evaluation_data, batch_size=1 if model.streaming else config["batch_size"],
                        shuffle=False, num_workers=config["num_workers"], pin_memory=device.type == "cuda",
                        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(0))
    model.eval()
    model.reset_sequence()
    previous = None
    rows = []
    loss_sum, valid_sum, frames_seen = 0.0, 0, 0
    for batch in tqdm(loader, desc=directory.name, unit="batch"):
        if limit is not None and frames_seen >= limit:
            break
        if model.streaming:
            identity = (int(batch["episode"][0]), int(batch["source_frame"][0]))
            if previous is None or identity != (previous[0], previous[1] + 1):
                model.reset_sequence()
            previous = identity
        prediction = predict(model, batch, config, device)
        loss, count = masked_loss(prediction, batch, device)
        if loss is not None:
            loss_sum += float(loss) * count
            valid_sum += count
        for index, sample_id in enumerate(batch["sample_id"]):
            pred_m = prediction[index, 0].cpu().numpy()
            gt_m = batch["depth_m"][index, 0].numpy()
            valid = batch["valid_mask"][index, 0].numpy()
            if not valid.any():
                raise ValueError(f"No valid test depth: {sample_id}")
            ratio = float(np.median(gt_m[valid]) / np.median(pred_m[valid]))
            if not math.isfinite(ratio) or ratio <= 0:
                raise FloatingPointError(f"Invalid median alignment for {sample_id}")
            for protocol, factor in (("native_scale", 1.0), ("per_image_median", ratio)):
                metrics = metric_fn(gt_m * 1000, pred_m * factor * 1000, mask_valid=valid)
                metrics = {key: float(metrics[key]) for key in METRICS}
                if not all(math.isfinite(value) for value in metrics.values()):
                    raise FloatingPointError(f"Non-finite metrics for {sample_id}")
                rows.append({"sample_id": sample_id, "protocol": protocol,
                             "valid_pixels": int(valid.sum()), "alignment_scale": factor, **metrics})
            if save_predictions:
                # Native-scale arrays plus recorded CSV scale exactly reproduce both protocols.
                np.save(prediction_dir / f"{Path(sample_id).name}_predicted_depth.npy", pred_m)
            frames_seen += 1
    if not valid_sum or not rows:
        raise ValueError("No valid evaluation samples")
    means = {protocol: {key: float(np.mean([row[key] for row in rows if row["protocol"] == protocol]))
                        for key in METRICS} for protocol in ("native_scale", "per_image_median")}
    fields = ("sample_id", "protocol", "valid_pixels", "alignment_scale", *METRICS)
    write_csv(directory / "per_frame_metrics.csv", rows, fields)
    write_json(directory / "metrics.json", {"test_samples": frames_seen,
               "test_loss": loss_sum / valid_sum, "metrics": means})
    model.reset_sequence()
    return means, loss_sum / valid_sum


@torch.no_grad()
def calibrate_relative_scale(model, train, config, device):
    requested = config["calibration_frames"]
    if not model.relative or requested == 0:
        return {"scale": 1.0, "training_sample_ids": [], "source": "native"}
    model.eval()
    indices = np.unique(np.linspace(0, len(train) - 1, min(requested, len(train))).astype(int))
    if config["dry_run"]:
        indices = [0]
    log_ratios, ids = [], []
    for index in tqdm(indices, desc="Fit scale on training frames only"):
        sample = train[int(index)]
        batch = {key: value[None] for key, value in sample.items() if isinstance(value, torch.Tensor)}
        prediction = predict(model, batch, config, device)[0, 0].cpu().numpy()
        valid = sample["valid_mask"][0].numpy()
        gt = sample["depth_m"][0].numpy()
        if not valid.any():
            continue
        ratio = float(np.median(gt[valid]) / np.median(prediction[valid]))
        if not math.isfinite(ratio) or ratio <= 0:
            raise FloatingPointError("Invalid train-only calibration ratio")
        log_ratios.append(math.log(ratio))
        ids.append(sample["sample_id"])
    if not ids:
        raise ValueError("No valid training frames for calibration")
    scale = math.exp(float(np.mean(log_ratios)))
    model.depth_scale.fill_(scale)
    return {"scale": scale, "training_sample_ids": ids,
            "source": "geometric_mean_of_train_frame_median_ratios", "fixed_during_finetuning": True}


def train_epoch(model, loader, optimizer, scaler, config, device, step_limit=None):
    model.train()
    total_loss, total_pixels, updates = 0.0, 0, 0
    for batch in tqdm(loader, desc="Fine-tune", unit="batch"):
        if step_limit is not None and updates >= step_limit:
            break
        optimizer.zero_grad(set_to_none=True)
        if model.streaming:
            model.reset_sequence()
            # Batch size 1; preserve every clip's frame order. Backward per frame
            # bounds ViT-L memory and implements explicit truncated BPTT.
            length = batch["image"].shape[1]
            microbatches = [{key: value[:, index] for key, value in batch.items()}
                            for index in range(length)]
        else:
            microbatches = [batch]
        batch_valid = 0
        for microbatch in microbatches:
            model.detach_sequence()
            prediction = predict(model, microbatch, config, device)
            loss, count = masked_loss(prediction, microbatch, device)
            if loss is None:
                continue
            scaler.scale(loss / len(microbatches)).backward()
            total_loss += float(loss.detach()) * count
            total_pixels += count
            batch_valid += count
        if batch_valid:
            scaler.unscale_(optimizer)
            # Fail rather than silently masking non-finite gradients in the comparison.
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            updates += 1
        model.reset_sequence()
    if not total_pixels:
        raise ValueError("No valid training depth")
    return total_loss / total_pixels, updates


def save_checkpoint(path, model, optimizer, scaler, seed, epoch, config, calibration, history, generator):
    temporary = path.with_suffix(".tmp.pt")
    torch.save({"method": model.method, "seed": seed, "epoch": epoch,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "calibration": calibration,
                "config": config, "history": history, "loader_rng": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "python_rng": random.getstate()}, temporary)
    temporary.replace(path)


def run_seed(config, method, seed, device, train, test, method_provenance, metric_fn):
    directory = Path(config["run_dir"]) / method / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    seed_everything(seed)
    model = build_adapter(config, method).to(device)
    model.reset_sequence()
    write_json(directory / "provenance.json", {**method_provenance, "seed": seed,
               "input_size": model.size, "relative_native_output": model.relative,
               "endoomni_backbone": getattr(model, "encoder_name", None)})
    history = []
    started = time.monotonic()
    zero_metrics, zero_loss = evaluate(model, test, config, device, metric_fn,
                                      directory / "zero_shot", config["save_predictions"] != "none",
                                      limit=1 if config["dry_run"] else None)
    history.append({"stage": "zero_shot", "epoch": 0, "train_loss": None,
                    "test_loss": zero_loss, "metrics": zero_metrics})
    summary = {"method": method, "seed": seed, "status": "running", "stages": history}
    write_json(directory / "summary.json", summary)
    calibration = calibrate_relative_scale(model, train, config, device)
    write_json(directory / "calibration.json", calibration)
    generator = torch.Generator().manual_seed(seed)
    training_data = Clips(train, config["clip_length"]) if model.streaming else train
    if config["dry_run"]:
        # The first frame's PRISM cache is sufficient; avoid precomputing the dataset.
        training_data = torch.utils.data.Subset(training_data, [0])
    loader = DataLoader(training_data, batch_size=1 if model.streaming else config["batch_size"],
                        shuffle=True, num_workers=config["num_workers"], worker_init_fn=seed_worker,
                        generator=generator, pin_memory=device.type == "cuda", drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["precision"] == "fp16")
    epochs = 1 if config["dry_run"] else config["epochs"]
    for epoch in range(1, epochs + 1):
        train_loss, updates = train_epoch(model, loader, optimizer, scaler, config, device,
                                         step_limit=1 if config["dry_run"] else None)
        print(f"{method} seed={seed} epoch={epoch} loss={train_loss:.6f} updates={updates}", flush=True)
        save_predictions = config["save_predictions"] == "all" or (
            config["save_predictions"] == "final" and epoch == epochs)
        metrics, test_loss = evaluate(model, test, config, device, metric_fn,
                                     directory / f"epoch_{epoch:03d}", save_predictions,
                                     limit=1 if config["dry_run"] else None)
        history.append({"stage": "finetuned", "epoch": epoch, "train_loss": train_loss,
                        "test_loss": test_loss, "optimizer_updates": updates, "metrics": metrics})
        if not config["dry_run"]:
            save_checkpoint(directory / "latest.pt", model, optimizer, scaler, seed, epoch,
                            config, calibration, history, generator)
            if config["save_every_checkpoint"]:
                save_checkpoint(directory / f"epoch_{epoch:03d}.pt", model, optimizer, scaler,
                                seed, epoch, config, calibration, history, generator)
        summary.update(status="dry_run_passed" if config["dry_run"] else "running",
                       calibration=calibration, elapsed_seconds=time.monotonic() - started)
        write_json(directory / "summary.json", summary)
        history_rows = [{"epoch": stage["epoch"], "stage": stage["stage"], "protocol": protocol,
                         "train_loss": stage["train_loss"], "test_loss": stage["test_loss"], **values}
                        for stage in history for protocol, values in stage["metrics"].items()]
        write_csv(directory / "training_history.csv", history_rows,
                  ("epoch", "stage", "protocol", "train_loss", "test_loss", *METRICS))
    summary["status"] = "dry_run_passed" if config["dry_run"] else "complete"
    write_json(directory / "summary.json", summary)
    del optimizer, model, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_method(config, method):
    torch.set_num_threads(config["cpu_threads"])
    device = torch.device(os.environ.get("EXTERNAL_BASELINE_DEVICE", config["devices"][0]))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)
        if config["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bf16; use --precision fp16 or fp32")
    if method == "endostreamdepth" and device.type != "cuda":
        raise ValueError("The native Mamba/Triton implementation requires a CUDA device")
    train = Frames(config, config["train_split"], limit=config["max_train_samples"])
    test = Frames(config, config["test_split"], limit=config["max_test_samples"])
    method_dir = Path(config["run_dir"]) / method
    method_dir.mkdir(exist_ok=False)
    method_provenance = provenance(config, method, device)
    write_json(method_dir / "provenance.json", method_provenance)
    metric_fn = metric_function(config["metrics_script"])
    if method == "prism":
        prepare_shading(config, device, (train, test))
    for seed in config["seeds"]:
        print(f"{method}: seed {seed}; train={len(train)} test={len(test)}", flush=True)
        run_seed(config, method, seed, device, train, test, method_provenance, metric_fn)
