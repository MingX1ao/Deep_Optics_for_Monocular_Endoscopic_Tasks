#!/usr/bin/env python3
"""Fine-tune and evaluate the real-data phase-plate ablation experiment."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import json
import math
import multiprocessing as mp
from pathlib import Path
import statistics
import sys
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "CODE") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "CODE"))

from deepoptics.training.runtime import (  # noqa: E402
    build_dataset,
    build_model,
    load_config,
    load_model_checkpoint_state,
    sanitize_gradients,
    set_seed,
)


METRIC_NAMES = ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3")
METRIC_DEPTH_UNIT = "millimeter"
DEFAULT_SEEDS = (42, 3407, 2024, 2025, 7777)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune the pretrained reconstruction network independently on real RGB data "
            "with and without the phase plate, then evaluate both held-out splits."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs/end2end/20260609_165217/best.pt",
        help="End-to-end checkpoint whose reconstruction_net weights initialize both arms.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--with-phase-plate-case",
        required=True,
        help="Case directory under --dataset-root for data captured with the phase plate.",
    )
    parser.add_argument(
        "--without-phase-plate-case",
        required=True,
        help="Case directory under --dataset-root for data captured without the phase plate.",
    )
    parser.add_argument("--train-split", default="train")
    parser.add_argument(
        "--test-split",
        default="val",
        help="Held-out split used for per-epoch validation and final testing.",
    )
    parser.add_argument(
        "--metrics-script",
        type=Path,
        default=PROJECT_ROOT / "tmp/evaluate_effects.py",
        help="Python file providing compute_depth_metrics(gt, pred, mask_valid=...).",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--save-epochs",
        nargs="+",
        type=int,
        default=[2, 5, 10],
        help="Epochs to save checkpoints, test predictions, and metrics (default: 2 5 10).",
    )
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, help="Run one seed with the original output layout.")
    seed_group.add_argument("--seeds", nargs="+", type=int, default=None,
                            help=f"Run multiple seeds (default: {DEFAULT_SEEDS}).")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["cuda:0", "cuda:1"],
        help="Devices assigned to experiment arms in order. Two CUDA devices run both arms concurrently.",
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--depth-unit-scale", type=float, default=1.0e-3)
    parser.add_argument("--max-valid-depth-m", type=float, default=0.2)
    parser.add_argument("--invalid-depth-value-m", type=float, default=0.2)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/phase_plate_ablation",
    )
    parser.add_argument("--run-id", help="Output directory name; defaults to the current timestamp.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, datasets, metric function, and checkpoint compatibility without training.",
    )
    args = parser.parse_args()
    args.single_seed = args.seed is not None
    args.seeds = [args.seed] if args.single_seed else (args.seeds or list(DEFAULT_SEEDS))
    args.seed = args.seeds[0]
    return args


def experiment_cases(args: argparse.Namespace) -> tuple[tuple[str, str], ...]:
    return (
        ("with_phase_plate", args.with_phase_plate_case),
        ("without_phase_plate", args.without_phase_plate_case),
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    base_config = load_config(checkpoint_config_path(args.checkpoint))
    model_config = make_model_config(base_config, args)
    load_metric_function(args.metrics_script)
    reconstruction_state(args.checkpoint, model_config, torch.device("cpu"))

    for label, case in experiment_cases(args):
        train_set = build_case_dataset(model_config, case, args.train_split)
        test_set = build_case_dataset(model_config, case, args.test_split)
        print(f"{label}: case={case}, train={len(train_set)}, test={len(test_set)}")

    if args.dry_run:
        print("Dry run passed: checkpoint, metric function, and both dataset arms are valid.")
        return

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("--run-id must be a directory name")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    save_experiment_config(run_dir, args, model_config)

    if args.single_seed:
        run_seed(args, model_config, run_dir)
        print(f"Ablation experiment complete: {run_dir}")
        return

    statuses = {str(seed): {"status": "pending"} for seed in args.seeds}
    write_json(run_dir / "status.json", statuses)
    for seed in args.seeds:
        seed_args = argparse.Namespace(**vars(args))
        seed_args.seed = seed
        seed_config = make_model_config(base_config, seed_args)
        seed_dir = run_dir / f"seed_{seed}"
        seed_dir.mkdir()
        save_experiment_config(seed_dir, seed_args, seed_config)
        statuses[str(seed)] = {"status": "running", "started_at": datetime.now().astimezone().isoformat()}
        write_json(run_dir / "status.json", statuses)
        print(f"Starting seed {seed}: {seed_dir}", flush=True)
        try:
            run_seed(seed_args, seed_config, seed_dir)
        except Exception as error:
            import traceback
            traceback.print_exc()
            statuses[str(seed)].update(status="failed", error=str(error))
        else:
            statuses[str(seed)]["status"] = "complete"
        statuses[str(seed)]["finished_at"] = datetime.now().astimezone().isoformat()
        write_json(run_dir / "status.json", statuses)
        aggregate_results(run_dir, args.epochs, args.seeds)
    print(f"Results: {run_dir}", flush=True)
    if any(item["status"] == "failed" for item in statuses.values()):
        raise SystemExit("Some seeds failed; inspect status.json and the experiment log.")


def run_seed(args: argparse.Namespace, model_config: dict, run_dir: Path) -> None:
    jobs = []
    for index, (label, case) in enumerate(experiment_cases(args)):
        device = args.devices[index % len(args.devices)]
        jobs.append((label, case, device, index))

    summaries = {}
    if len(set(device for _, _, device, _ in jobs)) == len(jobs):
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(jobs), mp_context=context) as executor:
            futures = {
                executor.submit(run_experiment_arm, label, case, device, index, args, model_config, run_dir): label
                for label, case, device, index in jobs
            }
            for future in as_completed(futures):
                label, summary = future.result()
                summaries[label] = summary
    else:
        for label, case, device, index in jobs:
            result_label, summary = run_experiment_arm(label, case, device, index, args, model_config, run_dir)
            summaries[result_label] = summary

    write_summary(run_dir, summaries)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def aggregate_results(run_dir: Path, final_epoch: int, seeds: list[int]) -> None:
    """Aggregate sample-averaged metrics across seeds; variance/std use ddof=1."""
    rows = []
    for seed in seeds:
        seed_dir = run_dir / f"seed_{seed}"
        # Only paired, fully completed experiments contribute to the aggregate.
        if not (seed_dir / "summary.json").is_file():
            continue
        paired = defaultdict(dict)
        for label in ("with_phase_plate", "without_phase_plate"):
            with (seed_dir / label / "training_history.csv").open(newline="") as handle:
                history = list(csv.DictReader(handle))
            for entry in history:
                epoch = int(entry["epoch"])
                row = {
                    "experiment": label, "seed": seed,
                    "stage": "baseline" if epoch == 0 else ("final" if epoch == final_epoch else "fine_tuned"),
                    "epoch": epoch,
                    "train_loss": float(entry["train_loss"]) if entry["train_loss"] else None,
                    "test_loss": float(entry["val_loss"]),
                    **{name: float(entry[name]) for name in METRIC_NAMES},
                }
                rows.append(row)
                paired[epoch][label] = row
        for epoch, arms in paired.items():
            with_row, without_row = arms["with_phase_plate"], arms["without_phase_plate"]
            rows.append({
                "experiment": "delta_with_minus_without", "seed": seed,
                "stage": with_row["stage"], "epoch": epoch,
                **{name: (with_row[name] - without_row[name]) if with_row[name] is not None else None
                   for name in ("train_loss", "test_loss", *METRIC_NAMES)},
            })
    if not rows:
        return
    fields = ("experiment", "seed", "stage", "epoch", "train_loss", "test_loss", *METRIC_NAMES)
    write_rows(run_dir / "per_seed_results.csv", rows, fields)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["stage"], row["epoch"])].append(row)
    aggregates = []
    for (label, stage, epoch), members in groups.items():
        result = {"experiment": label, "stage": stage, "epoch": epoch,
                  "n_seeds": len(members), "seeds": ";".join(str(row["seed"]) for row in members)}
        for name in ("train_loss", "test_loss", *METRIC_NAMES):
            values = [row[name] for row in members if row[name] is not None]
            result[f"{name}_mean"] = statistics.mean(values) if values else None
            result[f"{name}_var"] = statistics.variance(values) if len(values) > 1 else None
            result[f"{name}_std"] = statistics.stdev(values) if len(values) > 1 else None
        aggregates.append(result)
    write_rows(run_dir / "aggregate_results.csv", aggregates, list(aggregates[0]))
    write_json(run_dir / "aggregate_results.json", {
        "variance_ddof": 1, "std_ddof": 1, "expected_seeds": seeds,
        "metric_depth_unit": METRIC_DEPTH_UNIT, "results": aggregates,
    })


def run_experiment_arm(
    label: str,
    case: str,
    device_name: str,
    progress_position: int,
    args: argparse.Namespace,
    model_config: dict,
    run_dir: Path,
) -> tuple[str, dict]:
    worker_args = argparse.Namespace(**vars(args))
    worker_args.device = device_name
    worker_args.progress_position = progress_position
    worker_config = {**model_config, "device": device_name}
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    arm_dir = run_dir / label
    arm_dir.mkdir()
    set_seed(args.seed)
    train_set = build_case_dataset(worker_config, case, args.train_split)
    test_set = build_case_dataset(worker_config, case, args.test_split)
    initial_state = reconstruction_state(args.checkpoint, worker_config, torch.device("cpu"))
    metric_fn = load_metric_function(args.metrics_script)

    model = build_model(worker_config).to(device)
    model.load_state_dict(initial_state, strict=True)
    print(f"{label}: evaluating pretrained baseline on {device_name}")
    baseline_rows, baseline_mean, baseline_loss = evaluate_model(
        model,
        test_set,
        device,
        worker_args,
        metric_fn,
        arm_dir / "baseline_predictions",
    )
    write_metric_csv(arm_dir / "baseline_metrics.csv", baseline_rows, baseline_mean)
    print_summary(f"{label} baseline", baseline_mean)

    print(f"{label}: starting fine-tuning on {device_name}")
    training_summary = train_model(
        model,
        train_set,
        test_set,
        device,
        worker_args,
        metric_fn,
        arm_dir,
        baseline_mean,
        baseline_loss,
    )
    rows, mean, final_loss = evaluate_model(
        model,
        test_set,
        device,
        worker_args,
        metric_fn,
        arm_dir / "predictions",
    )
    write_metric_csv(arm_dir / "metrics.csv", rows, mean)
    summary = {
        "case": case,
        "device": device_name,
        "test_samples": len(rows),
        "baseline_val_loss": baseline_loss,
        "baseline": baseline_mean,
        "final_val_loss": final_loss,
        **training_summary,
        **mean,
    }
    print_summary(label, mean)
    return label, summary


def validate_args(args: argparse.Namespace) -> None:
    if len(args.seeds) != len(set(args.seeds)) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        raise ValueError("Seeds must be unique integers in [0, 2**32)")
    if args.epochs < 1 and not args.dry_run:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    if any(epoch < 1 for epoch in args.save_epochs):
        raise ValueError("--save-epochs must contain positive epoch numbers")
    args.save_epochs = sorted(set(args.save_epochs))
    skipped_epochs = [epoch for epoch in args.save_epochs if epoch > args.epochs]
    if skipped_epochs and not args.dry_run:
        print(f"Snapshot epochs {skipped_epochs} exceed --epochs {args.epochs} and will not be saved.")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.dataset_root}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.metrics_script.is_file():
        raise FileNotFoundError(f"Metrics script not found: {args.metrics_script}")
    if not args.devices:
        raise ValueError("At least one device must be supplied with --devices")
    for device_name in args.devices:
        device = torch.device(device_name)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"CUDA was requested ({device_name}) but is not available")
            index = device.index if device.index is not None else torch.cuda.current_device()
            if index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"CUDA device {device_name} does not exist; found {torch.cuda.device_count()} device(s)"
                )


def checkpoint_config_path(checkpoint: Path) -> Path:
    config_path = checkpoint.parent / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Checkpoint config not found: {config_path}")
    return config_path


def make_model_config(base_config: dict, args: argparse.Namespace) -> dict:
    # Real sensor RGB is already optically modulated, so only the reconstruction UNet is run.
    return {
        "seed": args.seed,
        "device": args.devices[0],
        "mode": "unet",
        "data": {
            "dataset_root": str(args.dataset_root),
            "split": args.train_split,
            "cases": [],
            "depth_unit_scale": args.depth_unit_scale,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "invalid_depth_value_m": args.invalid_depth_value_m,
            "max_valid_depth_m": args.max_valid_depth_m,
        },
        "model": base_config["model"],
        "training": {
            "epochs": args.epochs,
            "save_epochs": args.save_epochs,
            "checkpoint_selection": "min_val_loss",
            "lr_cnn": args.lr,
            "weight_decay": args.weight_decay,
            "amp": args.amp,
            "grad_clip": args.grad_clip,
        },
    }


def build_case_dataset(config: dict, case: str, split: str):
    data_config = {**config["data"], "cases": [case], "split": split}
    return build_dataset(data_config, require_depth=True)


def reconstruction_state(checkpoint: Path, config: dict, device: torch.device) -> dict:
    full_state = load_model_checkpoint_state(checkpoint, device)
    prefix = "reconstruction_net."
    state = {key.removeprefix(prefix): value for key, value in full_state.items() if key.startswith(prefix)}
    if not state:
        state = full_state

    expected = build_model(config).state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = sorted(
        key for key in set(expected) & set(state) if expected[key].shape != state[key].shape
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            "Reconstruction checkpoint is incompatible with the configured model: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}, shape_mismatch={mismatched[:5]}"
        )
    return {key: value.detach().cpu() for key, value in state.items()}


def load_metric_function(path: Path) -> Callable:
    # Load only the metric function: evaluate_effects.py imports pandas for its unrelated
    # folder/CSV helper, while compute_depth_metrics itself requires only NumPy.
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    definitions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "compute_depth_metrics"
    ]
    if not definitions:
        raise AttributeError(f"{path} does not define compute_depth_metrics")
    namespace = {"np": np}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    metric_fn = namespace.get("compute_depth_metrics")
    if not callable(metric_fn):
        raise AttributeError(f"{path} does not define callable compute_depth_metrics")
    return metric_fn


def make_loader(dataset, args: argparse.Namespace, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.num_workers > 0,
    )


def train_model(
    model: torch.nn.Module,
    train_set,
    validation_set,
    device: torch.device,
    args: argparse.Namespace,
    metric_fn: Callable,
    arm_dir: Path,
    baseline_metrics: dict[str, float],
    baseline_loss: float,
) -> dict:
    loader = make_loader(train_set, args, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp_enabled)
    history = [
        {
            "epoch": 0,
            "train_loss": None,
            "val_loss": baseline_loss,
            **baseline_metrics,
        }
    ]
    history_fields = ("epoch", "train_loss", "val_loss", *METRIC_NAMES)
    write_rows(arm_dir / "training_history.csv", history, history_fields)
    append_training_log(arm_dir / "training.log", arm_dir.name, history[0])
    best_loss = math.inf
    best_epoch = None
    epoch_results = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_valid = 0
        progress = tqdm(
            loader,
            desc=f"{arm_dir.name} epoch {epoch}/{args.epochs}",
            unit="batch",
            position=args.progress_position,
        )
        for batch in progress:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["depth_log"].to(device, non_blocking=True)
            valid = batch["valid_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp_enabled):
                prediction = predict_depth_log(model, image)
                pixel_loss = F.smooth_l1_loss(prediction, target, reduction="none")
                valid_count = int(valid.sum().item())
                if valid_count == 0:
                    continue
                loss = pixel_loss[valid].mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            sanitize_gradients(model, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * valid_count
            total_valid += valid_count
            progress.set_postfix(loss=f"{loss.item():.6f}")

        if total_valid == 0:
            raise RuntimeError(f"No valid training depth pixels found in {arm_dir.name}")
        epoch_loss = total_loss / total_valid
        save_epoch = epoch in args.save_epochs
        validation_rows, validation_metrics, validation_loss = evaluate_model(
            model,
            validation_set,
            device,
            args,
            metric_fn,
            prediction_dir=arm_dir / f"epoch_{epoch:03d}_predictions" if save_epoch else None,
        )
        epoch_row = {
            "epoch": epoch,
            "train_loss": epoch_loss,
            "val_loss": validation_loss,
            **validation_metrics,
        }
        history.append(epoch_row)
        save_checkpoint(arm_dir / "latest.pt", model, optimizer, epoch, epoch_loss, history)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            save_checkpoint(arm_dir / "best.pt", model, optimizer, epoch, epoch_loss, history)
        if save_epoch:
            save_checkpoint(arm_dir / f"epoch_{epoch:03d}.pt", model, optimizer, epoch, epoch_loss, history)
            write_metric_csv(arm_dir / f"epoch_{epoch:03d}_metrics.csv", validation_rows, validation_metrics)
            epoch_results[str(epoch)] = {"val_loss": validation_loss, **validation_metrics}
        write_rows(arm_dir / "training_history.csv", history, history_fields)
        append_training_log(arm_dir / "training.log", arm_dir.name, epoch_row)
        values = ", ".join(f"{key}={epoch_row[key]:.6f}" for key in history_fields[1:])
        print(f"{arm_dir.name}: epoch={epoch}, {values}")

    # The model remains at the final epoch for the original final predictions/metrics.
    return {"best_epoch": best_epoch, "best_val_loss": best_loss, "epoch_results": epoch_results}


def save_checkpoint(path: Path, model, optimizer, epoch: int, loss: float, history: list[dict]) -> None:
    torch.save(
        {
            "epoch": epoch,
            "mode": "unet",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_loss": loss,
            "val_loss": history[-1]["val_loss"],
            "history": history,
        },
        path,
    )


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    test_set,
    device: torch.device,
    args: argparse.Namespace,
    metric_fn: Callable,
    prediction_dir: Path | None,
) -> tuple[list[dict], dict[str, float], float]:
    loader = make_loader(test_set, args, shuffle=False)
    if prediction_dir is not None:
        prediction_dir.mkdir(parents=True)
    model.eval()
    rows = []
    amp_enabled = args.amp and device.type == "cuda"
    total_loss = 0.0
    total_valid = 0
    evaluation_name = prediction_dir.parent.name if prediction_dir is not None else "validation"

    for batch in tqdm(
        loader,
        desc=f"{evaluation_name} on {args.device}",
        unit="batch",
        position=args.progress_position,
    ):
        image = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp_enabled):
            pred_log = predict_depth_log(model, image)
        target_log = batch["depth_log"].to(device, non_blocking=True)
        valid_tensor = batch["valid_mask"].to(device, non_blocking=True)
        valid_count = int(valid_tensor.sum().item())
        if valid_count:
            loss = F.smooth_l1_loss(pred_log, target_log, reduction="none")[valid_tensor].sum()
            total_loss += float(loss.item())
            total_valid += valid_count
        pred_m = torch.exp(pred_log.float()).cpu().numpy()
        gt_m = batch["depth_m"].numpy()
        valid = batch["valid_mask"].numpy()

        for index, sample_id in enumerate(batch["sample_id"]):
            prediction = pred_m[index].squeeze(0).astype(np.float32)
            ground_truth = gt_m[index].squeeze(0).astype(np.float32)
            mask = valid[index].squeeze(0) & np.isfinite(prediction) & (prediction < 1.0)
            if not np.any(mask):
                raise RuntimeError(f"No valid evaluation pixels for {sample_id}")
            # The dataset and network use metres internally.  Report depth metrics in
            # millimetres because this is the unit used by the bronchoscopy data and
            # makes the RMSE directly interpretable for this experiment.  Keep the
            # saved prediction arrays in metres for training/visualisation consistency.
            metrics = metric_fn(
                ground_truth * 1000.0,
                prediction * 1000.0,
                mask_valid=mask,
            )
            clean_metrics = {name: float(metrics[name]) for name in METRIC_NAMES}
            if not all(math.isfinite(value) for value in clean_metrics.values()):
                raise RuntimeError(f"Non-finite metric produced for {sample_id}: {clean_metrics}")
            rows.append({"sample_id": sample_id, "valid_pixels": int(mask.sum()), **clean_metrics})
            if prediction_dir is not None:
                np.save(prediction_dir / f"{Path(sample_id).name}_predicted_depth.npy", prediction)

    if total_valid == 0:
        raise RuntimeError(f"No valid validation depth pixels found for {args.device}")
    mean = {name: float(np.mean([row[name] for row in rows])) for name in METRIC_NAMES}
    return rows, mean, total_loss / total_valid


def append_training_log(path: Path, label: str, row: dict) -> None:
    values = ", ".join(
        f"{key}={format_log_value(value)}" for key, value in row.items() if key != "epoch"
    )
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} {label} epoch={row['epoch']} {values}\n")


def format_log_value(value) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def predict_depth_log(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Pad real 200x200 frames for the four-level UNet, then restore their extent."""
    height, width = image.shape[-2:]
    padded_height = math.ceil(height / 16) * 16
    padded_width = math.ceil(width / 16) * 16
    pad_height = padded_height - height
    pad_width = padded_width - width
    left = pad_width // 2
    right = pad_width - left
    top = pad_height // 2
    bottom = pad_height - top
    if pad_height or pad_width:
        image = F.pad(image, (left, right, top, bottom), mode="reflect")
    prediction = model(image)
    return prediction[..., top : top + height, left : left + width]


def write_metric_csv(path: Path, rows: list[dict], mean: dict[str, float]) -> None:
    fieldnames = ("sample_id", "valid_pixels", *METRIC_NAMES)
    write_rows(path, rows, fieldnames)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writerow({"sample_id": "mean", **mean})


def write_rows(path: Path, rows: list[dict], fieldnames) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_experiment_config(run_dir: Path, args: argparse.Namespace, config: dict) -> None:
    payload = {
        "checkpoint": str(args.checkpoint.resolve()),
        "metrics_script": str(args.metrics_script.resolve()),
        "metric_depth_unit": METRIC_DEPTH_UNIT,
        "devices": args.devices,
        "seeds": args.seeds,
        "train_split": args.train_split,
        "test_split": args.test_split,
        "experiments": dict(experiment_cases(args)),
        **config,
    }
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def write_summary(run_dir: Path, summaries: dict) -> None:
    with_metrics = summaries["with_phase_plate"]
    without_metrics = summaries["without_phase_plate"]
    deltas = {name: with_metrics[name] - without_metrics[name] for name in METRIC_NAMES}
    baseline_deltas = {
        name: with_metrics["baseline"][name] - without_metrics["baseline"][name]
        for name in METRIC_NAMES
    }
    improvements = {
        label: {name: values[name] - values["baseline"][name] for name in METRIC_NAMES}
        for label, values in summaries.items()
    }
    payload = {
        **summaries,
        "baseline_delta_with_minus_without": baseline_deltas,
        "final_delta_with_minus_without": deltas,
        "fine_tuning_change_final_minus_baseline": improvements,
    }
    common_epochs = sorted(
        set(with_metrics.get("epoch_results", {})) & set(without_metrics.get("epoch_results", {})),
        key=int,
    )
    epoch_deltas = {
        epoch: {
            name: with_metrics["epoch_results"][epoch][name] - without_metrics["epoch_results"][epoch][name]
            for name in METRIC_NAMES
        }
        for epoch in common_epochs
    }
    payload["epoch_delta_with_minus_without"] = epoch_deltas
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    rows = []
    for label, values in summaries.items():
        rows.append({"experiment": f"{label}_baseline", **values["baseline"]})
        for epoch, metrics in sorted(values.get("epoch_results", {}).items(), key=lambda item: int(item[0])):
            rows.append({"experiment": f"{label}_epoch_{int(epoch):03d}", **{name: metrics[name] for name in METRIC_NAMES}})
        rows.append({"experiment": label, **{name: values[name] for name in METRIC_NAMES}})
        rows.append({"experiment": f"{label}_final_minus_baseline", **improvements[label]})
    rows.append({"experiment": "baseline_delta_with_minus_without", **baseline_deltas})
    rows.append({"experiment": "final_delta_with_minus_without", **deltas})
    for epoch, metrics in epoch_deltas.items():
        rows.append({"experiment": f"epoch_{int(epoch):03d}_delta_with_minus_without", **metrics})
    write_rows(run_dir / "summary.csv", rows, ("experiment", *METRIC_NAMES))


def print_summary(label: str, metrics: dict[str, float]) -> None:
    values = ", ".join(f"{name}={metrics[name]:.6f}" for name in METRIC_NAMES)
    print(f"{label}: {values}")


if __name__ == "__main__":
    main()
