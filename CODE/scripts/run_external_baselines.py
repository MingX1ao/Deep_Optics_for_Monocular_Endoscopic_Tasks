#!/usr/bin/env python3
"""Evaluate pretrained external methods, then fine-tune independently across seeds."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("prism", "endoomni", "endostreamdepth")
METRICS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3")
DEFAULT_SEEDS = (42, 3407, 2024, 2025, 7777)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/1012_test/1012_without")
    parser.add_argument("--train-split", default="trainset")
    parser.add_argument("--test-split", default="testset")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=2, help="Single-frame methods; streaming clips use batch size 1.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--clip-length", type=int, default=5)
    parser.add_argument("--depth-unit-scale", type=float, default=1e-3)
    parser.add_argument("--max-valid-depth-m", type=float, default=0.2)
    parser.add_argument("--calibration-frames", type=int, default=0,
                        help="Train-only frames used to fix the global depth scale of relative models before fine-tuning; 0 disables.")
    parser.add_argument("--input-size", type=int, help="Override each method's native square resolution (PRISM 288; DINO models 518).")
    parser.add_argument("--prism-checkpoint", type=Path, default=ROOT / "external_repo/PRISM/PRISM-DLPE-weights")
    parser.add_argument("--endoomni-checkpoint", type=Path, default=ROOT / "external_repo/EndoOmni/ckpt/EndoOmni_s.pt")
    parser.add_argument("--endostreamdepth-checkpoint", type=Path, default=ROOT / "external_repo/EndoStreamDepth/checkpoints/iter_15001.pth")
    parser.add_argument("--endostreamdepth-config", type=Path, default=ROOT / "external_repo/EndoStreamDepth/configs/endostreamdepth/config.yaml")
    parser.add_argument("--deepoptics-python", type=Path, default=Path("/home/WangJH/miniforge3/envs/deepoptics/bin/python"))
    parser.add_argument("--endostreamdepth-python", type=Path, default=Path("/home/WangJH/miniforge3/envs/endostreamdepth/bin/python"))
    parser.add_argument("--metrics-script", type=Path, default=ROOT / "tmp/evaluate_effects.py")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/external_baselines")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--save-predictions", choices=("none", "final", "all"), default="final",
                        help="final saves zero-shot and epoch 5 arrays; all saves every epoch. Arrays are in metres.")
    parser.add_argument("--save-every-checkpoint", action="store_true", help="Also save intermediate epoch weights; latest.pt always contains the last epoch.")
    parser.add_argument("--plan-only", action="store_true", help="Check files, splits and protocol without importing model dependencies or running inference.")
    parser.add_argument("--dry-run", action="store_true", help="Check checkpoint loading, one test prediction and one training update per seed; no full experiment.")
    parser.add_argument("--max-train-samples", type=int, help="Smoke-test limit; recorded in config and results.")
    parser.add_argument("--max-test-samples", type=int, help="Smoke-test limit; recorded in config and results.")
    parser.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-method", choices=METHODS, help=argparse.SUPPRESS)
    return parser.parse_args()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def inspect_split(dataset, split):
    directory = dataset / split
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    entries = metadata["samples"]
    by_id = {row["sample_id"]: row for row in entries}
    if len(by_id) != len(entries):
        raise ValueError(f"Duplicate sample IDs: {metadata_path}")
    images = sorted((directory / "images").glob("*.png"))
    if not images or {path.stem for path in images} != set(by_id):
        raise ValueError(f"Image files and metadata disagree: {directory}")
    identities = []
    for image in images:
        depth = directory / "depths" / f"{image.stem}.npy"
        if not depth.is_file():
            raise FileNotFoundError(depth)
        row = by_id[image.stem]
        identities.append((int(row["episode_index"]), int(row["source_frame_index"])))
    if len(set(identities)) != len(identities):
        raise ValueError(f"Duplicate source frames: {metadata_path}")
    return {
        "split": split, "samples": len(images),
        "episodes": sorted({episode for episode, _ in identities}),
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
    }, set(identities)


def make_config(args):
    for key in ("epochs", "batch_size", "clip_length", "cpu_threads"):
        if getattr(args, key) < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    for key in ("max_train_samples", "max_test_samples", "input_size"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.lr <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        raise ValueError("Invalid optimizer settings")
    if args.num_workers < 0 or args.calibration_frames < 0:
        raise ValueError("Worker/calibration counts cannot be negative")
    if args.depth_unit_scale <= 0 or args.max_valid_depth_m <= 0:
        raise ValueError("Depth scales must be positive")
    if len(args.seeds) != len(set(args.seeds)) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        raise ValueError("Seeds must be unique integers in [0, 2**32)")
    if len(args.methods) != len(set(args.methods)):
        raise ValueError("Duplicate methods")
    train, train_frames = inspect_split(args.dataset, args.train_split)
    test, test_frames = inspect_split(args.dataset, args.test_split)
    if train_frames & test_frames or set(train["episodes"]) & set(test["episodes"]):
        raise ValueError("Train and test must have disjoint episodes and source frames")
    payload = {key: str(value.resolve()) if isinstance(value, Path) else value
               for key, value in vars(args).items() if not key.startswith("worker_")}
    payload.update({
        "project_root": str(ROOT), "splits": {"train": train, "test": test},
        "metric_names": METRICS, "metric_depth_unit": "millimeter",
        "prediction_depth_unit": "meter", "loss": "masked_smooth_l1_log_depth_m",
        "evaluation_protocols": ["native_scale", "per_image_median"],
        "test_gt_usage": "Metrics and explicitly labelled per-image median alignment only; never optimization, calibration or checkpoint selection.",
        "relative_depth_calibration": "Disabled by default. If requested, fit a fixed global multiplier on training frames only after zero-shot; checkpoint it as a buffer.",
        "stream_training": "Contiguous clips within episodes; temporal state detached between frames; one optimizer update per clip.",
        "checkpoint_selection": "Fixed final epoch; test metrics do not select weights.",
    })
    for method in args.methods:
        checkpoint = Path(payload[f"{method}_checkpoint"])
        required = ([checkpoint / "dlpe/encoder.pth", checkpoint / "dlpe/depth.pth",
                     checkpoint / "lum_generator/decompose_encoder.pth", checkpoint / "lum_generator/decompose.pth"]
                    if method == "prism" else [checkpoint])
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        if args.input_size and args.input_size % (32 if method == "prism" else 14):
            raise ValueError(f"--input-size must be a multiple of {'32' if method == 'prism' else '14'} for {method}")
        if method == "endostreamdepth" and args.input_size and args.input_size < 140:
            raise ValueError("Streaming pyramid downsampling needs --input-size >= 140")
    if not args.metrics_script.is_file():
        raise FileNotFoundError(args.metrics_script)
    return payload


def aggregate_results(run_dir):
    rows = []
    for path in sorted(run_dir.glob("*/seed_*/summary.json")):
        summary = json.loads(path.read_text())
        if summary.get("status") != "complete":
            continue
        for stage in summary["stages"]:
            for protocol, values in stage["metrics"].items():
                rows.append({"method": summary["method"], "seed": summary["seed"],
                             "stage": stage["stage"], "epoch": stage["epoch"],
                             "protocol": protocol, "train_loss": stage["train_loss"],
                             "test_loss": stage["test_loss"], **values})
    if not rows:
        return
    fields = ("method", "seed", "stage", "epoch", "protocol", "train_loss", "test_loss", *METRICS)
    with (run_dir / "per_seed_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["stage"], row["epoch"], row["protocol"])].append(row)
    aggregates = []
    for (method, stage, epoch, protocol), members in groups.items():
        result = {"method": method, "stage": stage, "epoch": epoch, "protocol": protocol,
                  "n_seeds": len(members), "seeds": ";".join(str(row["seed"]) for row in members)}
        for metric in METRICS:
            values = [row[metric] for row in members]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        aggregates.append(result)
    with (run_dir / "aggregate_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    write_json(run_dir / "aggregate_results.json", {"std_ddof": 1, "results": aggregates})


def main():
    args = parse_args()
    if args.worker_config:
        sys.path.insert(0, str(ROOT / "CODE"))
        from external_baselines.runner import run_method
        run_method(json.loads(args.worker_config.read_text()), args.worker_method)
        return
    args.dataset = args.dataset.resolve()
    config = make_config(args)
    print(json.dumps({key: config[key] for key in ("methods", "seeds", "epochs", "dataset", "splits")}, indent=2))
    if args.plan_only:
        print("Plan validated. No inference or training started.")
        return
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("--run-id must be a directory name")
    run_dir = args.output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config["run_dir"] = str(run_dir)
    config_path = run_dir / "config.json"
    write_json(config_path, config)
    statuses = {}
    for index, method in enumerate(args.methods):
        interpreter = args.endostreamdepth_python if method == "endostreamdepth" else args.deepoptics_python
        if not interpreter.is_file():
            statuses[method] = {"status": "failed", "error": f"Interpreter missing: {interpreter}"}
            continue
        env = os.environ.copy()
        # Do not inherit the launcher's activated environment in another interpreter.
        prefix = interpreter.absolute().parent.parent
        env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                   PYTHONHASHSEED=str(args.seeds[0]), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   CONDA_PREFIX=str(prefix), EXTERNAL_BASELINE_DEVICE=args.devices[index % len(args.devices)])
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["PATH"] = f"{prefix / 'bin'}:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{prefix / 'lib'}:/usr/local/cuda-12.4/lib64:{env.get('LD_LIBRARY_PATH', '')}"
        env["MPLCONFIGDIR"] = str(run_dir / ".matplotlib")
        command = [str(interpreter), "-B", str(Path(__file__).resolve()),
                   "--worker-config", str(config_path), "--worker-method", method]
        print(f"Starting {method}; log: {run_dir / (method + '.log')}", flush=True)
        with (run_dir / f"{method}.log").open("w") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        statuses[method] = {"status": ("dry_run_passed" if args.dry_run else "complete") if process.returncode == 0 else "failed",
                            "returncode": process.returncode, "log": str(run_dir / f"{method}.log")}
        write_json(run_dir / "status.json", statuses)
        aggregate_results(run_dir)
        print(f"{method}: {statuses[method]['status']}", flush=True)
    write_json(run_dir / "status.json", statuses)
    print(f"Results: {run_dir}")
    if any(item["status"] == "failed" for item in statuses.values()):
        raise SystemExit("Some methods failed; inspect status.json and the method logs. Successful results are retained.")


if __name__ == "__main__":
    main()
