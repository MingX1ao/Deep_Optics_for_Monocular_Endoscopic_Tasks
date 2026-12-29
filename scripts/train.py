import argparse

from deepoptics.training.runtime import load_config
from deepoptics.training.train_loop import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepOptics models.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--device", help="Override the YAML device, e.g. cpu or cuda:0.")
    parser.add_argument("--run-id", help="Optional run directory name under training.save_dir.")
    parser.add_argument(
        "--phase-plate-checkpoint",
        help="Optional phase pretraining run directory or best.pt/latest.pt used to initialize end2end optics.",
    )
    parser.add_argument(
        "--phase-plate-checkpoint-name",
        default="best.pt",
        help="Checkpoint filename to use when --phase-plate-checkpoint is a run directory.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    train(
        config,
        run_id=args.run_id,
        phase_plate_checkpoint=args.phase_plate_checkpoint,
        phase_plate_checkpoint_name=args.phase_plate_checkpoint_name,
    )


if __name__ == "__main__":
    main()
