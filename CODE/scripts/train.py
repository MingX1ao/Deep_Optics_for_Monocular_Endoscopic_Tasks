import argparse

from deepoptics.training.runtime import load_config
from deepoptics.training.train_loop import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepOptics models.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--run-id", help="Optional run directory name under training.save_dir.")
    args = parser.parse_args()

    config = load_config(args.config)
    train(config, run_id=args.run_id)


if __name__ == "__main__":
    main()
