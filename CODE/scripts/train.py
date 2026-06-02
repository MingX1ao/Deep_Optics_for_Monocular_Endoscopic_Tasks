import argparse

from deepoptics.training.runtime import load_config
from deepoptics.training.train_loop import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepOptics models.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
