import argparse

import torch

from deepoptics.training.config import load_config
from deepoptics.training.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small model construction check.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device("cpu")
    model = build_model(config).to(device)
    model.eval()

    height, width = config.get("optics", {}).get("sensor_resolution", [32, 32])
    image = torch.rand(1, config["model"]["in_channels"], height, width, device=device)
    depth = torch.full((1, 1, height, width), -3.5, device=device)

    with torch.no_grad():
        if config["mode"] == "end2end":
            pred, cmos, reg = model(image, depth)
            print({"pred": tuple(pred.shape), "cmos": tuple(cmos.shape), "reg": float(reg)})
        else:
            pred = model(image)
            print({"pred": tuple(pred.shape)})


if __name__ == "__main__":
    main()
