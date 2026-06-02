import argparse
from pathlib import Path

import numpy as np

from deepoptics.training.runtime import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Check basic optical sampling constraints from a config.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    config = load_config(args.config)["optics"]
    wavelengths = np.array(config["wavelengths"], dtype=np.float64)
    n = min(config["wave_resolution"])
    dx = config["optical_pixel_size"]
    focal = config["focal_length"]
    aperture = config["aperture_size"]
    min_depth = min(config["depth_bins_m"])
    max_distance = config["sensor_distance"] + config["distance_plate_lens"]

    checks = {
        "lens_phase_sampling": np.all(aperture * dx <= wavelengths * focal),
        "angular_spectrum_distance": np.all(2 * n * dx**2 * np.sqrt(1 / wavelengths**2 - 1 / (4 * dx**2)) >= max_distance),
        "angular_spectrum_no_singularity": np.all(dx >= wavelengths / 2),
        "spherical_wavefront_sampling": np.all(2 * dx / wavelengths <= np.sqrt(1 + 4 * min_depth**2 / n**2 / dx**2)),
        "lens_plus_wavefront_sampling": np.all(n * dx**2 <= wavelengths * focal * min_depth / (min_depth - focal)),
    }
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
