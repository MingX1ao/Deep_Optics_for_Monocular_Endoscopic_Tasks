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
    dx = float(config["optical_pixel_size"])
    min_depth = float(min(config["depth_bins_m"]))
    sensor_resolution = min(config["sensor_resolution"])
    sensor_pixel_size = float(config["sensor_pixel_size"])
    distance_phase_plate_lens = float(config["distance_phase_plate_lens"])
    distance_lens_cmos = float(config["distance_lens_cmos"])
    max_distance = max(distance_phase_plate_lens, distance_lens_cmos)

    checks = {
        "angular_spectrum_distance": np.all(2 * n * dx**2 * np.sqrt(1 / wavelengths**2 - 1 / (4 * dx**2)) >= max_distance),
        "angular_spectrum_no_singularity": np.all(dx >= wavelengths / 2),
        "spherical_wavefront_sampling": np.all(2 * dx / wavelengths <= np.sqrt(1 + 4 * min_depth**2 / n**2 / dx**2)),
        "sensor_field_coverage": n * dx >= sensor_resolution * sensor_pixel_size,
    }
    focal = float(config["focal_length"])
    aperture = float(config["aperture_size"])
    checks.update(
        {
            "lens_phase_sampling": np.all(aperture * dx <= wavelengths * focal),
        }
    )

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
