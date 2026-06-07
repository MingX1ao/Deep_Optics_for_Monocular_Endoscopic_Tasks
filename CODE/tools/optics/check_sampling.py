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
    sensor_distance = float(config["sensor_distance"])
    sensor_resolution = min(config["sensor_resolution"])
    sensor_pixel_size = float(config["sensor_pixel_size"])
    use_lens = config.get("use_lens", True)
    if use_lens:
        max_distance = sensor_distance + float(config["distance_plate_lens"])
    else:
        max_distance = sensor_distance + float(config.get("distance_aperture_plate", 0.0))

    checks = {
        "angular_spectrum_distance": np.all(2 * n * dx**2 * np.sqrt(1 / wavelengths**2 - 1 / (4 * dx**2)) >= max_distance),
        "angular_spectrum_no_singularity": np.all(dx >= wavelengths / 2),
        "spherical_wavefront_sampling": np.all(2 * dx / wavelengths <= np.sqrt(1 + 4 * min_depth**2 / n**2 / dx**2)),
        "sensor_field_coverage": n * dx >= sensor_resolution * sensor_pixel_size,
    }
    if use_lens:
        focal = float(config["focal_length"])
        aperture = float(config["aperture_size"])
        checks.update(
            {
                "lens_phase_sampling": np.all(aperture * dx <= wavelengths * focal),
                "lens_plus_wavefront_sampling": np.all(n * dx**2 <= wavelengths * focal * min_depth / (min_depth - focal)),
            }
        )

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
