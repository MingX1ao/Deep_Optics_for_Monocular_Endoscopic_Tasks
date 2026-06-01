import torch

from deepoptics.models import End2EndOptical, UNet
from deepoptics.optics import OpticalSystem


def build_unet(config: dict) -> UNet:
    model_cfg = config["model"]
    data_cfg = config["data"]
    return UNet(
        num_conv=model_cfg["num_conv"],
        num_channels=model_cfg["num_channels"],
        in_channels=model_cfg["in_channels"],
        image_mean=data_cfg.get("image_mean"),
        image_std=data_cfg.get("image_std"),
    )


def build_end2end(config: dict) -> End2EndOptical:
    optics_cfg = config["optics"]
    optical = OpticalSystem(
        plate_mode=optics_cfg["plate_mode"],
        plate_n_basis=optics_cfg.get("plate_n_basis"),
        plate_tolerance=optics_cfg.get("plate_tolerance"),
        plate_regularizer=optics_cfg.get("plate_regularizer"),
        wave_resolution=optics_cfg["wave_resolution"],
        wavelengths=optics_cfg["wavelengths"],
        sensor_distance=optics_cfg["sensor_distance"],
        sensor_resolution=optics_cfg["sensor_resolution"],
        optical_pixel_size=optics_cfg["optical_pixel_size"],
        sensor_pixel_size=optics_cfg["sensor_pixel_size"],
        refractive_indices=optics_cfg["refractive_indices"],
        phase_plate_refractive_indices=optics_cfg["phase_plate_refractive_indices"],
        focal_length=optics_cfg["focal_length"],
        aperture_size=optics_cfg["aperture_size"],
        frequency_range=optics_cfg["frequency_range"],
        use_planar_incidence=optics_cfg["use_planar_incidence"],
        depth_bins_m=optics_cfg["depth_bins_m"],
        distance_plate_lens=optics_cfg["distance_plate_lens"],
        noise_sigma=optics_cfg["noise_sigma"],
    )
    return End2EndOptical(optical=optical, reconstruction_net=build_unet(config))


def build_model(config: dict) -> torch.nn.Module:
    mode = config["mode"]
    if mode == "end2end":
        return build_end2end(config)
    if mode == "unet":
        return build_unet(config)
    raise ValueError(f"Unsupported training mode: {mode}")
