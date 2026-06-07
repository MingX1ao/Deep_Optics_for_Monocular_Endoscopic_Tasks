import torch
import torch.nn as nn

from .lens import FixedLens, circular_aperture_mask
from .math_utils import (
    add_gaussian_noise,
    depth_dependent_convolution,
    downsample_psf,
    image_psf_convolution,
    intensity,
    spherical_wavefront,
)
from .phase_plate import HeightMapElement
from .propagation import propagate_exact
from .regularizers import make_regularizer


class OpticalSystem(nn.Module):
    def __init__(
        self,
        plate_tolerance: float | None,
        plate_regularizer: str | None,
        wave_resolution: tuple[int, int] | list[int],
        wavelengths,
        sensor_distance: float,
        sensor_resolution: tuple[int, int] | list[int],
        optical_pixel_size: float,
        sensor_pixel_size: float,
        refractive_indices,
        phase_plate_refractive_indices,
        focal_length: float,
        aperture_size: float,
        frequency_range: float,
        use_planar_incidence: bool,
        depth_bins_m,
        distance_plate_lens: float,
        distance_aperture_plate: float,
        noise_sigma: float,
        use_lens: bool = True,
    ):
        super().__init__()
        self.wave_resolution = wave_resolution
        self.wavelengths = wavelengths
        self.sensor_distance = sensor_distance
        self.sensor_resolution = sensor_resolution
        self.optical_pixel_size = optical_pixel_size
        self.sensor_pixel_size = sensor_pixel_size
        self.refractive_indices = refractive_indices
        self.phase_plate_refractive_indices = phase_plate_refractive_indices
        self.focal_length = focal_length
        self.aperture_size = aperture_size
        self.depth_bins_m = depth_bins_m
        self.distance_plate_lens = distance_plate_lens
        self.distance_aperture_plate = distance_aperture_plate
        self.use_planar_incidence = use_planar_incidence
        self.noise_sigma = noise_sigma
        self.use_lens = use_lens

        self.optical_plate = HeightMapElement(
            resolution=wave_resolution,
            wavelengths=wavelengths,
            refractive_indices=phase_plate_refractive_indices,
            height_tolerance=plate_tolerance,
            height_regularizer=make_regularizer(plate_regularizer),
            frequency_range=frequency_range,
        )
        self.lens = FixedLens(wave_resolution, aperture_size, focal_length, optical_pixel_size) if use_lens else None
        aperture_mask, _ = circular_aperture_mask(wave_resolution, aperture_size, optical_pixel_size)
        self.register_buffer("aperture_mask", aperture_mask.view(1, 1, *aperture_mask.shape), persistent=False)

    def compute_psf_and_reg(self, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if device is None:
            device = next(self.parameters()).device

        if self.use_planar_incidence:
            incident_wave = torch.ones(self.wave_resolution, dtype=torch.float32, device=device)
            incident_wave = incident_wave.view(1, 1, *self.wave_resolution).expand(
                len(self.depth_bins_m),
                len(self.wavelengths),
                -1,
                -1,
            )
        else:
            incident_wave = spherical_wavefront(
                self.wave_resolution,
                self.optical_pixel_size,
                self.wavelengths,
                self.depth_bins_m,
                device=device,
            )

        if self.use_lens:
            wave_after_lens = self.lens(incident_wave, self.wavelengths)
            wave_before_plate = propagate_exact(
                wave_after_lens,
                self.distance_plate_lens,
                self.optical_pixel_size,
                self.wavelengths,
            )
        else:
            wave_after_aperture = incident_wave * self.aperture_mask
            if self.distance_aperture_plate > 0:
                wave_before_plate = propagate_exact(
                    wave_after_aperture,
                    self.distance_aperture_plate,
                    self.optical_pixel_size,
                    self.wavelengths,
                )
            else:
                wave_before_plate = wave_after_aperture

        wave_after_plate, phase_reg = self.optical_plate(wave_before_plate)
        wave_sensor = propagate_exact(
            wave_after_plate,
            self.sensor_distance,
            self.optical_pixel_size,
            self.wavelengths,
            self.refractive_indices,
        )

        high_res_psfs = intensity(wave_sensor)
        psfs = downsample_psf(
            high_res_psfs,
            self.sensor_resolution,
            self.optical_pixel_size,
            self.sensor_pixel_size,
        )
        psfs = psfs / psfs.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return psfs, phase_reg

    def form_cmos_image(self, image: torch.Tensor, psfs: torch.Tensor, depth_index: torch.Tensor | None) -> torch.Tensor:
        if depth_index is None:
            cmos = image_psf_convolution(image, psfs[0])
        else:
            cmos = depth_dependent_convolution(image, psfs, depth_index)

        cmos = cmos.clamp(0.0, 1.0)
        cmos = add_gaussian_noise(cmos, self.noise_sigma)
        return cmos.clamp(0.0, 1.0)
