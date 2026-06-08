import torch
import torch.nn as nn


def circular_aperture_mask(
    wave_resolution: tuple[int, int] | list[int],
    aperture_size: float,
    pixel_size: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = wave_resolution
    radius = aperture_size / 2
    y = torch.linspace(-height * pixel_size / 2, height * pixel_size / 2, height)
    x = torch.linspace(-width * pixel_size / 2, width * pixel_size / 2, width)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r2 = yy.square() + xx.square()
    mask = (r2 <= radius**2).float()
    return mask, r2


class FixedLens(nn.Module):
    def __init__(
        self,
        wave_resolution: tuple[int, int] | list[int],
        aperture_size: float,
        focal_length: float,
        pixel_size: float,
    ):
        super().__init__()
        self.focal_length = focal_length
        lens_mask, r2 = circular_aperture_mask(wave_resolution, aperture_size, pixel_size)
        self.register_buffer("lens_mask", lens_mask, persistent=False)
        self.register_buffer("r2", r2, persistent=False)

    def forward(self, input_field: torch.Tensor, wavelengths) -> torch.Tensor:
        device = input_field.device
        wavelengths = torch.as_tensor(wavelengths, dtype=torch.float32, device=device)
        wave_numbers = (2.0 * torch.pi / wavelengths).view(1, -1, 1, 1)
        phase = -wave_numbers * (torch.sqrt(self.focal_length**2 + self.r2) - self.focal_length)
        transfer = torch.exp(1j * phase * self.lens_mask)
        return transfer * input_field * self.lens_mask
