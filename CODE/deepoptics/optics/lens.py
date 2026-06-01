import torch


class FixedLens:
    def __init__(
        self,
        wave_resolution: tuple[int, int] | list[int],
        aperture_size: float,
        focal_length: float,
        pixel_size: float,
    ):
        grid_size = min(wave_resolution)
        radius = aperture_size / 2
        x = torch.linspace(-grid_size * pixel_size / 2, grid_size * pixel_size / 2, grid_size)
        xx, yy = torch.meshgrid(x, x, indexing="ij")

        self.focal_length = focal_length
        self.r2 = xx.square() + yy.square()
        self.lens_mask = (self.r2 <= radius**2).float()

    def __call__(self, input_field: torch.Tensor, wavelengths) -> torch.Tensor:
        device = input_field.device
        wavelengths = torch.as_tensor(wavelengths, dtype=torch.float32, device=device)
        wave_numbers = (2.0 * torch.pi / wavelengths).view(1, -1, 1, 1)
        r2 = self.r2.to(device)
        mask = self.lens_mask.to(device)
        phase = -wave_numbers * (torch.sqrt(self.focal_length**2 + r2) - self.focal_length)
        transfer = torch.exp(1j * phase * mask)
        return transfer * input_field * mask
