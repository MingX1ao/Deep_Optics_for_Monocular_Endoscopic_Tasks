import torch
import torch.nn as nn
import torch.nn.functional as F

from .math_utils import phase_shifts_from_height_map


class HeightMapElement(nn.Module):
    def __init__(
        self,
        resolution: tuple[int, int] | list[int],
        wavelengths,
        refractive_indices,
        height_tolerance: float | None,
        height_regularizer,
        frequency_range: float,
    ):
        super().__init__()
        self.height, self.width = resolution
        self.wavelengths = wavelengths
        self.refractive_indices = refractive_indices
        self.height_tolerance = height_tolerance
        self.height_regularizer = height_regularizer

        if self.height != self.width:
            raise ValueError("Fourier phase plate requires square resolution")
        freq_dim = int(self.height * frequency_range)
        self.params_real = nn.Parameter(torch.zeros(1, 1, freq_dim, freq_dim, dtype=torch.float32))
        self.params_imag = nn.Parameter(torch.zeros(1, 1, freq_dim, freq_dim, dtype=torch.float32))
        pad_total = self.height - freq_dim
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before
        self.padding = [pad_before, pad_after, pad_before, pad_after]

    def height_map(self) -> torch.Tensor:
        coeffs = torch.complex(self.params_real, self.params_imag)
        padded = F.pad(
            coeffs,
            self.padding,
        )
        return torch.fft.ifft2(torch.fft.ifftshift(padded)).real.squeeze(0).squeeze(0)

    def forward(self, input_field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height_map = self.height_map()
        if self.height_tolerance is not None:
            height_map = height_map + (torch.rand_like(height_map) * 2 - 1) * self.height_tolerance
        phase_shifts = phase_shifts_from_height_map(height_map, self.wavelengths, self.refractive_indices)
        regularization = (
            self.height_regularizer(height_map)
            if self.height_regularizer is not None
            else torch.tensor(0.0, device=input_field.device)
        )
        if not torch.is_complex(input_field):
            input_field = input_field.to(torch.complex64)
        return input_field * phase_shifts, regularization
