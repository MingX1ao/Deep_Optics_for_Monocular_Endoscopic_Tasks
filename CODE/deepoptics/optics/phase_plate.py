import torch
import torch.nn as nn
import torch.nn.functional as F

from .math_utils import generate_zernike_bases, phase_shifts_from_height_map


class PhasePlate:
    def __init__(
        self,
        wavelengths,
        height_map: torch.Tensor,
        refractive_indices,
        height_tolerance: float | None = None,
    ):
        if height_tolerance is not None:
            height_map = height_map + (torch.rand_like(height_map) * 2 - 1) * height_tolerance

        self.phase_shifts = phase_shifts_from_height_map(
            height_map,
            wavelengths,
            refractive_indices,
        )

    def __call__(self, input_field: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(input_field):
            input_field = input_field.to(torch.complex64)
        return input_field * self.phase_shifts


class HeightMapElement(nn.Module):
    def __init__(
        self,
        resolution: tuple[int, int] | list[int],
        mode: str,
        n_basis: int | None,
        wavelengths,
        refractive_indices,
        height_tolerance: float | None,
        height_regularizer,
        frequency_range: float,
    ):
        super().__init__()
        self.mode = mode
        self.height, self.width = resolution
        self.wavelengths = wavelengths
        self.refractive_indices = refractive_indices
        self.height_tolerance = height_tolerance
        self.height_regularizer = height_regularizer

        if mode == "pixel":
            self.params = nn.Parameter(torch.zeros(1, 1, self.height, self.width, dtype=torch.float32))
            self.register_buffer("bases", None)
        elif mode == "zernike":
            if n_basis is None:
                raise ValueError("n_basis is required for zernike mode")
            bases = generate_zernike_bases(n_basis, self.height, self.width)
            self.register_buffer("bases", bases.to(torch.float32))
            self.params = nn.Parameter(torch.ones(bases.shape[0], dtype=torch.float32) * 1e-3)
        elif mode == "fourier":
            if self.height != self.width:
                raise ValueError("fourier mode requires square resolution")
            freq_dim = int(self.height * frequency_range)
            self.params_real = nn.Parameter(torch.zeros(1, 1, freq_dim, freq_dim, dtype=torch.float32))
            self.params_imag = nn.Parameter(torch.zeros(1, 1, freq_dim, freq_dim, dtype=torch.float32))
            self.padding_width = (self.height - freq_dim) // 2
        else:
            raise ValueError(f"Unsupported phase plate mode: {mode}")

    def height_map(self) -> torch.Tensor:
        if self.mode == "pixel":
            return self.params.squeeze(0).squeeze(0)
        if self.mode == "zernike":
            return torch.einsum("b,bhw->hw", self.params, self.bases)

        coeffs = torch.complex(self.params_real, self.params_imag)
        padded = F.pad(
            coeffs,
            [self.padding_width, self.padding_width, self.padding_width, self.padding_width],
        )
        return torch.fft.ifft2(torch.fft.ifftshift(padded)).real.squeeze(0).squeeze(0)

    def forward(self, input_field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height_map = self.height_map()
        phase_plate = PhasePlate(
            wavelengths=self.wavelengths,
            height_map=height_map,
            refractive_indices=self.refractive_indices,
            height_tolerance=self.height_tolerance,
        )
        regularization = (
            self.height_regularizer(height_map)
            if self.height_regularizer is not None
            else torch.tensor(0.0, device=input_field.device)
        )
        return phase_plate(input_field), regularization
