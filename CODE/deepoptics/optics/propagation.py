import torch
import torch.nn.functional as F


def propagate_exact(
    input_field: torch.Tensor,
    distance: float,
    physical_pixel: float,
    wavelengths,
    refractive_indices=None,
) -> torch.Tensor:
    if distance == 0:
        return input_field

    batch, channels, height_orig, width_orig = input_field.shape
    device = input_field.device

    height_pad = height_orig
    width_pad = width_orig
    height = height_orig + 2 * height_pad
    width = width_orig + 2 * width_pad
    padded = F.pad(input_field, (width_pad, width_pad, height_pad, height_pad))

    y = torch.arange(-height // 2, height // 2, device=device)
    x = torch.arange(-width // 2, width // 2, device=device)
    fy, fx = torch.meshgrid(y, x, indexing="ij")
    fx = torch.fft.ifftshift(fx) / (physical_pixel * width)
    fy = torch.fft.ifftshift(fy) / (physical_pixel * height)

    wavelengths = torch.as_tensor(wavelengths, dtype=torch.float32, device=device)
    if refractive_indices is None:
        refractive_indices = torch.ones_like(wavelengths)
    else:
        refractive_indices = torch.as_tensor(refractive_indices, dtype=torch.float32, device=device)

    wavelengths = wavelengths.view(1, channels, 1, 1)
    refractive_indices = refractive_indices.view(1, channels, 1, 1)

    term = (refractive_indices / wavelengths).square() - (fx.square() + fy.square())
    mask = (term > 0).to(torch.float32)
    kz = 2 * torch.pi * torch.sqrt(torch.abs(term))
    kernel = torch.exp(1j * kz * distance) * mask
    kernel = kernel.to(torch.complex64)

    out = torch.fft.ifft2(torch.fft.fft2(padded) * kernel)
    return out[:, :, height_pad : height_pad + height_orig, width_pad : width_pad + width_orig]
