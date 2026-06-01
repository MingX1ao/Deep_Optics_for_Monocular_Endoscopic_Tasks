import math

import numpy as np
import torch
import torch.nn.functional as F


def generate_zernike_bases(n_modes: int, height: int, width: int) -> torch.Tensor:
    y = torch.linspace(-1, 1, height)
    x = torch.linspace(-1, 1, width)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    rho = torch.sqrt(xx.square() + yy.square())
    theta = torch.atan2(yy, xx)
    bases = []

    count = 0
    order = 0
    while count < n_modes:
        for azimuth in range(-order, order + 1, 2):
            if count >= n_modes:
                break
            radial = torch.zeros_like(rho)
            for k in range((order - abs(azimuth)) // 2 + 1):
                coeff = ((-1) ** k) * math.factorial(order - k)
                coeff /= (
                    math.factorial(k)
                    * math.factorial((order + abs(azimuth)) // 2 - k)
                    * math.factorial((order - abs(azimuth)) // 2 - k)
                )
                radial += coeff * rho ** (order - 2 * k)
            basis = torch.zeros_like(rho)
            mask = rho <= 1.0
            if azimuth >= 0:
                basis[mask] = radial[mask] * torch.cos(azimuth * theta[mask])
            else:
                basis[mask] = radial[mask] * torch.sin(abs(azimuth) * theta[mask])
            bases.append(basis)
            count += 1
        order += 1

    return torch.stack(bases)


def phase_shifts_from_height_map(
    height_map: torch.Tensor,
    wavelengths,
    refractive_indices,
) -> torch.Tensor:
    wavelengths = torch.as_tensor(wavelengths, dtype=height_map.dtype, device=height_map.device)
    refractive_indices = torch.as_tensor(
        refractive_indices,
        dtype=height_map.dtype,
        device=height_map.device,
    )

    delta_n = (refractive_indices - 1.0).view(1, -1, 1, 1)
    wave_number = (2.0 * torch.pi / wavelengths).view(1, -1, 1, 1)
    phase = wave_number * delta_n * height_map.unsqueeze(0).unsqueeze(1)
    return torch.exp(1j * phase)


def psf_to_otf(psf: torch.Tensor) -> torch.Tensor:
    channels, filter_h, filter_w = psf.shape
    if filter_h != filter_w:
        square_dim = max(filter_h, filter_w)
        pad_h = square_dim - filter_h
        pad_w = square_dim - filter_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        square_psf = F.pad(psf, (pad_left, pad_right, pad_top, pad_bottom))
    else:
        square_psf = psf

    square_otf = torch.fft.fft2(torch.fft.ifftshift(square_psf, dim=(-2, -1)), dim=(-2, -1))
    shifted = torch.fft.fftshift(square_otf, dim=(-2, -1))
    top = (shifted.shape[-2] - filter_h) // 2
    left = (shifted.shape[-1] - filter_w) // 2
    cropped = shifted[:, top : top + filter_h, left : left + filter_w]
    return torch.fft.ifftshift(cropped, dim=(-2, -1))


def image_psf_convolution(image: torch.Tensor, psf: torch.Tensor, otf: torch.Tensor | None = None) -> torch.Tensor:
    image_fft = torch.fft.fft2(image, dim=(-2, -1))
    if otf is None:
        otf = psf_to_otf(psf)
    result_fft = image_fft * otf.unsqueeze(0)
    return torch.fft.ifft2(result_fft, dim=(-2, -1)).real


def depth_dependent_convolution(
    image: torch.Tensor,
    psfs: torch.Tensor,
    depth_index: torch.Tensor,
) -> torch.Tensor:
    if depth_index.shape[1] == 1:
        depth_index = depth_index.expand(-1, image.shape[1], -1, -1)
    depth_index = depth_index.to(torch.long)

    result = torch.zeros_like(image)
    for index, psf in enumerate(psfs):
        blurred = image_psf_convolution(image, psf)
        result = result + torch.where(depth_index == index, blurred, torch.zeros_like(image))
    return result


def spherical_wavefront(
    resolution: tuple[int, int] | list[int],
    pixel_size: float,
    wavelengths,
    source_distances,
    device: torch.device | None = None,
) -> torch.Tensor:
    source_distances = torch.as_tensor(source_distances, dtype=torch.float32, device=device)
    wavelengths = torch.as_tensor(wavelengths, dtype=torch.float32, device=device)
    pixel_size_tensor = torch.as_tensor(pixel_size, dtype=torch.float32, device=device)
    height, width = resolution

    x_idx, y_idx = np.mgrid[-height // 2 : height // 2, -width // 2 : width // 2].astype(np.float32)
    x = torch.from_numpy(x_idx).to(device) * pixel_size_tensor
    y = torch.from_numpy(y_idx).to(device) * pixel_size_tensor

    curvature = torch.sqrt(x.square() + y.square() + source_distances[:, None, None].square())
    wave_numbers = 2.0 * torch.pi / wavelengths[:, None, None]
    phase = curvature[:, None, :, :] * wave_numbers[None, :, :, :]
    amplitude = 1.0 / curvature[:, None, :, :]
    return amplitude * torch.exp(1j * phase)


def intensity(field: torch.Tensor) -> torch.Tensor:
    power = torch.abs(field).square()
    return power / power.sum()


def downsample_psf(
    high_res_psf: torch.Tensor,
    target_sensor_resolution: tuple[int, int] | list[int],
    optical_pixel_size: float,
    sensor_pixel_size: float,
) -> torch.Tensor:
    _, _, height_wave, _ = high_res_psf.shape
    scale_factor = optical_pixel_size / sensor_pixel_size
    target_dim = int(round(height_wave * scale_factor))
    resampled = F.interpolate(high_res_psf, size=(target_dim, target_dim), mode="area")

    target_h, target_w = target_sensor_resolution
    down_h, down_w = resampled.shape[-2:]
    if down_h < target_h or down_w < target_w:
        pad_h = target_h - down_h
        pad_w = target_w - down_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        final_psf = F.pad(resampled, (pad_left, pad_right, pad_top, pad_bottom), value=0)
    else:
        top = (down_h - target_h) // 2
        left = (down_w - target_w) // 2
        final_psf = resampled[:, :, top : top + target_h, left : left + target_w]
        final_psf = final_psf * circular_cosine_window(target_h, target_w, final_psf.device, final_psf.dtype)

    return final_psf / final_psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def circular_cosine_window(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if height > width:
        y = torch.linspace(-height / width, height / width, height, device=device, dtype=dtype)
        x = torch.linspace(-1, 1, width, device=device, dtype=dtype)
    else:
        y = torch.linspace(-1, 1, height, device=device, dtype=dtype)
        x = torch.linspace(-width / height, width / height, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    radius = torch.sqrt(xx.square() + yy.square())
    window = torch.cos(radius * (torch.pi / 2))
    window = torch.where(radius > 1, torch.zeros_like(window), window)
    return window.unsqueeze(0).unsqueeze(0)


def depth_indices(depth_log: torch.Tensor, depth_bins_m) -> torch.Tensor:
    bins = torch.as_tensor(depth_bins_m, dtype=depth_log.dtype, device=depth_log.device).log()
    if depth_log.dim() == 4:
        depth_log = depth_log.squeeze(1)
    boundaries = (bins[:-1] + bins[1:]) / 2 if len(bins) > 1 else torch.empty(0, device=depth_log.device)
    return torch.bucketize(depth_log, boundaries, right=False)


def add_gaussian_noise(image: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma == 0:
        return image
    return image + torch.randn_like(image) * sigma
