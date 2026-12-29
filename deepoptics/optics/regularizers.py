import torch
import torch.nn as nn
import torch.nn.functional as F


def laplacian_filter(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)

    channels = tensor.shape[1]
    kernel = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]],
        dtype=tensor.dtype,
        device=tensor.device,
    )
    kernel = kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    return F.conv2d(tensor, kernel, padding=1, groups=channels)


def laplace_l1_regularizer(scale: float = 1e5):
    def regularize(height_map: torch.Tensor) -> torch.Tensor:
        filtered = laplacian_filter(height_map)
        filtered = filtered[:, :, 1:-1, 1:-1]
        return scale * filtered.abs().mean()

    return regularize


class TGVL1Regularizer(nn.Module):
    def __init__(
        self,
        resolution: tuple[int, int] | list[int],
        scale: float = 1e5,
        alpha0: float = 2.0,
        alpha1: float = 1.0,
    ):
        super().__init__()
        height, width = resolution
        if height < 3 or width < 3:
            raise ValueError("TGV regularizer requires resolution at least 3x3")

        self.height = height
        self.width = width
        self.scale = scale
        self.alpha0 = alpha0
        self.alpha1 = alpha1
        self.aux_x = nn.Parameter(torch.zeros(height, width - 1, dtype=torch.float32))
        self.aux_y = nn.Parameter(torch.zeros(height - 1, width, dtype=torch.float32))

    def forward(self, height_map: torch.Tensor) -> torch.Tensor:
        if height_map.dim() != 2:
            raise ValueError(f"TGV regularizer expects a 2D height map, got shape {tuple(height_map.shape)}")
        if height_map.shape != (self.height, self.width):
            raise ValueError(f"TGV regularizer expected shape {(self.height, self.width)}, got {tuple(height_map.shape)}")

        aux_x = self.aux_x.to(dtype=height_map.dtype, device=height_map.device)
        aux_y = self.aux_y.to(dtype=height_map.dtype, device=height_map.device)

        grad_x = height_map[:, 1:] - height_map[:, :-1]
        grad_y = height_map[1:, :] - height_map[:-1, :]
        first_order = 0.5 * ((grad_x - aux_x).abs().mean() + (grad_y - aux_y).abs().mean())

        aux_xx = aux_x[:, 1:] - aux_x[:, :-1]
        aux_yy = aux_y[1:, :] - aux_y[:-1, :]
        aux_xy = 0.5 * ((aux_x[1:, :] - aux_x[:-1, :]) + (aux_y[:, 1:] - aux_y[:, :-1]))
        symmetric_gradient = 0.25 * (aux_xx.abs().mean() + aux_yy.abs().mean() + 2.0 * aux_xy.abs().mean())

        return self.scale * (self.alpha1 * first_order + self.alpha0 * symmetric_gradient)


def make_regularizer(name: str | None, resolution: tuple[int, int] | list[int] | None = None):
    if name is None:
        return None
    if name == "laplace_l1":
        return laplace_l1_regularizer()
    if name == "tgv_l1":
        if resolution is None:
            raise ValueError("tgv_l1 regularizer requires the phase plate resolution")
        return TGVL1Regularizer(resolution)
    raise ValueError(f"Unsupported regularizer: {name}")
