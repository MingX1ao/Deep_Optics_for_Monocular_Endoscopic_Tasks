import torch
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


def make_regularizer(name: str | None):
    if name is None:
        return None
    if name == "laplace_l1":
        return laplace_l1_regularizer()
    raise ValueError(f"Unsupported regularizer: {name}")
