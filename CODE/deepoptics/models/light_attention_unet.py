import torch
import torch.nn as nn

from .blocks import ConvBlock, normalize_image, register_image_normalization
from .unet import UNet


class LightAttention(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.local_conv = nn.Conv2d(in_channels, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        luminance = (
            0.299 * image[:, 0].pow(2.2)
            + 0.587 * image[:, 1].pow(2.2)
            + 0.114 * image[:, 2].pow(2.2)
        ).unsqueeze(1).pow(1 / 2.2)
        max_pooled = image.max(dim=1, keepdim=True).values
        mean_pooled = image.mean(dim=1, keepdim=True)
        return torch.sigmoid(self.local_conv(torch.cat([max_pooled, mean_pooled, luminance], dim=1)))


class LightAttentionUNet(nn.Module):
    def __init__(
        self,
        num_conv: int,
        num_channels: int,
        in_channels: int,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
    ):
        super().__init__()
        self.attention = LightAttention(in_channels)
        self.feature = ConvBlock(1, in_channels, num_channels, kernel_size=7)
        self.unet = UNet(num_conv=num_conv, num_channels=num_channels, in_channels=num_channels)
        register_image_normalization(self, image_mean, image_std)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        attention = self.attention(image)
        image = normalize_image(self, image)
        feature = self.feature(image * attention + image)
        return self.unet(feature)
