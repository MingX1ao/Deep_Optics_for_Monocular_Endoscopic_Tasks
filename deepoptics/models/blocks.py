import torch
import torch.nn as nn
import torch.nn.functional as F


def init_conv_weight(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConvBlock(nn.Module):
    def __init__(self, num_conv: int, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        layers = []
        for index in range(num_conv):
            current_in = in_channels if index == 0 else out_channels
            layers.extend(
                [
                    nn.Conv2d(current_in, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.GroupNorm(num_groups=32 if out_channels >= 32 else 1, num_channels=out_channels, eps=1e-8),
                    nn.ReLU(inplace=True),
                ]
            )
        self.layers = nn.Sequential(*layers)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layers(tensor)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        num_conv: int,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.channel_projection = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.block = ConvBlock(num_conv, out_channels + skip_channels, out_channels)

    def forward(self, tensor: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        tensor = self.upsample(tensor)
        tensor = F.leaky_relu(self.channel_projection(tensor), inplace=True)
        return self.block(torch.cat((tensor, skip), dim=1))
