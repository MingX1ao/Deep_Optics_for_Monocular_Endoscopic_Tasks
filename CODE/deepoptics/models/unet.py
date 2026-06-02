import torch
import torch.nn as nn

from .blocks import ConvBlock, DecoderBlock, init_conv_weight, normalize_image, register_image_normalization


class UNet(nn.Module):
    def __init__(
        self,
        num_conv: int,
        num_channels: int,
        in_channels: int,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
    ):
        super().__init__()
        self.encoder0 = ConvBlock(num_conv, in_channels, num_channels)
        self.pool0 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder1 = ConvBlock(num_conv, num_channels, num_channels * 2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = ConvBlock(num_conv, num_channels * 2, num_channels * 4)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = ConvBlock(num_conv, num_channels * 4, num_channels * 8)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottom = ConvBlock(num_conv, num_channels * 8, num_channels * 16)
        self.decoder3 = DecoderBlock(num_conv, num_channels * 16, num_channels * 8, num_channels * 8)
        self.decoder2 = DecoderBlock(num_conv, num_channels * 8, num_channels * 4, num_channels * 4)
        self.decoder1 = DecoderBlock(num_conv, num_channels * 4, num_channels * 2, num_channels * 2)
        self.decoder0 = DecoderBlock(num_conv, num_channels * 2, num_channels, num_channels)
        self.output = nn.Conv2d(num_channels, 1, kernel_size=1)
        register_image_normalization(self, image_mean, image_std)
        self.apply(init_conv_weight)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = normalize_image(self, image)
        skip0 = self.encoder0(image)
        skip1 = self.encoder1(self.pool0(skip0))
        skip2 = self.encoder2(self.pool1(skip1))
        skip3 = self.encoder3(self.pool2(skip2))
        bottom = self.bottom(self.pool3(skip3))
        up3 = self.decoder3(bottom, skip3)
        up2 = self.decoder2(up3, skip2)
        up1 = self.decoder1(up2, skip1)
        up0 = self.decoder0(up1, skip0)
        return self.output(up0)
