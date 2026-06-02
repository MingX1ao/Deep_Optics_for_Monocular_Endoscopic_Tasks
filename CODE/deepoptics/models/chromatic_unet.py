import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBlock, DecoderBlock, init_conv_weight, normalize_image, register_image_normalization


class ChromaticDifferenceBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.extractor = nn.Sequential(
            nn.Conv2d(6, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4 if channels >= 4 else 1, channels, eps=1e-8),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        red, green, blue = image[:, 0:1], image[:, 1:2], image[:, 2:3]
        red_x, red_y = F.conv2d(red, self.sobel_x, padding=1), F.conv2d(red, self.sobel_y, padding=1)
        green_x, green_y = F.conv2d(green, self.sobel_x, padding=1), F.conv2d(green, self.sobel_y, padding=1)
        blue_x, blue_y = F.conv2d(blue, self.sobel_x, padding=1), F.conv2d(blue, self.sobel_y, padding=1)
        diff = torch.cat(
            [red_x - green_x, red_y - green_y, green_x - blue_x, green_y - blue_y, red_x - blue_x, red_y - blue_y],
            dim=1,
        )
        return self.extractor(diff)


class ChromaticUNet(nn.Module):
    def __init__(
        self,
        num_conv: int,
        num_channels: int,
        in_channels: int,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
    ):
        super().__init__()
        register_image_normalization(self, image_mean, image_std)
        self.chromatic = ChromaticDifferenceBlock(num_channels)
        self.encoder0 = ConvBlock(num_conv, in_channels, num_channels)
        self.pool0 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder1 = ConvBlock(num_conv, num_channels * 2, num_channels * 2)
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
        self.apply(init_conv_weight)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        chromatic = self.chromatic(image)
        image = normalize_image(self, image)
        skip0 = self.encoder0(image)
        skip1 = self.encoder1(self.pool0(torch.cat((skip0, chromatic), dim=1)))
        skip2 = self.encoder2(self.pool1(skip1))
        skip3 = self.encoder3(self.pool2(skip2))
        bottom = self.bottom(self.pool3(skip3))
        up3 = self.decoder3(bottom, skip3)
        up2 = self.decoder2(up3, skip2)
        up1 = self.decoder1(up2, skip1)
        up0 = self.decoder0(up1, skip0)
        return self.output(up0)
