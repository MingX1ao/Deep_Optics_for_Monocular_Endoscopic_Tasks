import torch
import torch.nn as nn
import torch.nn.functional as F


def init_conv_weight(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConvBlock(nn.Module):
    def __init__(self, num_conv: int, in_channels: int, out_channels: int):
        super().__init__()
        layers = []
        for index in range(num_conv):
            current_in = in_channels if index == 0 else out_channels
            layers.extend(
                [
                    nn.Conv2d(current_in, out_channels, kernel_size=3, padding=1),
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

        if image_mean is not None and image_std is not None:
            self.register_buffer("image_mean", torch.tensor(image_mean, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("image_std", torch.tensor(image_std, dtype=torch.float32).view(1, 3, 1, 1))
        else:
            self.image_mean = None
            self.image_std = None

        self.apply(init_conv_weight)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.image_mean is not None and self.image_std is not None:
            image = (image - self.image_mean) / self.image_std

        skip0 = self.encoder0(image)
        down0 = self.pool0(skip0)
        skip1 = self.encoder1(down0)
        down1 = self.pool1(skip1)
        skip2 = self.encoder2(down1)
        down2 = self.pool2(skip2)
        skip3 = self.encoder3(down2)
        down3 = self.pool3(skip3)

        bottom = self.bottom(down3)
        up3 = self.decoder3(bottom, skip3)
        up2 = self.decoder2(up3, skip2)
        up1 = self.decoder1(up2, skip1)
        up0 = self.decoder0(up1, skip0)
        return self.output(up0)
