from __future__ import annotations

from collections.abc import Sequence
import torch
import torch.nn.functional as F
from torch import nn


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class HiCResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            _group_norm(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            _group_norm(channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(inputs + self.layers(inputs))


class Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class UpsampleAndFuse(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, 1, bias=False),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
            HiCResidualBlock(out_channels),
        )

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        inputs = nn.functional.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((self.reduce(inputs), skip), dim=1))

class ConvBlock(nn.Module):
    """Two small convolutions with GroupNorm; used by every V21 branch."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class HiCEncoder(nn.Module):
    """Plain CNN encoder with two learned spatial downsampling stages."""

    downsample_factor = 4

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 16,
        feature_channels: int = 64,
    ) -> None:
        super().__init__()
        self.stem = ConvBlock(in_channels, base_channels)
        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1, bias=False),
            _group_norm(base_channels * 2),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ConvBlock(base_channels * 2, base_channels * 2)
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, feature_channels, 4, stride=2, padding=1, bias=False),
            _group_norm(feature_channels),
            nn.SiLU(inplace=True),
        )
        self.bottleneck = ConvBlock(feature_channels, feature_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.stem(inputs)
        features = self.stage1(self.down1(features))
        return self.bottleneck(self.down2(features))


class HiCDecoder(nn.Module):
    """No-skip decoder for either bulk reconstruction or scHi-C prediction."""

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 16,
        hidden_channels: int = 32,
    ) -> None:
        super().__init__()
        self.stage1 = ConvBlock(in_channels, hidden_channels)
        self.stage2 = ConvBlock(hidden_channels, base_channels)
        self.head = nn.Conv2d(base_channels, 1, 3, padding=1)

    def forward(
        self,
        features: torch.Tensor,
        output_size: Sequence[int],
    ) -> torch.Tensor:
        height, width = (int(value) for value in output_size)
        if height % 4 or width % 4:
            raise ValueError("V21 input height and width must be divisible by four")
        features = F.interpolate(
            features,
            size=(height // 2, width // 2),
            mode="bilinear",
            align_corners=False,
        )
        features = self.stage1(features)
        features = F.interpolate(
            features,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        return self.head(self.stage2(features))
