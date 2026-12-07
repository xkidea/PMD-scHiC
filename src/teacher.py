from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from .layers import HiCEncoder, HiCDecoder


class BulkTeacherAutoencoder(nn.Module):
    """Band-limited bulk Hi-C autoencoder used only to learn teacher features."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 16,
        feature_channels: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.feature_channels = int(feature_channels)
        self.encoder = HiCEncoder(in_channels, base_channels, feature_channels)
        self.decoder = HiCDecoder(
            feature_channels,
            base_channels=base_channels,
            hidden_channels=base_channels * 2,
        )

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        self._validate_inputs(inputs)
        return self.encoder(inputs)

    def forward_with_features(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(inputs)
        reconstruction = self.decoder(features, inputs.shape[-2:])
        reconstruction = F.softplus(reconstruction)
        reconstruction = 0.5 * (reconstruction + reconstruction.transpose(-1, -2))
        return reconstruction, features

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_with_features(inputs)

    def _validate_inputs(self, inputs: torch.Tensor) -> None:
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected bulk input [B, {self.in_channels}, H, W], got {tuple(inputs.shape)}"
            )
        if inputs.shape[-2] % 4 or inputs.shape[-1] % 4:
            raise ValueError("V21 input height and width must be divisible by four")


def freeze_teacher(teacher: BulkTeacherAutoencoder) -> BulkTeacherAutoencoder:
    """Freeze a pretrained teacher and keep normalization in inference mode."""

    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher
