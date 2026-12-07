from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from .layers import _group_norm, HiCResidualBlock, Downsample, UpsampleAndFuse, HiCEncoder, HiCDecoder
from .losses import band_mask, distance_center


class SharedPredictor(nn.Module):
    """V5-style multi-scale U-Net that exposes its distilled bottleneck."""

    def __init__(self, in_channels: int = 2, channels: int = 24) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            _group_norm(channels),
            nn.SiLU(inplace=True),
        )
        self.encoder1 = nn.Sequential(
            HiCResidualBlock(channels), HiCResidualBlock(channels)
        )
        self.down1 = Downsample(channels, channels * 2)
        self.encoder2 = nn.Sequential(
            HiCResidualBlock(channels * 2), HiCResidualBlock(channels * 2)
        )
        self.down2 = Downsample(channels * 2, channels * 4)
        self.bottleneck = nn.Sequential(
            HiCResidualBlock(channels * 4, dilation=1),
            HiCResidualBlock(channels * 4, dilation=2),
            HiCResidualBlock(channels * 4, dilation=4),
        )
        self.up2 = UpsampleAndFuse(channels * 4, channels * 2, channels * 2)
        self.up1 = UpsampleAndFuse(channels * 2, channels, channels)
        self.head = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoder1 = self.encoder1(self.stem(inputs))
        encoder2 = self.encoder2(self.down1(encoder1))
        bottleneck = self.bottleneck(self.down2(encoder2))
        decoded = self.up2(bottleneck, encoder2)
        decoded = self.up1(decoded, encoder1)
        logits = inputs[:, :1] + self.head(decoded)
        logits = 0.5 * (logits + logits.transpose(-1, -2))
        return F.softplus(logits), bottleneck

class PMDStudent(nn.Module):
    """Teacher-free single-cell inference with population/specific decomposition.

    The frozen bulk teacher is deliberately absent from ``forward``. During
    training, a separate cohort operator distils only the mean shared moment at
    a common genomic coordinate. The bounded signed specific field therefore
    remains an identifiable, zero-mean individual tangent around that moment.
    """

    def __init__(
        self,
        in_channels: int = 2,
        shared_channels: int = 20,
        specific_base_channels: int = 10,
        specific_feature_channels: int = 40,
        teacher_feature_channels: int = 64,
        specific_scale: float = 0.25,
        evidence_floor: float = 0.25,
        copy_observed: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.specific_scale = float(specific_scale)
        self.evidence_floor = float(evidence_floor)
        self.copy_observed = bool(copy_observed)
        self.shared_predictor = SharedPredictor(in_channels, shared_channels)
        self.shared_projection = nn.Conv2d(
            shared_channels * 4, teacher_feature_channels, 1, bias=False
        )
        self.specific_encoder = HiCEncoder(
            in_channels, specific_base_channels, specific_feature_channels
        )
        self.specific_decoder = HiCDecoder(
            specific_feature_channels,
            specific_base_channels,
            specific_base_channels * 2,
        )
        coordinates = torch.arange(9, dtype=torch.float32) - 4
        gaussian = torch.exp(-0.5 * coordinates.square() / 4.0)
        kernel = torch.outer(gaussian, gaussian)
        self.register_buffer("evidence_kernel", (kernel / kernel.sum())[None, None])

    def _evidence(self, observed: torch.Tensor) -> torch.Tensor:
        density = F.conv2d(observed.float(), self.evidence_kernel, padding=4)
        scale = density.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        evidence = (density / scale).clamp(0.0, 1.0).sqrt()
        evidence = self.evidence_floor + (1.0 - self.evidence_floor) * evidence
        return 0.5 * (evidence + evidence.transpose(-1, -2))

    def forward(self, cell_input: torch.Tensor) -> dict[str, torch.Tensor]:
        if cell_input.ndim != 4 or cell_input.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected scHi-C [B, {self.in_channels}, H, W], "
                f"got {tuple(cell_input.shape)}"
            )
        shared_prediction, shared_feature = self.shared_predictor(cell_input)
        specific_feature = self.specific_encoder(cell_input)
        specific_logits = self.specific_decoder(
            specific_feature, cell_input.shape[-2:]
        )
        specific_logits = 0.5 * (
            specific_logits + specific_logits.transpose(-1, -2)
        )
        valid = band_mask(
            specific_logits.shape[-1], 1, specific_logits.shape[-1] - 1,
            specific_logits.device,
        )
        evidence = self._evidence(cell_input[:, 1:2])
        specific_residual = self.specific_scale * distance_center(
            evidence * torch.tanh(distance_center(specific_logits, valid)), valid
        )
        proposal = (shared_prediction + specific_residual).clamp_min(0.0)
        observed = cell_input[:, 1:2].clamp(0.0, 1.0)
        observed = torch.maximum(observed, observed.transpose(-1, -2))
        observed_counts = cell_input[:, :1].clamp_min(0.0)
        observed_counts = torch.maximum(
            observed_counts, observed_counts.transpose(-1, -2)
        )
        if self.copy_observed:
            prediction = observed * observed_counts + (1.0 - observed) * proposal
        else:
            prediction = proposal
        prediction = 0.5 * (prediction + prediction.transpose(-1, -2))
        return {
            "prediction": prediction,
            "proposal": proposal,
            "shared_prediction": shared_prediction,
            "specific_residual": specific_residual,
            "shared_feature": shared_feature,
            "specific_feature": specific_feature,
            "projected_shared": self.shared_projection(shared_feature),
            "evidence": evidence,
        }


def cohort_centered_training_outputs(
    outputs: dict[str, torch.Tensor],
    cell_inputs: torch.Tensor,
    batch_groups: int,
    group_size: int,
) -> dict[str, torch.Tensor]:
    """Reshape independent predictions and expose soft cohort moments.

    Individual predictions are exactly those returned by single-cell inference.
    The group-mean specific field is only available for a soft zero-mean penalty;
    it is never subtracted from an individual's prediction.
    """

    expected = int(batch_groups) * int(group_size)
    if outputs["prediction"].shape[0] != expected or cell_inputs.shape[0] != expected:
        raise ValueError("Flattened cohort size does not match batch_groups * group_size")

    def grouped(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(batch_groups, group_size, *value.shape[1:])

    raw_specific = grouped(outputs["specific_residual"])
    shared = grouped(outputs["shared_prediction"])
    prediction = grouped(outputs["prediction"])
    proposal = grouped(outputs["proposal"])
    projected = grouped(outputs["projected_shared"])
    return {
        "prediction": prediction,
        "proposal": proposal,
        "specific": raw_specific,
        "group_mean_specific": raw_specific.mean(dim=1),
        "group_mean_shared_prediction": shared.mean(dim=1),
        "group_mean_final_prediction": prediction.mean(dim=1),
        "group_mean_projected_shared": projected.mean(dim=1),
    }


def cohort_specific_attribution_loss(
    grouped_specific: torch.Tensor,
    cell_target: torch.Tensor,
    support: torch.Tensor,
    specific_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify the specific tangent from deviations around the cohort moment."""

    if grouped_specific.shape != cell_target.shape or support.shape != cell_target.shape:
        raise ValueError("specific, target and support must have matching [B,K,1,H,W]")
    scale = max(float(specific_scale), 1e-6)
    cohort_target = cell_target.detach().mean(dim=1, keepdim=True)
    desired = scale * torch.tanh((cell_target.detach() - cohort_target) / scale)
    desired = desired - desired.mean(dim=1, keepdim=True)
    if support.any():
        loss = F.smooth_l1_loss(grouped_specific[support], desired[support])
    else:
        loss = grouped_specific.sum() * 0.0
    return loss, desired

def build_student(config: dict) -> PMDStudent:
    model = config["model"]
    return PMDStudent(
        in_channels=int(model["in_channels"]),
        shared_channels=int(model["shared_channels"]),
        specific_base_channels=int(model["specific_base_channels"]),
        specific_feature_channels=int(model["specific_feature_channels"]),
        teacher_feature_channels=int(model["teacher_feature_channels"]),
        specific_scale=float(model["specific_scale"]),
        evidence_floor=float(model["evidence_floor"]),
        copy_observed=bool(model.get("copy_observed", True)),
    )
