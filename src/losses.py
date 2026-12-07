from __future__ import annotations

import torch
import torch.nn.functional as F


def band_mask(size: int, min_offset: int, max_offset: int, device=None) -> torch.Tensor:
    positions = torch.arange(size, device=device)
    distance = (positions[:, None] - positions[None, :]).abs()
    return ((distance >= min_offset) & (distance <= max_offset))[None, None]


def distance_center(matrix: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Remove per-distance means so correlation measures domains/TADs, not decay."""

    size = matrix.shape[-1]
    values = matrix.float().flatten(2)
    valid = mask.expand_as(matrix).float().flatten(2)
    positions = torch.arange(size, device=matrix.device)
    distance = (positions[:, None] - positions[None, :]).abs().flatten()
    indices = distance[None, None].expand(values.shape[0], values.shape[1], -1)
    sums = values.new_zeros((values.shape[0], values.shape[1], size))
    counts = values.new_zeros((values.shape[0], values.shape[1], size))
    sums.scatter_add_(2, indices, values * valid)
    counts.scatter_add_(2, indices, valid)
    means = sums / counts.clamp_min(1.0)
    centered = (values - means.gather(2, indices)) * valid
    return centered.reshape_as(matrix)

def _per_sample_correlation_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    selected = mask.expand_as(prediction).float()
    prediction = prediction.float() * selected
    target = target.detach().float() * selected
    count = selected.flatten(1).sum(dim=1).clamp_min(1.0)
    prediction_mean = prediction.flatten(1).sum(dim=1) / count
    target_mean = target.flatten(1).sum(dim=1) / count
    prediction = (prediction - prediction_mean[:, None, None, None]) * selected
    target = (target - target_mean[:, None, None, None]) * selected
    numerator = (prediction * target).flatten(1).sum(dim=1)
    denominator = (
        prediction.square().flatten(1).sum(dim=1).sqrt()
        * target.square().flatten(1).sum(dim=1).sqrt()
    ).clamp_min(1e-6)
    return (1.0 - numerator / denominator).mean()


def _standardize_last(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (values - values.mean(dim=-1, keepdim=True)) / (
        values.std(dim=-1, keepdim=True, unbiased=False) + eps
    )

def _insulation_profile(matrix: torch.Tensor, window: int) -> torch.Tensor:
    size = matrix.shape[-1]
    if 2 * window > size:
        raise ValueError(f"Insulation window {window} is too large for matrix size {size}")
    boundaries = torch.arange(window, size - window + 1, device=matrix.device)
    integral = F.pad(matrix.cumsum(dim=-2).cumsum(dim=-1), (1, 0, 1, 0))
    cross_sum = (
        integral[..., boundaries, boundaries + window]
        - integral[..., boundaries - window, boundaries + window]
        - integral[..., boundaries, boundaries]
        + integral[..., boundaries - window, boundaries]
    )
    return cross_sum / float(window * window)

def _masked_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if mask.any():
        return F.smooth_l1_loss(prediction[mask], target[mask])
    return prediction.sum() * 0.0


def _ramp(epoch: int, warmup: int, ramp_epochs: int) -> float:
    if epoch <= warmup:
        return 0.0
    return min(1.0, (epoch - warmup) / max(ramp_epochs, 1))


def reduced_bulk_structure_losses(
    shared_prediction: torch.Tensor,
    teacher_structure: torch.Tensor,
    min_offset: int,
    max_offset: int,
    insulation_window: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return only the retained fine-correlation and insulation losses."""

    shared_prediction = shared_prediction.float()
    teacher_structure = teacher_structure.detach().float()
    valid = band_mask(
        shared_prediction.shape[-1],
        min_offset,
        max_offset,
        shared_prediction.device,
    )
    fine = _per_sample_correlation_loss(
        distance_center(shared_prediction, valid),
        distance_center(teacher_structure, valid),
        valid,
    )
    predicted_insulation = _standardize_last(
        _insulation_profile(shared_prediction, insulation_window)
    )
    teacher_insulation = _standardize_last(
        _insulation_profile(teacher_structure, insulation_window)
    )
    insulation = F.smooth_l1_loss(predicted_insulation, teacher_insulation)
    return fine, insulation
