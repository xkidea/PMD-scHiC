from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import BulkPatchDataset
from .teacher import BulkTeacherAutoencoder
from .training_utils import _grad_scaler, _autocast, _atomic_torch_save, _write_history
from .utils.paths import resolve_path


def _band_mask(size: int, min_offset: int, max_offset: int, device=None) -> torch.Tensor:
    positions = torch.arange(size, device=device)
    distance = (positions[:, None] - positions[None, :]).abs()
    return ((distance >= min_offset) & (distance <= max_offset))[None, None]


def _chromosome_names(values) -> list[str]:
    return [str(value) if str(value).startswith("chr") else f"chr{value}" for value in values]


def _teacher_epoch(
    model: BulkTeacherAutoencoder,
    loader: DataLoader,
    device: torch.device,
    min_offset: int,
    max_offset: int,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    gradient_clip_norm: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    context = nullcontext() if training else torch.no_grad()
    with context:
        for batch in loader:
            inputs = batch["bulk_patch"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with _autocast():
                reconstruction, _features = model(inputs)
                mask = _band_mask(
                    inputs.shape[-1], min_offset, max_offset, device
                ).expand_as(inputs)
                loss = F.smooth_l1_loss(reconstruction[mask], inputs[mask])
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            total += float(loss.detach()) * inputs.shape[0]
            count += inputs.shape[0]
    return total / max(count, 1)


def train_teacher(config: dict, device: torch.device, output_dir: Path) -> Path:
    output_dir = resolve_path(output_dir)
    data, settings = config["data"], config["teacher_training"]
    common = {
        "teacher_root": resolve_path(data["teacher_output_dir"]),
        "patch_size": int(data["patch_size"]),
        "stride": int(data["stride"]),
    }
    train_data = BulkPatchDataset(
        chromosomes=_chromosome_names(settings["train_chromosomes"]), **common
    )
    val_data = BulkPatchDataset(
        chromosomes=_chromosome_names(settings["val_chromosomes"]), **common
    )
    loader_args = {
        "batch_size": int(settings["batch_size"]),
        "num_workers": int(settings["num_workers"]),
        "pin_memory": True,
        "persistent_workers": int(settings["num_workers"]) > 0,
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    model = BulkTeacherAutoencoder(
        in_channels=1,
        base_channels=int(config["model"]["base_channels"]),
        feature_channels=int(config["model"]["feature_channels"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    scaler = _grad_scaler()
    best, stale = math.inf, 0
    checkpoint = output_dir / "teacher_best.pt"
    history = []
    for epoch in range(1, int(settings["epochs"]) + 1):
        train_loss = _teacher_epoch(
            model, train_loader, device, int(data["min_offset"]), int(data["max_offset"]),
            optimizer, scaler, float(settings["gradient_clip_norm"]),
        )
        val_loss = _teacher_epoch(
            model, val_loader, device, int(data["min_offset"]), int(data["max_offset"]),
            None, scaler, float(settings["gradient_clip_norm"]),
        )
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        print(f"Teacher {epoch}: train={train_loss:.6f} val={val_loss:.6f}", flush=True)
        if val_loss < best - float(settings["minimum_delta"]):
            best, stale = val_loss, 0
            _atomic_torch_save(
                {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, checkpoint
            )
        else:
            stale += 1
            if stale >= int(settings["early_stopping_patience"]):
                break
    _write_history(history, output_dir / "teacher_history.csv")
    return checkpoint
