from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .teacher import BulkTeacherAutoencoder, freeze_teacher
from .student import PMDStudent, build_student, cohort_centered_training_outputs, cohort_specific_attribution_loss
from .data import CohortPatchDataset
from .losses import band_mask, _masked_smooth_l1, _ramp, reduced_bulk_structure_losses
from .configuration import LOSS_SCHEME, RETAINED_OBJECTIVES
from .training_utils import select_cuda_device, _seed_everything, _atomic_torch_save, _autocast, _grad_scaler, _write_history
from .utils.paths import relative_config, relative_path, resolve_path


def _epoch(
    student: PMDStudent,
    teacher: BulkTeacherAutoencoder,
    loader: DataLoader,
    device: torch.device,
    settings: dict,
    teacher_scale: float,
    optimizer: torch.optim.Optimizer | None,
    scaler,
) -> dict[str, float]:
    training = optimizer is not None
    student.train(training)
    teacher.eval()
    names = (
        "total",
        "unified_reconstruction",
        "positive_diagnostic",
        "negative_diagnostic",
        "cohort_moment",
        "specific_attribution",
        "fine_correlation",
        "insulation",
        "teacher_fraction",
        "specific_magnitude",
        "observed_error",
    )
    totals = {name: 0.0 for name in names}
    groups_seen = 0
    context = nullcontext() if training else torch.no_grad()
    with context:
        for batch in loader:
            grouped_inputs = batch["input_matrix"].to(device, non_blocking=True)
            targets = batch["cell_target"].to(device, non_blocking=True)
            positive = batch["positive_mask"].to(device, non_blocking=True).bool()
            negative = batch["negative_mask"].to(device, non_blocking=True).bool()
            observed = batch["observed_mask"].to(device, non_blocking=True).bool()
            bulk = batch["bulk_patch"].to(device, non_blocking=True)
            batch_groups, group_size = grouped_inputs.shape[:2]
            flat_inputs = grouped_inputs.flatten(0, 1)
            size = flat_inputs.shape[-1]
            upper = torch.triu(
                torch.ones((size, size), dtype=torch.bool, device=device), diagonal=1
            )[None, None, None]
            valid = band_mask(
                size,
                int(loader.dataset.metadata["min_offset"]),
                int(loader.dataset.metadata["max_offset"]),
                device,
            )[None]
            positive &= upper & valid
            negative &= upper & valid
            observed &= upper & valid
            completion_support = positive | negative
            if not positive.any():
                continue
            if training:
                optimizer.zero_grad(set_to_none=True)
            with _autocast():
                outputs = student(flat_inputs)
                cohort = cohort_centered_training_outputs(
                    outputs, flat_inputs, batch_groups, group_size
                )
                prediction = cohort["prediction"]
                # Exact-distance negative controls are target-zero entries, so the
                # union implements one coefficient-free completion regression.
                losses = {
                    "unified_reconstruction": _masked_smooth_l1(
                        prediction, targets, completion_support
                    ),
                    "positive_diagnostic": _masked_smooth_l1(
                        prediction, targets, positive
                    ),
                    "negative_diagnostic": _masked_smooth_l1(
                        prediction, targets, negative
                    ),
                }
                group_target = targets.mean(dim=1)
                group_support = completion_support.any(dim=1)
                losses["cohort_moment"] = _masked_smooth_l1(
                    cohort["group_mean_final_prediction"],
                    group_target,
                    group_support,
                )
                losses["specific_attribution"], _ = (
                    cohort_specific_attribution_loss(
                        cohort["specific"],
                        targets,
                        completion_support,
                        student.specific_scale,
                    )
                )
                with torch.no_grad():
                    teacher_reconstruction, _ = teacher(bulk)
                fine, insulation = reduced_bulk_structure_losses(
                    cohort["group_mean_shared_prediction"],
                    teacher_reconstruction,
                    int(loader.dataset.metadata["min_offset"]),
                    int(loader.dataset.metadata["max_offset"]),
                    int(settings["insulation_window"]),
                )
                losses["fine_correlation"] = fine
                losses["insulation"] = insulation
                completion = (
                    losses["unified_reconstruction"] + losses["cohort_moment"]
                )
                task = completion + float(
                    settings["specific_attribution_weight"]
                ) * losses["specific_attribution"]
                structure = (
                    float(settings["bulk_fine_fraction"])
                    * losses["fine_correlation"]
                    + float(settings["bulk_insulation_fraction"])
                    * losses["insulation"]
                )
                teacher_loss = (
                    teacher_scale
                    * float(settings["bulk_structure_weight"])
                    * structure
                )
                loss = task + teacher_loss
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    student.parameters(), float(settings["gradient_clip_norm"])
                )
                scaler.step(optimizer)
                scaler.update()
            observed_prediction = prediction[observed]
            observed_target = targets[observed]
            values = {
                "total": loss,
                **losses,
                "teacher_fraction": teacher_loss.detach()
                / (task.detach() + teacher_loss.detach()).clamp_min(1e-8),
                "specific_magnitude": cohort["specific"].abs().mean(),
                "observed_error": (
                    observed_prediction - observed_target
                ).abs().mean(),
            }
            for name in names:
                totals[name] += float(values[name].detach()) * batch_groups
            groups_seen += batch_groups
    return {
        name: value / max(groups_seen, 1) for name, value in totals.items()
    }


def train_student(config: dict, teacher_checkpoint: Path) -> Path:
    config = relative_config(config)
    teacher_checkpoint = resolve_path(teacher_checkpoint)
    _seed_everything(int(config["seed"]))
    device = select_cuda_device()
    data, settings = config["data"], config["student_training"]
    output_dir = resolve_path(settings["output_dir"])
    resolution = int(data["resolution"])
    resolution_label = (
        f"{resolution // 1_000_000}Mb"
        if resolution >= 1_000_000
        else f"{resolution // 1_000}kb"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config.json").open("w") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")

    teacher = BulkTeacherAutoencoder(
        1,
        int(config["teacher_model"]["base_channels"]),
        int(config["teacher_model"]["feature_channels"]),
    ).to(device)
    teacher.load_state_dict(
        torch.load(teacher_checkpoint, map_location=device)["model"]
    )
    freeze_teacher(teacher)
    student = build_student(config).to(device)
    common = {
        "student_root": resolve_path(data["student_output_dir"]),
        "teacher_root": resolve_path(data["teacher_output_dir"]),
        "mask_fraction": float(data["mask_fraction"]),
        "seed": int(config["seed"]),
        "patch_size": int(data["patch_size"]),
        "stride": int(data["stride"]),
        "group_size": int(data["group_size"]),
    }
    train_data = CohortPatchDataset(
        split="train",
        max_coordinate_groups=int(data["max_train_coordinate_groups"]),
        **common,
    )
    val_data = CohortPatchDataset(
        split="val",
        max_coordinate_groups=int(data["max_eval_coordinate_groups"]),
        **common,
    )
    loader_args = {
        "batch_size": int(settings["batch_size"]),
        "num_workers": int(settings["num_workers"]),
        "pin_memory": True,
        "persistent_workers": False,
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    scaler = _grad_scaler()
    best, stale = math.inf, 0
    history = []
    best_path = output_dir / "student_best.pt"
    last_path = output_dir / "student_last.pt"
    for epoch in range(1, int(settings["epochs"]) + 1):
        train_data.set_epoch(epoch)
        teacher_scale = _ramp(
            epoch,
            int(settings["teacher_warmup_epochs"]),
            int(settings["teacher_ramp_epochs"]),
        )
        train_metrics = _epoch(
            student,
            teacher,
            train_loader,
            device,
            settings,
            teacher_scale,
            optimizer,
            scaler,
        )
        val_metrics = _epoch(
            student, teacher, val_loader, device, settings, 1.0, None, scaler
        )
        row = {
            "epoch": epoch,
            "teacher_scale": teacher_scale,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        print(
            f"V27-{resolution_label} unified-comp {epoch}: "
            f"recon={train_metrics['unified_reconstruction']:.5f} "
            f"pos_diag={train_metrics['positive_diagnostic']:.5f} "
            f"neg_diag={train_metrics['negative_diagnostic']:.5f} "
            f"cohort={train_metrics['cohort_moment']:.5f} "
            f"attr={train_metrics['specific_attribution']:.5f} "
            f"fine={train_metrics['fine_correlation']:.4f} "
            f"ins={train_metrics['insulation']:.4f} "
            f"teacher={train_metrics['teacher_fraction']:.3f} "
            f"val_total={val_metrics['total']:.5f}",
            flush=True,
        )
        criterion = val_metrics["total"]
        improved = criterion < best - float(settings["minimum_delta"])
        if improved:
            best, stale = criterion, 0
        else:
            stale += 1
        payload = {
            "model": student.state_dict(),
            "epoch": epoch,
            "criterion": criterion,
            "checkpoint_criterion": "validation_total_objective",
            "val_metrics": val_metrics,
            "teacher_checkpoint": relative_path(teacher_checkpoint),
            "config": config,
            "loss_scheme": LOSS_SCHEME,
            "retained_objectives": RETAINED_OBJECTIVES,
            "diagnostic_only_metrics": [
                "positive_diagnostic",
                "negative_diagnostic",
            ],
        }
        _atomic_torch_save(payload, last_path)
        if improved:
            _atomic_torch_save(payload, best_path)
        _write_history(history, output_dir / "student_history.csv")
        if stale >= int(settings["early_stopping_patience"]):
            break
    return best_path
