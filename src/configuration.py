from __future__ import annotations

import math
from pathlib import Path
import yaml
from .utils.paths import relative_config, relative_path, resolve_path


LOSS_SCHEME = "unified_completion_coefficient_free"
RETAINED_OBJECTIVES = [
    "unified_reconstruction",
    "cohort_moment",
    "specific_attribution",
    "fine_correlation",
    "insulation",
]
REQUIRED_LOSS_SETTINGS = {
    "specific_attribution_weight",
    "bulk_structure_weight",
    "bulk_fine_fraction",
    "bulk_insulation_fraction",
}
FORBIDDEN_LOSS_SETTINGS = {
    "positive_weight",
    "negative_weight",
    "cohort_moment_weight",
    "group_specific_mean_weight",
    "distance_pcc_weight",
    "feature_kd_weight",
    "checkpoint_negative_fraction",
    "checkpoint_fine_fraction",
}
__all__ = [
    "LOSS_SCHEME",
    "RETAINED_OBJECTIVES",
    "load_base_config",
    "load_student_config",
]

def load_base_config(path: Path) -> dict:
    path = resolve_path(path)
    with path.open() as handle:
        config = yaml.safe_load(handle)
    # Config paths are relative to the directory containing configs/.
    root = path.resolve().parent.parent

    def resolve(value):
        if value is None:
            return value
        candidate = Path(value).expanduser()
        return relative_path(candidate if candidate.is_absolute() else root / candidate)

    for section, keys in {
        "data": ("student_output_dir", "teacher_output_dir"),
        "initialization": ("teacher_checkpoint",),
        "student_training": ("output_dir",),
        "benchmark": ("split_manifest", "fold_manifest"),
    }.items():
        values = config.get(section, {})
        for key in keys:
            if key in values:
                values[key] = resolve(values[key])

    output = Path(config["student_training"]["output_dir"])
    expected_output_name = str(
        config.get("experiment", {}).get("output_basename", "bulk_v27")
    )
    if output.name != expected_output_name:
        raise ValueError(
            f"V27 output_dir must end in result/{expected_output_name}"
        )
    config["student_training"]["output_dir"] = str(output)
    return relative_config(config)

def load_student_config(path: Path) -> dict:
    config = load_base_config(path)
    settings = config["student_training"]
    missing = REQUIRED_LOSS_SETTINGS - settings.keys()
    if missing:
        raise ValueError(
            f"Unified-completion config is missing settings: {sorted(missing)}"
        )
    present = FORBIDDEN_LOSS_SETTINGS & settings.keys()
    if present:
        raise ValueError(
            "Coefficient-free completion must not configure: "
            f"{sorted(present)}"
        )
    fractions = float(settings["bulk_fine_fraction"]) + float(
        settings["bulk_insulation_fraction"]
    )
    if not math.isclose(fractions, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("bulk_fine_fraction + bulk_insulation_fraction must equal 1")
    return config
