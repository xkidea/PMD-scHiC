"""Project paths are relative to 1.main; manifest paths to their JSON file."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def relative_path(value: str | Path, base: Path = PROJECT_ROOT) -> str:
    return Path(os.path.relpath(resolve_path(value), base.resolve())).as_posix()


def relative_config(config: dict) -> dict:
    """Copy config path fields into project-relative form before saving."""
    from copy import deepcopy

    result = deepcopy(config)
    for section, keys in {
        "data": ("student_output_dir", "teacher_output_dir"),
        "initialization": ("teacher_checkpoint",),
        "student_training": ("output_dir",),
        "benchmark": ("split_manifest", "fold_manifest"),
    }.items():
        for key in keys:
            value = result.get(section, {}).get(key)
            if value is not None:
                result[section][key] = relative_path(value)
    return result
