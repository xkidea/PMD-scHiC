#!/usr/bin/env python3
"""Stage 1: train the bulk Hi-C teacher from scratch."""
from pathlib import Path
import argparse
import json
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pmd_schic.teacher_training import train_teacher
from pmd_schic.training_utils import _seed_everything, select_cuda_device
from pmd_schic.utils.paths import relative_path, resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Relative paths are based on the project directory (1.main).")
    parser.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.output = resolve_path(args.output)
    if (args.output / "teacher_best.pt").exists():
        raise FileExistsError("Use a new output directory for training from scratch")
    config = yaml.safe_load(resolve_path(args.config).read_text())
    config["data"]["teacher_output_dir"] = relative_path(args.dataset_root / "gm12878_bulk_1mb")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
    _seed_everything(int(config["seed"]))
    checkpoint = train_teacher(config, select_cuda_device(), args.output)
    (args.output / "training_record.json").write_text(json.dumps({
        "checkpoint": relative_path(checkpoint), "seed": config["seed"],
        "initialization": "random; no pretrained checkpoint loaded"}, indent=2) + "\n")
    print(relative_path(checkpoint), flush=True)


if __name__ == "__main__":
    main()
