#!/usr/bin/env python3
"""Stage 2: train one held-out fold using this run's frozen bulk teacher."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pmd_schic.configuration import load_student_config
from pmd_schic.student_training import train_student
from pmd_schic.utils.paths import relative_path, resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Relative paths are based on the project directory (1.main).")
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    config = load_student_config(ROOT / "configs/student.yaml")
    output = resolve_path(args.run_dir) / "students" / f"fold_{args.fold}" / "training"
    if (output / "student_best.pt").exists():
        raise FileExistsError("Use a new output directory for training from scratch")
    config["experiment"]["fold"] = args.fold
    config["experiment"]["split_protocol"] = "five-fold cross-validation by cell"
    config["data"]["student_output_dir"] = relative_path(args.dataset_root / "five_fold_splits" / f"fold_{args.fold}")
    config["data"]["teacher_output_dir"] = relative_path(args.dataset_root / "gm12878_bulk_1mb")
    config["initialization"]["teacher_checkpoint"] = relative_path(args.teacher_checkpoint)
    config["student_training"]["output_dir"] = relative_path(output)
    if not resolve_path(args.teacher_checkpoint).is_file():
        raise FileNotFoundError(args.teacher_checkpoint)
    print(relative_path(train_student(config, resolve_path(args.teacher_checkpoint))), flush=True)


if __name__ == "__main__":
    main()
