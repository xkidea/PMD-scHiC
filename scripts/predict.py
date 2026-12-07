#!/usr/bin/env python3
"""Predict held-out cells using only the newly trained PMD-scHiC student."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pmd_schic.student import build_student
from pmd_schic.inference import infer_band
from pmd_schic.configuration import LOSS_SCHEME
from pmd_schic.utils.paths import relative_path, resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Relative paths are based on the project directory (1.main).")
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run = resolve_path(args.run_dir)
    dataset = resolve_path(args.dataset_root)
    checkpoint_path = run / "students" / f"fold_{args.fold}/training/student_best.pt"
    device = torch.device("cuda:0")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint["loss_scheme"] != LOSS_SCHEME:
        raise ValueError("Unexpected student loss scheme")
    model = build_student(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    records = [r for r in json.loads((dataset / "evaluation_cells.json").read_text()) if r["fold"] == args.fold]
    output = run / "predictions" / f"fold_{args.fold}"
    output.mkdir(parents=True, exist_ok=True)
    for number, record in enumerate(records, 1):
        raw_path = dataset / "gm12878_single_cells_1mb/evaluation_bands" / f"{record['canonical_id']}.npz"
        if not raw_path.exists():
            raw_path = resolve_path(record["evaluation_band"], dataset)
        with np.load(raw_path) as archive:
            bands = {chrom: infer_band(model, archive[chrom], checkpoint["config"], device, args.batch_size)
                     for chrom in archive.files}
        if any(not np.isfinite(b).all() or (b < 0).any() for b in bands.values()):
            raise RuntimeError(f"Invalid prediction for {record['canonical_id']}")
        np.savez_compressed(output / f"{record['canonical_id']}.npz", **bands)
        record["evaluation_band"] = relative_path(raw_path, dataset)
        if number % 10 == 0:
            print(f"Fold {args.fold}: predicted {number}/{len(records)} cells", flush=True)
    metadata = {"fold": args.fold, "cells": records, "checkpoint": relative_path(checkpoint_path),
                "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "checkpoint_epoch": checkpoint["epoch"], "loss_scheme": checkpoint["loss_scheme"],
                "inference_precision": "float32 (historical protocol)", "chromosomes": [f"chr{i}" for i in range(1, 23)]}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
