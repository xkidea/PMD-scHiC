#!/usr/bin/env python3
"""Copy the exact training/evaluation inputs into the shared dataset directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pmd_schic.utils.paths import relative_path, resolve_path


def portable_metadata(value, base, mappings):
    """Rebase copied JSON paths; retain only a basename for unrelated sources."""
    if isinstance(value, dict):
        return {portable_metadata(k, base, mappings): portable_metadata(v, base, mappings)
                for k, v in value.items()}
    if isinstance(value, list):
        return [portable_metadata(item, base, mappings) for item in value]
    if isinstance(value, str) and Path(value).is_absolute():
        path = Path(value)
        for old, new in mappings:
            try:
                suffix = path.relative_to(old)
            except ValueError:
                continue
            return relative_path(new / suffix, base)
        return (Path("source") / path.name).as_posix()
    return value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Relative paths are based on the project directory (1.main).")
    parser.add_argument("--source-project", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    parser.add_argument("--bulk-source", type=Path, default=Path("data_sources/bulk"))
    parser.add_argument("--single-cell-source", type=Path, default=Path("data_sources/single_cells"))
    parser.add_argument("--raw-cells-source", type=Path, default=Path("data_sources/raw_cells"))
    args = parser.parse_args()
    source, dataset = resolve_path(args.source_project), resolve_path(args.dataset_root)
    bulk_source = resolve_path(args.bulk_source)
    single_source = resolve_path(args.single_cell_source)
    raw_source = resolve_path(args.raw_cells_source)
    for folder in (source, bulk_source, single_source, raw_source):
        if not folder.is_dir():
            raise FileNotFoundError(f"Input directory not found: {relative_path(folder)}")
    mappings = [(bulk_source, dataset / "gm12878_bulk_1mb"),
                (single_source, dataset / "gm12878_single_cells_1mb"),
                (raw_source, dataset / "gm12878_single_cells_1mb/raw_evaluation_inputs")]
    source_roots = [(bulk_source, "bulk_source"), (single_source, "single_cell_source"),
                    (raw_source, "raw_cells_source"), (source, "source_project")]
    dataset.mkdir(parents=True, exist_ok=True)
    records = []

    def copy_file(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        content = None
        if src.suffix == ".json":
            content = (json.dumps(portable_metadata(json.loads(src.read_text()), dst.parent, mappings),
                                  indent=2) + "\n").encode()
        source_hash = hashlib.sha256(content).hexdigest() if content is not None else sha256(src)
        if dst.exists():
            if sha256(dst) != source_hash:
                raise RuntimeError(f"Existing dataset differs; refusing overwrite: {dst}")
        else:
            if content is None:
                shutil.copyfile(src, dst)
            else:
                dst.write_bytes(content)
        if dst.is_symlink() or sha256(dst) != source_hash:
            raise RuntimeError(f"Copy verification failed: {dst}")
        origin = src.name
        for folder, label in source_roots:
            if src.is_relative_to(folder):
                origin = (Path(label) / src.relative_to(folder)).as_posix()
                break
        records.append({"source": origin, "destination": relative_path(dst, dataset),
                        "bytes": dst.stat().st_size, "sha256": source_hash})

    for old, new in [
        (bulk_source,
         dataset / "gm12878_bulk_1mb"),
        (single_source,
         dataset / "gm12878_single_cells_1mb"),
    ]:
        for path in sorted(old.rglob("*")):
            if path.is_file():
                copy_file(path, new / path.relative_to(old))
        print(f"Copied and verified {new.name}", flush=True)

    cells_root = dataset / "gm12878_single_cells_1mb/cells"
    split_root = dataset / "five_fold_splits"
    split_source = source / "fivefold_views"
    test_records = []
    for fold in range(5):
        folder = split_root / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        original = split_source / f"fold_{fold}"
        for name in ["cell_splits.json", "metadata.json", "split_provenance.json"]:
            copy_file(original / name, dataset / "provenance/original_five_fold_splits" / f"fold_{fold}" / name)
        splits = json.loads((original / "cell_splits.json").read_text())
        splits.pop("reference_fold_checks", None)
        for split, entries in splits["splits"].items():
            for entry in entries:
                entry["processed_cell_dir"] = relative_path(cells_root / entry["cell_id"], folder)
                if split == "test":
                    test_records.append({"fold": fold, "canonical_id": f"cell_{entry['global_index']:03d}",
                                         "source_cell_id": entry["cell_id"]})
        metadata = json.loads((original / "metadata.json").read_text())
        metadata["cells_root"] = relative_path(cells_root, folder)
        metadata["source_processed_root"] = relative_path(cells_root.parent, folder)
        metadata["split_manifest"] = "cell_splits.json"
        splits = portable_metadata(splits, folder, mappings)
        metadata = portable_metadata(metadata, folder, mappings)
        (folder / "cell_splits.json").write_text(json.dumps(splits, indent=2) + "\n")
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    assert len(test_records) == len({row["canonical_id"] for row in test_records}) == 355
    fold_counts = [sum(row["fold"] == fold for row in test_records) for fold in range(5)]
    assert fold_counts == [71, 71, 71, 71, 71]
    bulk_bins = {}
    for i in range(1, 23):
        chrom = f"chr{i}"
        with np.load(dataset / "gm12878_bulk_1mb/chromosomes" / f"{chrom}.npz") as arrays:
            bulk_bins[chrom] = int(arrays["n_bins"])
    bands_root = dataset / "gm12878_single_cells_1mb/evaluation_bands"
    bands_root.mkdir(parents=True, exist_ok=True)
    verified = 0
    for number, record in enumerate(test_records, 1):
        cell, canonical, fold = record["source_cell_id"], record["canonical_id"], record["fold"]
        # input.pkl contains only raw contact maps, never enhanced predictions.
        original = raw_source / cell / "input.pkl"
        copied = dataset / "gm12878_single_cells_1mb/raw_evaluation_inputs" / cell / "input.pkl"
        copy_file(original, copied)
        with copied.open("rb") as handle:
            matrices = pickle.load(handle)
        bands = {}
        reference = source / f"frozen_results/primary_benchmark/fold_{fold}/inference/method_enhanced_bands/{canonical}.npz"
        with (np.load(reference) if reference.is_file() else nullcontext()) as reference_archive:
            for chrom in bulk_bins:
                sparse = matrices[chrom]
                band = np.zeros((sparse.shape[0], 51), dtype=np.float32)
                coo = sparse.tocoo()
                for row, col, value in zip(coo.row, coo.col, coo.data):
                    row, col = min(row, col), max(row, col)
                    offset = col - row
                    if 1 <= offset <= 50:
                        band[row, offset] += float(value)
                band = band[:min(len(band), bulk_bins[chrom])]
                if reference_archive is not None:
                    if not np.array_equal(band, reference_archive[f"raw__{chrom}"]):
                        raise RuntimeError(f"Raw evaluation input differs from paper: {cell}/{chrom}")
                    verified += 1
                bands[chrom] = band
        destination = bands_root / f"{canonical}.npz"
        if destination.exists():
            with np.load(destination) as archive:
                if set(archive.files) != set(bands) or any(not np.array_equal(archive[k], v) for k, v in bands.items()):
                    raise RuntimeError(f"Existing evaluation bands differ: {destination}")
        else:
            np.savez_compressed(destination, **bands)
        record["evaluation_band"] = relative_path(destination, dataset)
        record["sha256"] = sha256(destination)
        if number % 50 == 0:
            print(f"Prepared raw evaluation bands: {number}/{len(test_records)}", flush=True)

    (dataset / "evaluation_cells.json").write_text(json.dumps(test_records, indent=2) + "\n")
    manifest = {"copies": records, "copied_files": len(records),
                "copied_bytes": sum(row["bytes"] for row in records),
                "raw_cell_chromosome_arrays_verified_against_paper": verified,
                "no_historical_pmd_predictions_or_weights_copied": True,
                "evaluation_cells": len(test_records), "evaluation_fold_counts": fold_counts}
    path = dataset / "provenance/main_data_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    if any(path.is_symlink() for path in dataset.rglob("*")):
        raise RuntimeError("Dataset contains a symbolic link")
    print(json.dumps({k: v for k, v in manifest.items() if k != "copies"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
