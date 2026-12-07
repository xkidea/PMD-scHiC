from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
from torch.utils.data import Dataset
from .utils.paths import resolve_path


def patch_starts(n_bins: int, patch_size: int, stride: int) -> list[int]:
    if n_bins <= patch_size:
        return [0]
    starts = list(range(0, n_bins - patch_size + 1, stride))
    final = n_bins - patch_size
    if starts[-1] != final:
        starts.append(final)
    return starts

def _normalized_build(value: str) -> str:
    normalized = str(value).strip().lower().replace("_", "").replace("-", "")
    aliases = {
        "grch37": "hg19",
        "b37": "hg19",
        "hg19": "hg19",
        "grch38": "hg38",
        "hg38": "hg38",
    }
    return aliases.get(normalized, normalized)


def validate_compatible_builds(student_build: str, teacher_build: str) -> None:
    student = _normalized_build(student_build)
    teacher = _normalized_build(teacher_build)
    if not student or student == "unknown" or not teacher or teacher == "unknown":
        raise ValueError("Both student and teacher genome builds must be known")
    if student != teacher:
        raise ValueError(
            f"Genome-build mismatch: single-cell data are {student_build}, "
            f"but bulk teacher data are {teacher_build}"
        )


def _stable_uint64(text: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little"))


def _splitmix64(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.uint64, copy=True)
    values += np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def select_hidden_contacts(
    rows: np.ndarray,
    cols: np.ndarray,
    fraction: float,
    seed: int,
    cell_id: str,
    chromosome: str,
    split: str,
    epoch: int = 0,
) -> np.ndarray:
    if not 0.0 <= fraction < 1.0:
        raise ValueError("mask_fraction must be in [0, 1)")
    hidden = np.zeros(len(rows), dtype=bool)
    count = int(round(len(rows) * fraction))
    if count == 0:
        return hidden
    effective_epoch = epoch if split == "train" else 0
    base = _stable_uint64(
        f"{seed}:{split}:{cell_id}:{chromosome}:{effective_epoch}"
    )
    coordinate_keys = (
        rows.astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93)
        ^ cols.astype(np.uint64) * np.uint64(0xA5A3564E27F8862F)
        ^ base
    )
    scores = _splitmix64(coordinate_keys)
    chosen = np.argsort(scores, kind="stable")[:count]
    hidden[chosen] = True
    return hidden


def sample_exact_distance_negatives(
    observed_rows: np.ndarray,
    observed_cols: np.ndarray,
    positive_rows: np.ndarray,
    positive_cols: np.ndarray,
    start: int,
    patch_size: int,
    seed_text: str,
    valid_end: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return matched positives and unique true-zero negatives at exact offsets."""
    end = min(start + patch_size, int(valid_end)) if valid_end is not None else start + patch_size
    matched_positive_rows: list[int] = []
    matched_positive_cols: list[int] = []
    negative_rows: list[int] = []
    negative_cols: list[int] = []
    observed_offsets = observed_cols - observed_rows
    positive_offsets = positive_cols - positive_rows
    for offset in sorted(set(int(value) for value in positive_offsets)):
        positive_indices = np.flatnonzero(positive_offsets == offset)
        candidate_rows = np.arange(start, end - offset, dtype=np.int32)
        occupied_rows = observed_rows[observed_offsets == offset]
        candidate_rows = candidate_rows[~np.isin(candidate_rows, occupied_rows)]
        take = min(len(positive_indices), len(candidate_rows))
        if take == 0:
            continue
        rng = np.random.default_rng(
            int(_stable_uint64(f"{seed_text}:{offset}"))
        )
        chosen_positives = positive_indices[rng.permutation(len(positive_indices))[:take]]
        chosen_negatives = candidate_rows[rng.permutation(len(candidate_rows))[:take]]
        matched_positive_rows.extend(positive_rows[chosen_positives].tolist())
        matched_positive_cols.extend(positive_cols[chosen_positives].tolist())
        negative_rows.extend(chosen_negatives.tolist())
        negative_cols.extend((chosen_negatives + offset).tolist())
    return tuple(
        np.asarray(values, dtype=np.int32)
        for values in (
            matched_positive_rows,
            matched_positive_cols,
            negative_rows,
            negative_cols,
        )
    )


def _load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _metadata_build(metadata: dict) -> str:
    return str(metadata.get("genome_build", metadata.get("bulk_genome_build", "unknown")))


class SingleCellPatchDataset(Dataset):
    def __init__(
        self,
        student_root: Path,
        split: str,
        teacher_root: Path | None = None,
        mask_fraction: float = 0.15,
        seed: int = 20_260_716,
        patch_size: int = 256,
        stride: int = 128,
        cache_size: int = 256,
        max_patches_per_cell: int | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.root = resolve_path(student_root)
        self.split = split
        self.mask_fraction = float(mask_fraction)
        self.seed = int(seed)
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.cache_size = int(cache_size)
        self.max_patches_per_cell = (
            None if max_patches_per_cell is None else int(max_patches_per_cell)
        )
        if self.max_patches_per_cell is not None and self.max_patches_per_cell <= 0:
            raise ValueError("max_patches_per_cell must be positive")
        self.epoch = 0
        self.metadata = _load_json(self.root / "metadata.json")
        self.cells_root = resolve_path(self.metadata["cells_root"], self.root)
        # A consolidated dataset can be moved even if its old metadata was absolute.
        if self.root.parent.name == "five_fold_splits":
            cells_root = self.root.parent.parent / "gm12878_single_cells_1mb/cells"
            if cells_root.is_dir():
                self.cells_root = cells_root
        manifest = _load_json(self.root / "cell_splits.json")
        self.cell_ids = [row["cell_id"] for row in manifest["splits"][split]]
        self.chromosomes = list(self.metadata["chromosomes"])
        self._cache: OrderedDict[tuple[str, str], dict[str, np.ndarray]] = OrderedDict()
        self._teacher_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self.teacher_root = resolve_path(teacher_root) if teacher_root is not None else None
        if self.teacher_root is not None:
            teacher_metadata = _load_json(self.teacher_root / "metadata.json")
            validate_compatible_builds(
                _metadata_build(self.metadata), _metadata_build(teacher_metadata)
            )
            if int(teacher_metadata["resolution"]) != int(self.metadata["resolution"]):
                raise ValueError("Teacher and student resolutions differ")

        starts_by_chromosome = {
            chromosome: patch_starts(
                int(self.metadata["n_bins"][chromosome]), self.patch_size, self.stride
            )
            for chromosome in self.chromosomes
        }
        coordinate_patches = [
            (chromosome, start)
            for chromosome in self.chromosomes
            for start in starts_by_chromosome[chromosome]
        ]
        self.patches = []
        for cell_id in self.cell_ids:
            selected = coordinate_patches
            if (
                self.max_patches_per_cell is not None
                and len(selected) > self.max_patches_per_cell
            ):
                selected = sorted(
                    selected,
                    key=lambda item: hashlib.sha256(
                        f"{self.seed}:{self.split}:{cell_id}:{item[0]}:{item[1]}".encode()
                    ).digest(),
                )[: self.max_patches_per_cell]
                selected = sorted(
                    selected, key=lambda item: (int(item[0][3:]), item[1])
                )
            self.patches.extend(
                (cell_id, chromosome, start) for chromosome, start in selected
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.patches)

    def _load_student(self, cell_id: str, chromosome: str) -> dict[str, np.ndarray]:
        key = (cell_id, chromosome)
        if key not in self._cache:
            path = self.cells_root / cell_id / f"{chromosome}.npz"
            with np.load(path) as saved:
                arrays = {name: saved[name] for name in saved.files}
            self._cache[key] = arrays
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return self._cache[key]

    def _teacher_path(self, chromosome: str) -> Path:
        assert self.teacher_root is not None
        candidates = (
            self.teacher_root / "bulk" / "chromosomes" / f"{chromosome}.npz",
            self.teacher_root / "chromosomes" / f"{chromosome}.npz",
            self.teacher_root / f"{chromosome}.npz",
        )
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(f"No teacher cache for {chromosome} under {self.teacher_root}")

    def _dense_patch(
        self,
        rows: np.ndarray,
        cols: np.ndarray,
        values: np.ndarray,
        start: int,
    ) -> np.ndarray:
        end = start + self.patch_size
        keep = (rows >= start) & (rows < end) & (cols >= start) & (cols < end)
        local_rows = rows[keep] - start
        local_cols = cols[keep] - start
        matrix = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
        matrix[local_rows, local_cols] = values[keep]
        matrix[local_cols, local_rows] = values[keep]
        return matrix

    def _bulk_patch(self, chromosome: str, start: int) -> torch.Tensor:
        if chromosome not in self._teacher_cache:
            with np.load(self._teacher_path(chromosome)) as saved:
                self._teacher_cache[chromosome] = {
                    name: saved[name] for name in saved.files
                }
        arrays = self._teacher_cache[chromosome]
        offsets = arrays["cols"] - arrays["rows"]
        valid = (
            (offsets >= int(self.metadata["min_offset"]))
            & (offsets <= int(self.metadata["max_offset"]))
        )
        matrix = self._dense_patch(
            arrays["rows"][valid],
            arrays["cols"][valid],
            arrays["counts"][valid].astype(np.float32),
            start,
        )
        return torch.from_numpy(np.log1p(matrix)[None])

    def __getitem__(self, index: int) -> dict:
        cell_id, chromosome, start = self.patches[index]
        arrays = self._load_student(cell_id, chromosome)
        rows, cols = arrays["rows"], arrays["cols"]
        hidden = select_hidden_contacts(
            rows,
            cols,
            self.mask_fraction,
            self.seed,
            cell_id,
            chromosome,
            self.split,
            self.epoch,
        )
        visible = ~hidden
        input_matrix = self._dense_patch(
            rows[visible], cols[visible], np.ones(int(visible.sum()), dtype=np.float32), start
        )
        end = start + self.patch_size
        in_patch = hidden & (rows >= start) & (rows < end) & (cols >= start) & (cols < end)
        positive_rows = rows[in_patch]
        positive_cols = cols[in_patch]
        pos_rows, pos_cols, neg_rows, neg_cols = sample_exact_distance_negatives(
            rows,
            cols,
            positive_rows,
            positive_cols,
            start,
            self.patch_size,
            f"{self.seed}:{self.split}:{cell_id}:{chromosome}:{start}:{self.epoch if self.split == 'train' else 0}",
        )
        positive_mask = self._dense_patch(
            pos_rows, pos_cols, np.ones(len(pos_rows), dtype=np.float32), start
        ).astype(bool)
        negative_mask = self._dense_patch(
            neg_rows, neg_cols, np.ones(len(neg_rows), dtype=np.float32), start
        ).astype(bool)
        loss_mask = positive_mask | negative_mask
        target = positive_mask.astype(np.float32)
        sample = {
            "input_matrix": torch.from_numpy(input_matrix[None]),
            "target_binary": torch.from_numpy(target[None]),
            "positive_mask": torch.from_numpy(positive_mask[None]),
            "negative_mask": torch.from_numpy(negative_mask[None]),
            "loss_mask": torch.from_numpy(loss_mask[None]),
            "cell_id": cell_id,
            "chromosome": chromosome,
            "start_bin": start,
            "end_bin": min(start + self.patch_size, int(arrays["n_bins"])),
        }
        if self.teacher_root is not None:
            sample["bulk_patch"] = self._bulk_patch(chromosome, start)
        return sample


class BulkPatchDataset(Dataset):
    """Bulk teacher patches, with every chromosome/start coordinate exactly once."""

    def __init__(
        self,
        teacher_root: Path,
        patch_size: int = 256,
        stride: int = 128,
        chromosomes: Iterable[str] | None = None,
        cache_size: int = 4,
    ) -> None:
        self.root = resolve_path(teacher_root)
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.cache_size = int(cache_size)
        self.metadata = _load_json(self.root / "metadata.json")
        self.chromosomes = list(chromosomes or self.metadata["chromosomes"])
        invalid = set(self.chromosomes) - set(self.metadata["chromosomes"])
        if invalid:
            raise ValueError(f"Unknown teacher chromosomes: {sorted(invalid)}")
        self.patches = [
            (chromosome, start)
            for chromosome in self.chromosomes
            for start in patch_starts(
                int(self.metadata["n_bins"][chromosome]), self.patch_size, self.stride
            )
        ]
        if len(self.patches) != len(set(self.patches)):
            raise RuntimeError("Duplicate bulk teacher coordinates")
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.patches)

    def _load(self, chromosome: str) -> dict[str, np.ndarray]:
        if chromosome not in self._cache:
            path = self.root / "chromosomes" / f"{chromosome}.npz"
            with np.load(path) as saved:
                self._cache[chromosome] = {name: saved[name] for name in saved.files}
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(chromosome)
        return self._cache[chromosome]

    def __getitem__(self, index: int) -> dict:
        chromosome, start = self.patches[index]
        arrays = self._load(chromosome)
        end = start + self.patch_size
        rows, cols = arrays["rows"], arrays["cols"]
        offsets = cols - rows
        keep = (
            (rows >= start)
            & (rows < end)
            & (cols >= start)
            & (cols < end)
            & (offsets >= int(self.metadata["min_offset"]))
            & (offsets <= int(self.metadata["max_offset"]))
        )
        local_rows = rows[keep] - start
        local_cols = cols[keep] - start
        matrix = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
        values = np.log1p(arrays["counts"][keep].astype(np.float32))
        matrix[local_rows, local_cols] = values
        matrix[local_cols, local_rows] = values
        return {
            "bulk_patch": torch.from_numpy(matrix[None]),
            "chromosome": chromosome,
            "start_bin": start,
            "end_bin": min(end, int(arrays["n_bins"])),
        }

class CohortPatchDataset(SingleCellPatchDataset):
    """K cells at one coordinate and exactly one bulk patch per item."""

    def __init__(
        self,
        *args,
        group_size: int = 6,
        max_coordinate_groups: int | None = None,
        **kwargs,
    ) -> None:
        # Parent utilities provide validated metadata, cell splits and LRU caches.
        super().__init__(*args, max_patches_per_cell=None, **kwargs)
        self.group_size = int(group_size)
        if self.group_size < 2 or self.group_size > len(self.cell_ids):
            raise ValueError("group_size must be between 2 and the split cell count")
        coordinates = [
            (chromosome, start)
            for chromosome in self.chromosomes
            for start in patch_starts(
                int(self.metadata["n_bins"][chromosome]),
                self.patch_size,
                self.stride,
            )
        ]
        if max_coordinate_groups is not None and len(coordinates) > max_coordinate_groups:
            coordinates = sorted(
                coordinates,
                key=lambda item: hashlib.sha256(
                    f"v27:{self.seed}:{self.split}:{item[0]}:{item[1]}".encode()
                ).digest(),
            )[: int(max_coordinate_groups)]
        self.coordinates = sorted(coordinates, key=lambda x: (int(x[0][3:]), x[1]))
        # Avoid exposing the parent's cell-major patch list by accident.
        self.patches = self.coordinates

    def __len__(self) -> int:
        return len(self.coordinates)

    def _group_cells(self, chromosome: str, start: int) -> list[str]:
        effective_epoch = self.epoch if self.split == "train" else 0
        ordered = sorted(
            self.cell_ids,
            key=lambda cell_id: hashlib.sha256(
                f"v27:{self.seed}:{self.split}:{effective_epoch}:{chromosome}:"
                f"{start}:{cell_id}".encode()
            ).digest(),
        )
        return ordered[: self.group_size]

    def _cell_patch(self, cell_id: str, chromosome: str, start: int) -> dict:
        arrays = self._load_student(cell_id, chromosome)
        rows, cols = arrays["rows"], arrays["cols"]
        values = np.log1p(arrays["counts"].astype(np.float32))
        hidden = select_hidden_contacts(
            rows, cols, self.mask_fraction, self.seed, cell_id, chromosome,
            self.split, self.epoch,
        )
        visible = ~hidden
        input_counts = self._dense_patch(
            rows[visible], cols[visible], values[visible], start
        )
        observed = self._dense_patch(
            rows[visible], cols[visible],
            np.ones(int(visible.sum()), np.float32), start,
        ).astype(bool)
        target = self._dense_patch(rows, cols, values, start)
        end = start + self.patch_size
        in_patch = (
            hidden & (rows >= start) & (rows < end)
            & (cols >= start) & (cols < end)
        )
        pos_rows, pos_cols, neg_rows, neg_cols = sample_exact_distance_negatives(
            rows, cols, rows[in_patch], cols[in_patch], start, self.patch_size,
            f"v27:{self.seed}:{self.split}:{cell_id}:{chromosome}:{start}:"
            f"{self.epoch if self.split == 'train' else 0}",
            valid_end=int(arrays["n_bins"]),
        )
        positive = self._dense_patch(
            pos_rows, pos_cols, np.ones(len(pos_rows), np.float32), start
        ).astype(bool)
        negative = self._dense_patch(
            neg_rows, neg_cols, np.ones(len(neg_rows), np.float32), start
        ).astype(bool)
        return {
            "input": np.stack((input_counts, observed.astype(np.float32))),
            "target": target[None],
            "observed": observed[None],
            "positive": positive[None],
            "negative": negative[None],
        }

    def __getitem__(self, index: int) -> dict:
        chromosome, start = self.coordinates[index]
        cell_ids = self._group_cells(chromosome, start)
        cells = [self._cell_patch(cell_id, chromosome, start) for cell_id in cell_ids]
        sample = {
            "input_matrix": torch.from_numpy(np.stack([x["input"] for x in cells])),
            "cell_target": torch.from_numpy(np.stack([x["target"] for x in cells])),
            "observed_mask": torch.from_numpy(np.stack([x["observed"] for x in cells])),
            "positive_mask": torch.from_numpy(np.stack([x["positive"] for x in cells])),
            "negative_mask": torch.from_numpy(np.stack([x["negative"] for x in cells])),
            "cell_ids": cell_ids,
            "chromosome": chromosome,
            "start_bin": start,
            "end_bin": min(
                start + self.patch_size,
                int(self.metadata["n_bins"][chromosome]),
            ),
        }
        if self.teacher_root is not None:
            sample["bulk_patch"] = self._bulk_patch(chromosome, start)
        return sample
