from __future__ import annotations

import numpy as np
import torch
from .data import patch_starts
MAX_OFFSET = 50


def band_matrix(band: np.ndarray, start: int, patch_size: int) -> np.ndarray:
    matrix = np.zeros((patch_size, patch_size), dtype=np.float32)
    for offset in range(band.shape[1]):
        length = min(patch_size - offset, band.shape[0] - start - offset)
        if length <= 0:
            continue
        rows = np.arange(length)
        values = band[start : start + length, offset].astype(np.float32)
        matrix[rows, rows + offset] = values
        if offset:
            matrix[rows + offset, rows] = values
    return matrix

def infer_band(
    model,
    raw_band: np.ndarray,
    config: dict,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    patch_size = int(config["data"]["patch_size"])
    stride = int(config["data"]["stride"])
    starts = patch_starts(len(raw_band), patch_size, stride)
    sums = np.zeros((len(raw_band), MAX_OFFSET + 1), dtype=np.float32)
    weights = np.zeros_like(sums)
    taper = np.maximum(np.hanning(patch_size).astype(np.float32), 1e-3)
    for begin in range(0, len(starts), batch_size):
        current = starts[begin : begin + batch_size]
        matrices = np.stack(
            [band_matrix(raw_band, start, patch_size) for start in current]
        )
        inputs = np.stack(
            (np.log1p(matrices), (matrices > 0).astype(np.float32)), axis=1
        )
        with torch.inference_mode():
            prediction = model(torch.from_numpy(inputs).to(device))["prediction"]
            prediction = prediction[:, 0].float().cpu().numpy()
        for local, start in enumerate(current):
            for offset in range(1, MAX_OFFSET + 1):
                length = min(patch_size - offset, len(raw_band) - start - offset)
                if length <= 0:
                    continue
                weight = taper[:length] * taper[offset : offset + length]
                rows = slice(start, start + length)
                diagonal = np.diagonal(prediction[local], offset=offset)[:length]
                sums[rows, offset] += np.expm1(np.maximum(diagonal, 0.0)) * weight
                weights[rows, offset] += weight
    result = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
    observed = raw_band > 0
    result[observed] = raw_band[observed]
    return result
