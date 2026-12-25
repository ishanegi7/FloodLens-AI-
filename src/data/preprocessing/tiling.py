"""Spatial block assignment and U-Net patch extraction utilities."""

from __future__ import annotations

from typing import Any

import numpy as np


def assign_spatial_blocks(
    height: int,
    width: int,
    n_rows: int = 2,
    n_cols: int = 4,
    region_id: str = "region",
) -> np.ndarray:
    """Assign deterministic macro spatial block IDs for spatial-holdout validation.

    Ensures spatially contiguous regions are grouped together so neighboring
    pixels never leak across train/validation/test splits.
    """
    if n_rows < 1 or n_cols < 1:
        raise ValueError("n_rows and n_cols must be >= 1")
    row_idx = np.arange(height)[:, None]
    col_idx = np.arange(width)[None, :]
    br = np.minimum((row_idx * n_rows) // height, n_rows - 1)
    bc = np.minimum((col_idx * n_cols) // width, n_cols - 1)

    blocks = np.empty((height, width), dtype=object)
    for r in range(n_rows):
        for c in range(n_cols):
            blocks[(br == r) & (bc == c)] = f"{region_id}_b{r}_{c}"
    return blocks


def extract_patches(
    features: np.ndarray,
    labels: np.ndarray,
    valid_mask: np.ndarray,
    patch_size: int = 64,
    stride: int = 32,
    min_valid_fraction: float = 0.25,
) -> list[dict[str, Any]]:
    """Extract overlapping ``(C, H, W)`` patches keeping masks/labels aligned.

    Args:
        features: Array shaped ``(C, H, W)``.
        labels: Binary array shaped ``(H, W)`` (0/1/nodata).
        valid_mask: Boolean mask shaped ``(H, W)``.
        patch_size: Square patch edge length in grid cells.
        stride: Step size between consecutive patches.
        min_valid_fraction: Skip patches with fewer valid labeled pixels.

    Returns:
        List of dictionaries holding ``row_start``, ``col_start``, ``x``, ``y``,
        ``mask``, and ``valid_fraction``.
    """
    if features.ndim != 3:
        raise ValueError(f"Expected features (C, H, W), got shape {features.shape}")
    _, h, w = features.shape
    if labels.shape != (h, w) or valid_mask.shape != (h, w):
        raise ValueError("labels and valid_mask spatial shapes must match features (H, W)")
    if patch_size > h or patch_size > w:
        raise ValueError(f"patch_size={patch_size} exceeds raster dimensions ({h}, {w})")

    patches: list[dict[str, Any]] = []
    row_starts = list(range(0, h - patch_size + 1, stride))
    col_starts = list(range(0, w - patch_size + 1, stride))
    if row_starts[-1] != h - patch_size:
        row_starts.append(h - patch_size)
    if col_starts[-1] != w - patch_size:
        col_starts.append(w - patch_size)

    for r in row_starts:
        for c in col_starts:
            pmask = valid_mask[r : r + patch_size, c : c + patch_size]
            vf = float(pmask.mean())
            if vf < min_valid_fraction:
                continue
            patches.append(
                {
                    "row_start": r,
                    "col_start": c,
                    "x": features[:, r : r + patch_size, c : c + patch_size],
                    "y": labels[r : r + patch_size, c : c + patch_size],
                    "mask": pmask,
                    "valid_fraction": round(vf, 4),
                }
            )
    return patches
