"""Flood label quality masking rules for Copernicus GFM.

Strictly separates:
- **Valid flooded** (``flood_label=1, label_valid=True``)
- **Valid non-flooded** (``flood_label=0, label_valid=True``)
- **Invalid / masked** (``label_valid=False``) — nodata, SAR exclusion mask
  (dense urban / layover / shadow), or permanent baseline water bodies.

Invalid observations are NEVER converted to non-flooded (``0``) labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def build_valid_label_mask(
    flood_extent: np.ndarray,
    exclusion_mask: np.ndarray | None = None,
    reference_water_mask: np.ndarray | None = None,
    permanent_water_fraction: np.ndarray | None = None,
    nodata_value: int = 255,
    max_permanent_water_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute binary ``flood_label`` and boolean ``label_valid`` masks.

    Args:
        flood_extent: Aligned GFM ``ensemble_flood_extent`` array (0, 1, or nodata).
        exclusion_mask: Optional aligned GFM ``exclusion_mask`` (1 = excluded/unreliable).
        reference_water_mask: Optional aligned GFM ``reference_water_mask`` (1 = permanent water).
        permanent_water_fraction: Optional WorldCover class-80 water fraction fallback
            used when GFM ``reference_water_mask`` is unavailable.
        nodata_value: Sentinel value for missing pixels (default 255).
        max_permanent_water_fraction: Threshold above which a cell is masked as
            permanent water when using the WorldCover fallback.

    Returns:
        ``(clean_label, label_valid, summary)`` where ``clean_label`` stores
        ``0``/``1`` for valid cells and ``255`` for invalid cells.
    """
    valid = (flood_extent == 0) | (flood_extent == 1)
    if nodata_value is not None:
        valid &= flood_extent != nodata_value

    n_total = int(flood_extent.size)
    n_obs_valid = int(valid.sum())

    n_excluded_by_sar = 0
    if exclusion_mask is not None:
        sar_ok = exclusion_mask == 0
        n_excluded_by_sar = int((valid & ~sar_ok).sum())
        valid &= sar_ok

    n_excluded_by_water = 0
    water_source = "none"
    if reference_water_mask is not None:
        non_perm = reference_water_mask == 0
        n_excluded_by_water = int((valid & ~non_perm).sum())
        valid &= non_perm
        water_source = "gfm_reference_water_mask"
    elif permanent_water_fraction is not None:
        non_perm = np.isfinite(permanent_water_fraction) & (
            permanent_water_fraction <= max_permanent_water_fraction
        )
        n_excluded_by_water = int((valid & ~non_perm).sum())
        valid &= non_perm
        water_source = f"esa_worldcover_water_fraction<={max_permanent_water_fraction}"

    clean_label = np.full(flood_extent.shape, nodata_value, dtype=np.uint8)
    clean_label[valid] = flood_extent[valid].astype(np.uint8)

    n_valid_final = int(valid.sum())
    n_flooded = int((clean_label[valid] == 1).sum())
    n_nonflooded = int((clean_label[valid] == 0).sum())

    summary = {
        "total_cells": n_total,
        "raw_observed_cells": n_obs_valid,
        "masked_by_sar_exclusion": n_excluded_by_sar,
        "masked_by_permanent_water": n_excluded_by_water,
        "permanent_water_mask_source": water_source,
        "valid_labeled_cells": n_valid_final,
        "valid_fraction": round(n_valid_final / n_total, 4) if n_total else 0.0,
        "flooded_cells": n_flooded,
        "non_flooded_cells": n_nonflooded,
        "positive_rate_on_valid": round(n_flooded / n_valid_final, 4) if n_valid_final else 0.0,
    }
    return clean_label, valid, summary
