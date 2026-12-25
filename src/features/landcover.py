"""ESA WorldCover 10m fractional land-cover feature aggregation.

Maps official ESA WorldCover v200 class codes into interpretable, normalized
sub-cell fractions in ``[0, 1]`` on the ~500 m analysis grid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.preprocessing.raster_alignment import compute_fractional_class_coverage
from src.data.preprocessing.reprojection import ReferenceGrid

# ESA WorldCover v200 groupings
WORLDCOVER_GROUPS: dict[str, tuple[int, ...]] = {
    "builtup_fraction": (50,),
    "vegetation_fraction": (10, 20, 30, 40, 90, 95, 100),
    "cropland_fraction": (40,),
    "wetland_fraction": (90,),
    "water_fraction": (80,),
    "bare_land_fraction": (60,),
}

FEATURE_UNITS: dict[str, str] = {
    name: f"fraction [0, 1] of 10 m ESA WorldCover pixels in codes {list(codes)}"
    for name, codes in WORLDCOVER_GROUPS.items()
}


def compute_landcover_features(
    worldcover_path: str | Path,
    grid: ReferenceGrid,
) -> dict[str, np.ndarray]:
    """Compute exact fractional land-cover features from a 10 m WorldCover GeoTIFF."""
    fractions = compute_fractional_class_coverage(
        src_path=worldcover_path,
        grid=grid,
        class_groups=WORLDCOVER_GROUPS,
        nodata_value=0,
    )
    # Clip strictly to [0, 1] against floating-point edge rounding
    for name, arr in fractions.items():
        valid = np.isfinite(arr)
        arr[valid] = np.clip(arr[valid], 0.0, 1.0)
        fractions[name] = arr.astype(np.float32)
    return fractions
