"""Terrain feature engineering from projected digital elevation models.

All derivative calculations assume ``elevation`` is aligned on a metric
projected grid (e.g. ``EPSG:32646`` at 500 m resolution) so horizontal units
match vertical meters.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import generic_filter, laplace, uniform_filter

FEATURE_UNITS: dict[str, str] = {
    "elevation": "meters (Copernicus DEM GLO-30 DSM above EGM2008 geoid)",
    "slope": "degrees",
    "local_relief": "meters (elevation minus local 5x5 minimum)",
    "relative_elevation": "meters (elevation minus local 5x5 mean)",
    "terrain_curvature": "1/meters (discrete Laplacian of elevation)",
}


def compute_terrain_features(
    elevation: np.ndarray,
    resolution_m: float,
    relief_window: int = 5,
) -> dict[str, np.ndarray]:
    """Derive terrain morphology features from a 2D elevation raster.

    Args:
        elevation: 2D float array in meters (NaN allowed for missing cells).
        resolution_m: Horizontal cell spacing in meters (> 0).
        relief_window: Odd kernel width for local relief/mean neighborhood.

    Returns:
        Dictionary mapping feature names to ``float32`` arrays matching
        ``elevation.shape``.
    """
    if elevation.ndim != 2:
        raise ValueError(f"Expected 2D elevation array, got shape {elevation.shape}")
    if resolution_m <= 0:
        raise ValueError(f"resolution_m must be positive, got {resolution_m}")
    if relief_window < 3 or relief_window % 2 == 0:
        raise ValueError("relief_window must be an odd integer >= 3")

    elev = elevation.astype(np.float64, copy=True)
    nan_mask = ~np.isfinite(elev)
    has_nans = bool(nan_mask.any())
    if has_nans:
        fill_val = float(np.nanmedian(elev)) if np.isfinite(elev).any() else 0.0
        work = np.where(nan_mask, fill_val, elev)
    else:
        work = elev

    # Finite-difference gradients in m/m
    dy, dx = np.gradient(work, resolution_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy)))

    # Local minimum relief: height above neighborhood floor (low => ponding risk)
    local_min = generic_filter(work, np.nanmin, size=relief_window, mode="nearest")
    local_relief = np.maximum(work - local_min, 0.0)

    # Relative elevation: height relative to local neighborhood average
    local_mean = uniform_filter(work, size=relief_window, mode="nearest")
    relative_elev = work - local_mean

    # Second-derivative Laplacian curvature (positive => concave / depression)
    curvature = laplace(work, mode="nearest") / (resolution_m ** 2)

    features = {
        "elevation": elev.astype(np.float32),
        "slope": slope_deg.astype(np.float32),
        "local_relief": local_relief.astype(np.float32),
        "relative_elevation": relative_elev.astype(np.float32),
        "terrain_curvature": curvature.astype(np.float32),
    }
    if has_nans:
        for arr in features.values():
            arr[nan_mask] = np.nan
    return features
