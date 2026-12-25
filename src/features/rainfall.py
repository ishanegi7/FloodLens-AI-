"""Causal antecedent rainfall feature engineering for NASA GPM IMERG V07.

Computes 24h, 48h, 72h accumulation windows and peak intensity strictly using
observations with ``timestamp <= observation_timestamp`` to prevent future
rainfall leakage.

If no real GPM IMERG NetCDF files are available locally (e.g., Earthdata
credentials not configured yet), returns clearly marked NaN arrays and
``available=False`` rather than fabricating synthetic rainfall values.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from src.data.preprocessing.reprojection import ReferenceGrid

RAINFALL_FEATURE_NAMES = (
    "rainfall_24h",
    "rainfall_48h",
    "rainfall_72h",
    "rainfall_max_intensity",
)

FEATURE_UNITS: dict[str, str] = {
    "rainfall_24h": "mm (GPM IMERG V07 24h causal accumulation; native ~0.1 deg)",
    "rainfall_48h": "mm (GPM IMERG V07 48h causal accumulation; native ~0.1 deg)",
    "rainfall_72h": "mm (GPM IMERG V07 72h causal accumulation; native ~0.1 deg)",
    "rainfall_max_intensity": "mm/day or mm/hr max causal intensity prior to observation",
}


def compute_causal_accumulations(
    timestamps: list[datetime],
    precip_stack: np.ndarray,
    observation_timestamp: datetime,
) -> dict[str, np.ndarray]:
    """Compute causal rainfall accumulation windows from a ``(T, H, W)`` stack.

    Strictly filters out any step with ``t > observation_timestamp`` so future
    precipitation can never leak into a prediction sample.

    Args:
        timestamps: Length-``T`` list of UTC observation timestamps matching axis 0.
        precip_stack: Precipitation amounts (mm per step) shaped ``(T, H, W)``.
        observation_timestamp: Cutoff UTC timestamp of the flood observation.

    Returns:
        Dictionary of 2D ``float32`` arrays for 24h, 48h, 72h, and max intensity.
    """
    if precip_stack.ndim != 3:
        raise ValueError(f"Expected precip_stack (T, H, W), got {precip_stack.shape}")
    if len(timestamps) != precip_stack.shape[0]:
        raise ValueError("timestamps length must match precip_stack axis 0")

    _, h, w = precip_stack.shape
    ts_arr = np.array(timestamps, dtype=object)
    causal_mask = np.array([t <= observation_timestamp for t in ts_arr], dtype=bool)
    if not causal_mask.any():
        return {name: np.full((h, w), np.nan, dtype=np.float32) for name in RAINFALL_FEATURE_NAMES}

    def _window_sum(hours: int) -> np.ndarray:
        cutoff_low = observation_timestamp - timedelta(hours=hours)
        win = np.array([(cutoff_low < t <= observation_timestamp) for t in ts_arr], dtype=bool)
        if not win.any():
            return np.full((h, w), np.nan, dtype=np.float32)
        return np.nansum(precip_stack[win], axis=0).astype(np.float32)

    max_int = np.nanmax(precip_stack[causal_mask], axis=0).astype(np.float32)
    return {
        "rainfall_24h": _window_sum(24),
        "rainfall_48h": _window_sum(48),
        "rainfall_72h": _window_sum(72),
        "rainfall_max_intensity": max_int,
    }


def load_gpm_features_or_empty(
    gpm_dir: str | Path,
    grid: ReferenceGrid,
    observation_timestamp: datetime,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load real GPM IMERG V07 ``.nc4`` files when present; else report unavailable."""
    folder = Path(gpm_dir)
    nc_files = sorted(folder.glob("*.nc4")) + sorted(folder.glob("*.nc")) if folder.exists() else []
    if not nc_files:
        empty = {
            name: np.full((grid.height, grid.width), np.nan, dtype=np.float32)
            for name in RAINFALL_FEATURE_NAMES
        }
        return empty, {
            "available": False,
            "reason": "No local GPM IMERG NetCDF files found (Earthdata credentials required for download).",
            "files_found": 0,
        }

    # Real GPM NetCDF loading path (activated once user downloads granules with Earthdata creds)
    import pandas as pd
    import xarray as xr
    from rasterio.transform import from_bounds
    from src.data.preprocessing.reprojection import reproject_array_to_grid

    timestamps: list[datetime] = []
    aligned_slices: list[np.ndarray] = []
    for path in nc_files:
        with xr.open_dataset(path, engine="h5netcdf") as ds:
            var_name = "precipitation" if "precipitation" in ds.data_vars else "precipitationCal"
            if var_name not in ds.data_vars:
                continue
            arr = ds[var_name].isel(time=0).transpose("lat", "lon").values.astype(np.float32)
            # Flip latitude to north-up for rasterio affine
            lats = ds["lat"].values
            lons = ds["lon"].values
            if lats[0] < lats[-1]:
                arr = arr[::-1, :]
            lon_min, lon_max = float(lons.min()), float(lons.max())
            lat_min, lat_max = float(lats.min()), float(lats.max())
            half_dx = (lon_max - lon_min) / max(len(lons) - 1, 1) / 2.0
            half_dy = (lat_max - lat_min) / max(len(lats) - 1, 1) / 2.0
            src_transform = from_bounds(
                lon_min - half_dx, lat_min - half_dy, lon_max + half_dx, lat_max + half_dy,
                arr.shape[1], arr.shape[0],
            )
            aligned = reproject_array_to_grid(
                src_array=arr,
                src_transform=src_transform,
                src_crs="EPSG:4326",
                grid=grid,
                resampling="nearest",  # Preserve ~10 km native GPM cell boundaries honestly
                src_nodata=None,
                dst_nodata=np.nan,
                dst_dtype="float32",
            )
            ts = pd.to_datetime(ds["time"].values[0], utc=True).to_pydatetime()
            timestamps.append(ts)
            aligned_slices.append(aligned)

    if not aligned_slices:
        empty = {
            name: np.full((grid.height, grid.width), np.nan, dtype=np.float32)
            for name in RAINFALL_FEATURE_NAMES
        }
        return empty, {"available": False, "reason": "Could not parse precipitation variable from NetCDF files.", "files_found": len(nc_files)}

    stack = np.stack(aligned_slices, axis=0)
    feats = compute_causal_accumulations(timestamps, stack, observation_timestamp)
    return feats, {
        "available": True,
        "files_used": len(aligned_slices),
        "resampling": "nearest (coarse ~0.1 deg native cells preserved)",
    }
