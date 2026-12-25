"""Canonical analysis grid definition and CRS reprojection helpers.

All rasters in FloodLens AI are aligned to a single projected metric grid
(default: ~500 m in ``EPSG:32646`` for the Assam pilot) while preserving
appropriate resampling rules:
- Continuous variables (DEM): ``bilinear``
- Categorical / flood labels / quality masks: ``nearest`` (never interpolated!)
- Coarse rainfall (~10 km GPM): ``nearest`` (preserve coarse cell boundaries)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

RESAMPLING_METHODS: dict[str, Resampling] = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "average": Resampling.average,
    "mode": Resampling.mode,
}


@dataclass(frozen=True)
class ReferenceGrid:
    """Immutable specification of a target projected analysis grid."""

    crs: str
    resolution_m: float
    width: int
    height: int
    transform: Affine
    bounds: tuple[float, float, float, float]  # (left, bottom, right, top)

    def to_dict(self) -> dict[str, Any]:
        return {
            "crs": self.crs,
            "resolution_m": self.resolution_m,
            "width": self.width,
            "height": self.height,
            "transform": list(self.transform)[:6],
            "bounds": list(self.bounds),
        }

    def profile(self, dtype: str = "float32", nodata: float | int | None = np.nan, count: int = 1) -> dict[str, Any]:
        """Return a Rasterio GeoTIFF profile matching this grid."""
        return {
            "driver": "GTiff",
            "crs": self.crs,
            "transform": self.transform,
            "width": self.width,
            "height": self.height,
            "count": count,
            "dtype": dtype,
            "nodata": nodata,
            "compress": "deflate",
        }


def build_reference_grid(
    bbox_wgs84: list[float],
    target_crs: str = "EPSG:32646",
    resolution_m: float = 500.0,
) -> ReferenceGrid:
    """Build a metric ``ReferenceGrid`` covering ``bbox_wgs84`` snapped cleanly."""
    if resolution_m <= 0:
        raise ValueError(f"resolution_m must be positive, got {resolution_m}")
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    left, bottom, right, top = transform_bounds("EPSG:4326", target_crs, min_lon, min_lat, max_lon, max_lat)

    # Snap outward to exact multiples of resolution_m for reproducibility
    snapped_left = math.floor(left / resolution_m) * resolution_m
    snapped_bottom = math.floor(bottom / resolution_m) * resolution_m
    snapped_right = math.ceil(right / resolution_m) * resolution_m
    snapped_top = math.ceil(top / resolution_m) * resolution_m

    width = int(round((snapped_right - snapped_left) / resolution_m))
    height = int(round((snapped_top - snapped_bottom) / resolution_m))
    transform = from_origin(snapped_left, snapped_top, resolution_m, resolution_m)

    return ReferenceGrid(
        crs=target_crs,
        resolution_m=float(resolution_m),
        width=width,
        height=height,
        transform=transform,
        bounds=(snapped_left, snapped_bottom, snapped_right, snapped_top),
    )


def reproject_array_to_grid(
    src_array: np.ndarray,
    src_transform: Affine,
    src_crs: str | CRS,
    grid: ReferenceGrid,
    resampling: str = "nearest",
    src_nodata: float | int | None = None,
    dst_nodata: float | int | None = None,
    dst_dtype: str | np.dtype | None = None,
) -> np.ndarray:
    """Reproject a 2D NumPy array onto ``grid`` using the requested resampling rule."""
    if resampling not in RESAMPLING_METHODS:
        raise ValueError(f"Unsupported resampling '{resampling}'. Valid: {sorted(RESAMPLING_METHODS)}")

    out_dtype = np.dtype(dst_dtype) if dst_dtype is not None else src_array.dtype
    if dst_nodata is None:
        if np.issubdtype(out_dtype, np.floating):
            dst_nodata = np.nan
        else:
            dst_nodata = src_nodata if src_nodata is not None else 255

    dst = np.full((grid.height, grid.width), dst_nodata, dtype=out_dtype)
    reproject(
        source=src_array,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        dst_nodata=dst_nodata,
        resampling=RESAMPLING_METHODS[resampling],
    )
    return dst
