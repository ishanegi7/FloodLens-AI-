"""Raster mosaicking, alignment, and GeoTIFF export utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.merge import merge

from src.data.preprocessing.reprojection import ReferenceGrid, reproject_array_to_grid


def read_and_align_raster(
    path: str | Path,
    grid: ReferenceGrid,
    resampling: str = "nearest",
    dst_nodata: float | int | None = None,
    dst_dtype: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Open a single-band GeoTIFF and align it onto ``grid``."""
    raster_path = Path(path)
    with rasterio.open(raster_path) as src:
        arr = src.read(1)
        aligned = reproject_array_to_grid(
            src_array=arr,
            src_transform=src.transform,
            src_crs=src.crs,
            grid=grid,
            resampling=resampling,
            src_nodata=src.nodata,
            dst_nodata=dst_nodata,
            dst_dtype=dst_dtype,
        )
        meta = {
            "source_path": str(raster_path),
            "source_crs": str(src.crs),
            "source_nodata": src.nodata,
            "resampling": resampling,
            "dtype": str(aligned.dtype),
        }
    return aligned, meta


def mosaic_and_align_dem(
    tile_paths: list[str | Path],
    grid: ReferenceGrid,
    resampling: str = "bilinear",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mosaic multiple DEM GeoTIFF tiles and align onto ``grid`` as float32."""
    if not tile_paths:
        raise ValueError("No DEM tile paths provided.")

    datasets = [rasterio.open(Path(p)) for p in tile_paths]
    try:
        mosaic_arr, mosaic_transform = merge(datasets, nodata=np.nan)
        src_crs = datasets[0].crs
    finally:
        for ds in datasets:
            ds.close()

    dem_2d = mosaic_arr[0].astype(np.float32)
    aligned = reproject_array_to_grid(
        src_array=dem_2d,
        src_transform=mosaic_transform,
        src_crs=src_crs,
        grid=grid,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        dst_dtype="float32",
    )
    meta = {
        "source_tiles": [str(p) for p in tile_paths],
        "source_crs": str(src_crs),
        "resampling": resampling,
        "units": "meters",
        "surface_type": "DSM (Copernicus GLO-30)",
    }
    return aligned, meta


def save_aligned_geotiff(
    array: np.ndarray,
    grid: ReferenceGrid,
    dest_path: str | Path,
    nodata: float | int | None = None,
    description: str | None = None,
) -> Path:
    """Write a 2D array aligned to ``grid`` as a deflated GeoTIFF."""
    out = Path(dest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if array.shape != (grid.height, grid.width):
        raise ValueError(
            f"Array shape {array.shape} does not match ReferenceGrid ({grid.height}, {grid.width})"
        )
    if nodata is None:
        nodata = np.nan if np.issubdtype(array.dtype, np.floating) else 255

    profile = grid.profile(dtype=str(array.dtype), nodata=nodata, count=1)
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(array, 1)
        if description:
            dst.set_band_description(1, description)
    return out


def compute_fractional_class_coverage(
    src_path: str | Path,
    grid: ReferenceGrid,
    class_groups: dict[str, tuple[int, ...]],
    nodata_value: int = 0,
) -> dict[str, np.ndarray]:
    """Aggregate fine-resolution categorical raster (e.g. 10 m WorldCover) to exact cell fractions.

    Instead of naive nearest-neighbor downsampling, counts all valid fine pixels
    falling inside each coarse ``grid`` cell using the exact inverse affine
    mapping so e.g. ``builtup_fraction`` reflects true sub-cell area share.
    """
    from pyproj import Transformer

    with rasterio.open(src_path) as src:
        wc = src.read(1)
        rows, cols = np.indices(wc.shape)
        # Pixel centers in source CRS
        xs = src.transform.c + (cols + 0.5) * src.transform.a + (rows + 0.5) * src.transform.b
        ys = src.transform.f + (cols + 0.5) * src.transform.d + (rows + 0.5) * src.transform.e

        transformer = Transformer.from_crs(src.crs, grid.crs, always_xy=True)
        ux, uy = transformer.transform(xs, ys)

    # Map projected coordinates to target grid indices
    dst_col = np.floor((ux - grid.bounds[0]) / grid.resolution_m).astype(np.int64)
    dst_row = np.floor((grid.bounds[3] - uy) / grid.resolution_m).astype(np.int64)

    in_bounds = (
        (dst_row >= 0)
        & (dst_row < grid.height)
        & (dst_col >= 0)
        & (dst_col < grid.width)
        & (wc != nodata_value)
    )
    flat_idx = dst_row[in_bounds] * grid.width + dst_col[in_bounds]
    valid_cls = wc[in_bounds]
    n_cells = grid.height * grid.width

    total_counts = np.bincount(flat_idx, minlength=n_cells).astype(np.float64)
    fractions: dict[str, np.ndarray] = {}
    for group_name, codes in class_groups.items():
        match = np.isin(valid_cls, codes)
        matched_counts = np.bincount(flat_idx[match], minlength=n_cells).astype(np.float64)
        frac = np.full(n_cells, np.nan, dtype=np.float32)
        has_obs = total_counts > 0
        frac[has_obs] = (matched_counts[has_obs] / total_counts[has_obs]).astype(np.float32)
        fractions[group_name] = frac.reshape(grid.height, grid.width)

    return fractions
