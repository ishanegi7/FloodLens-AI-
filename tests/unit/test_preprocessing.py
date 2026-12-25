"""Unit tests for Phase 2 preprocessing and feature engineering modules."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
from rasterio.transform import from_origin

from src.data.preprocessing.masking import build_valid_label_mask
from src.data.preprocessing.reprojection import build_reference_grid, reproject_array_to_grid
from src.data.preprocessing.tiling import assign_spatial_blocks, extract_patches
from src.features.rainfall import compute_causal_accumulations
from src.features.terrain import compute_terrain_features


def test_build_reference_grid_snaps_to_metric_resolution() -> None:
    grid = build_reference_grid([91.5, 26.05, 92.4, 26.45], target_crs="EPSG:32646", resolution_m=500.0)
    assert grid.crs == "EPSG:32646"
    assert grid.width > 100 and grid.height > 50
    assert (grid.bounds[2] - grid.bounds[0]) == pytest.approx(grid.width * 500.0)
    assert (grid.bounds[3] - grid.bounds[1]) == pytest.approx(grid.height * 500.0)


def test_nearest_reprojection_preserves_binary_flood_labels() -> None:
    grid = build_reference_grid([91.5, 26.05, 91.7, 26.25], target_crs="EPSG:32646", resolution_m=1000.0)
    src = np.zeros((40, 40), dtype=np.uint8)
    src[10:25, 10:25] = 1
    src[0:5, :] = 255
    aligned = reproject_array_to_grid(
        src_array=src,
        src_transform=from_origin(91.5, 26.25, 0.005, 0.005),
        src_crs="EPSG:4326",
        grid=grid,
        resampling="nearest",
        src_nodata=255,
        dst_nodata=255,
        dst_dtype="uint8",
    )
    assert set(np.unique(aligned).tolist()).issubset({0, 1, 255})


def test_masking_never_converts_excluded_or_water_pixels_to_zero() -> None:
    flood = np.array([[0, 1, 0], [1, 255, 0]], dtype=np.uint8)
    excl = np.array([[0, 0, 1], [0, 0, 0]], dtype=np.uint8)
    water_frac = np.array([[0.0, 0.1, 0.0], [0.9, 0.0, 0.2]], dtype=np.float32)

    clean, valid, summary = build_valid_label_mask(
        flood_extent=flood,
        exclusion_mask=excl,
        permanent_water_fraction=water_frac,
        max_permanent_water_fraction=0.5,
    )
    # Invalid cells (excl=1, nodata=255, water_frac>0.5) MUST stay 255
    assert clean[0, 2] == 255 and not valid[0, 2]
    assert clean[1, 1] == 255 and not valid[1, 1]
    assert clean[1, 0] == 255 and not valid[1, 0]
    # Valid cells remain intact
    assert summary["valid_labeled_cells"] == 3
    assert summary["flooded_cells"] == 1
    assert summary["non_flooded_cells"] == 2


def test_terrain_features_slope_on_tilted_plane() -> None:
    # Linear ramp rising 50 m per 500 m cell -> slope = arctan(0.1) ~= 5.71 deg
    y, x = np.indices((12, 12))
    elev = (x * 50.0).astype(np.float32)
    feats = compute_terrain_features(elev, resolution_m=500.0, relief_window=3)
    expected_slope = float(np.degrees(np.arctan(0.1)))
    assert feats["slope"][6, 6] == pytest.approx(expected_slope, rel=1e-3)
    assert feats["local_relief"].min() >= 0.0
    assert np.isfinite(feats["terrain_curvature"]).all()


def test_causal_rainfall_strictly_excludes_future_observations() -> None:
    t0 = datetime(2022, 6, 30, 12, 0, tzinfo=timezone.utc)
    timestamps = [
        datetime(2022, 6, 28, 12, 0, tzinfo=timezone.utc),  # -48h (in 48h & 72h? strictly > -48h => in 72h)
        datetime(2022, 6, 29, 18, 0, tzinfo=timezone.utc),  # -18h (in 24h, 48h, 72h)
        datetime(2022, 6, 30, 6, 0, tzinfo=timezone.utc),   # -6h  (in 24h, 48h, 72h)
        datetime(2022, 7, 1, 6, 0, tzinfo=timezone.utc),    # +18h (FUTURE -> MUST be excluded!)
    ]
    stack = np.array([[[10.0]], [[20.0]], [[30.0]], [[999.0]]], dtype=np.float32)
    res = compute_causal_accumulations(timestamps, stack, observation_timestamp=t0)
    assert res["rainfall_24h"][0, 0] == pytest.approx(50.0)
    assert res["rainfall_72h"][0, 0] == pytest.approx(60.0)
    assert res["rainfall_max_intensity"][0, 0] == pytest.approx(30.0)  # 999.0 MUST NOT leak!


def test_spatial_blocks_and_patch_extraction() -> None:
    blocks = assign_spatial_blocks(10, 20, n_rows=2, n_cols=4, region_id="assam")
    assert len(np.unique(blocks)) == 8
    x = np.ones((3, 80, 100), dtype=np.float32)
    y = np.zeros((80, 100), dtype=np.uint8)
    mask = np.ones((80, 100), dtype=bool)
    patches = extract_patches(x, y, mask, patch_size=64, stride=32, min_valid_fraction=0.5)
    assert len(patches) >= 2
    assert patches[0]["x"].shape == (3, 64, 64)
    assert patches[0]["y"].shape == (64, 64)


def test_binary_mask_reprojection_preserves_excluded_ones() -> None:
    """Regression test: dst_nodata must be 255, never 1, for binary exclusion masks."""
    grid = build_reference_grid([91.5, 26.05, 91.7, 26.25], target_crs="EPSG:32646", resolution_m=1000.0)
    excl = np.zeros((40, 40), dtype=np.uint8)
    excl[5:35, 5:35] = 1
    aligned = reproject_array_to_grid(
        src_array=excl,
        src_transform=from_origin(91.5, 26.25, 0.005, 0.005),
        src_crs="EPSG:4326",
        grid=grid,
        resampling="nearest",
        src_nodata=255,
        dst_nodata=255,
        dst_dtype="uint8",
    )
    assert (aligned == 1).sum() > 0
    assert (aligned == 0).sum() > 0

