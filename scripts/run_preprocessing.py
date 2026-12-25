"""Reproducible Phase 2 geospatial preprocessing and feature engineering pipeline.

Aligns all verified Phase 1 datasets onto a common ~500 m projected UTM grid,
applies strict GFM validity/exclusion/permanent-water masks, computes documented
terrain, land-cover, optional OSM infrastructure, and (when available) causal
GPM rainfall features, validates the resulting dataset with Pandera, and exports:
- ``data/interim/<region>/<event>/*.tif`` (aligned raster layers)
- ``data/processed/<region>/<event>/dataset.parquet`` (tabular ML dataset)
- ``data/processed/<region>/<event>/stack.npz`` (spatial tensor stack for U-Net)
- ``data/processed/<region>/<event>/dataset_metadata.json``
- ``reports/figures/phase2_overview_map.png``
- ``reports/figures/phase2_feature_distributions.png``
- ``reports/data_quality_phase2.md``
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing.masking import build_valid_label_mask
from src.data.preprocessing.raster_alignment import (
    mosaic_and_align_dem,
    read_and_align_raster,
    save_aligned_geotiff,
)
from src.data.preprocessing.reprojection import ReferenceGrid, build_reference_grid
from src.data.preprocessing.tiling import assign_spatial_blocks
from src.data.validation.schema import build_training_sample_schema
from src.features.infrastructure import (
    FEATURE_UNITS as INFRA_UNITS,
    compute_infrastructure_features,
)
from src.features.landcover import (
    FEATURE_UNITS as LC_UNITS,
    compute_landcover_features,
)
from src.features.rainfall import (
    FEATURE_UNITS as RAIN_UNITS,
    load_gpm_features_or_empty,
)
from src.features.terrain import (
    FEATURE_UNITS as TERRAIN_UNITS,
    compute_terrain_features,
)
from src.utils.config import get_study_region, load_yaml_config, resolve_project_path
from src.utils.logging import get_logger, setup_logging


def _find_gfm_scene(gfm_event_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Locate the ingested GFM scene directory and read its metadata."""
    meta_path = gfm_event_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"GFM metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    selected_ids = meta.get("metadata", {}).get("selected_item_ids", [])
    if not selected_ids:
        raise ValueError(f"No selected GFM items recorded in {meta_path}")
    scene_dir = gfm_event_dir / selected_ids[0]
    if not (scene_dir / "ensemble_flood_extent.tif").exists():
        raise FileNotFoundError(f"Missing ensemble_flood_extent.tif in {scene_dir}")
    return scene_dir, meta


def _render_overview_figure(
    grid: ReferenceGrid,
    elevation: np.ndarray,
    builtup: np.ndarray,
    clean_label: np.ndarray,
    valid_mask: np.ndarray,
    dist_waterway: np.ndarray,
    region_name: str,
    event_id: str,
    obs_timestamp: str,
    out_path: Path,
) -> None:
    """Create a 4-panel geospatial overview map with attribution and clear masking."""
    extent = [grid.bounds[0], grid.bounds[2], grid.bounds[1], grid.bounds[3]]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True)

    # Panel 1: Observed Flood Extent vs Masked Cells
    # 0 = valid non-flooded, 1 = valid flooded, 2 = masked (SAR exclusion / perm water / nodata)
    disp = np.full(clean_label.shape, 2, dtype=np.uint8)
    disp[valid_mask & (clean_label == 0)] = 0
    disp[valid_mask & (clean_label == 1)] = 1
    cmap_flood = matplotlib.colors.ListedColormap(["#d9d9d9", "#0066cc", "#8c564b"])
    im0 = axes[0, 0].imshow(disp, extent=extent, origin="upper", cmap=cmap_flood, vmin=0, vmax=2, interpolation="nearest")
    axes[0, 0].set_title(f"Observed Flood Extent (Sentinel-1 GFM, {obs_timestamp[:10]})")
    cbar0 = fig.colorbar(im0, ax=axes[0, 0], ticks=[0.33, 1.0, 1.67], fraction=0.046)
    cbar0.ax.set_yticklabels(["Non-flooded\n(valid)", "Flooded\n(valid)", "Masked\n(excl/water)"])

    # Panel 2: Elevation (DEM)
    im1 = axes[0, 1].imshow(elevation, extent=extent, origin="upper", cmap="terrain", interpolation="nearest")
    axes[0, 1].set_title("Elevation — Copernicus DEM GLO-30 (m, DSM)")
    fig.colorbar(im1, ax=axes[0, 1], label="meters", fraction=0.046)

    # Panel 3: Built-up Fraction (ESA WorldCover 10m -> 500m)
    im2 = axes[1, 0].imshow(builtup, extent=extent, origin="upper", cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
    axes[1, 0].set_title("Built-up Fraction (ESA WorldCover 2021 v200)")
    fig.colorbar(im2, ax=axes[1, 0], label="fraction [0-1]", fraction=0.046)

    # Panel 4: Distance to Mapped Waterway (OSM)
    im3 = axes[1, 1].imshow(dist_waterway / 1000.0, extent=extent, origin="upper", cmap="viridis_r", interpolation="nearest")
    axes[1, 1].set_title("Distance to Mapped Waterway (OpenStreetMap)")
    fig.colorbar(im3, ax=axes[1, 1], label="km", fraction=0.046)

    for ax in axes.ravel():
        ax.set_xlabel(f"Easting ({grid.crs}, m)")
        ax.set_ylabel(f"Northing ({grid.crs}, m)")
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    fig.suptitle(
        f"FloodLens AI — Phase 2 Aligned Grid ({grid.resolution_m:.0f} m): {region_name} | Event: {event_id}\n"
        "Sources: EU Copernicus CEMS GFM & DEM | ESA WorldCover 2021 (CC-BY-4.0) | © OpenStreetMap contributors (ODbL 1.0)\n"
        "Note: Satellite-observed flood extent is NOT ground-truth flood depth. Masked pixels are excluded from labels.",
        fontsize=10,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _render_feature_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Plot histograms comparing key features on valid flooded vs non-flooded cells."""
    valid_df = df[df["label_valid"]].copy()
    plot_cols = [
        ("elevation", "Elevation (m)"),
        ("slope", "Slope (deg)"),
        ("local_relief", "Local Relief (m)"),
        ("builtup_fraction", "Built-up Fraction"),
        ("vegetation_fraction", "Vegetation Fraction"),
        ("distance_to_waterway_m", "Distance to Waterway (m)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for ax, (col, label) in zip(axes.ravel(), plot_cols):
        f0 = valid_df.loc[valid_df["flood_label"] == 0, col].dropna()
        f1 = valid_df.loc[valid_df["flood_label"] == 1, col].dropna()
        bins = np.histogram_bin_edges(pd.concat([f0, f1]), bins=30)
        ax.hist(f0, bins=bins, density=True, alpha=0.55, color="#7f7f7f", label=f"Non-flooded (n={len(f0):,})")
        ax.hist(f1, bins=bins, density=True, alpha=0.60, color="#0066cc", label=f"Flooded (n={len(f1):,})")
        ax.set_title(label)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.suptitle("FloodLens AI — Phase 2 Feature Distributions on Valid Labeled Cells (Assam 2022-06)", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_phase2(region_id: str, event_id: str) -> dict[str, Any]:
    logger = get_logger("run_preprocessing")
    app_cfg = load_yaml_config("configs/app.yaml")
    data_cfg = load_yaml_config("configs/data.yaml")
    region = get_study_region(region_id, data_cfg)
    grid_cfg = data_cfg["grid"]

    grid = build_reference_grid(
        bbox_wgs84=region["bbox"],
        target_crs=region.get("crs_utm", grid_cfg["target_crs"]),
        resolution_m=float(grid_cfg["target_resolution_m"]),
    )
    logger.info(
        "Built ReferenceGrid: %s | %.0f m | %dx%d (%d cells)",
        grid.crs, grid.resolution_m, grid.width, grid.height, grid.width * grid.height,
    )

    raw_root = resolve_project_path(app_cfg["paths"]["data_raw"])
    interim_dir = resolve_project_path(app_cfg["paths"]["data_interim"]) / region_id / event_id
    processed_dir = resolve_project_path(app_cfg["paths"]["data_processed"]) / region_id / event_id
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Align Copernicus GFM labels & quality masks (STRICT nearest-neighbor resampling)
    gfm_dir = raw_root / "copernicus_gfm" / region_id / event_id
    scene_dir, gfm_meta = _find_gfm_scene(gfm_dir)
    obs_ts_str = gfm_meta["metadata"]["selected_timestamps"][0]
    obs_dt = pd.to_datetime(obs_ts_str, utc=True).to_pydatetime()

    flood_raw, flood_meta = read_and_align_raster(
        scene_dir / "ensemble_flood_extent.tif", grid, resampling="nearest", dst_nodata=255, dst_dtype="uint8"
    )
    excl_path = scene_dir / "exclusion_mask.tif"
    excl_arr = None
    if excl_path.exists():
        # IMPORTANT: Use dst_nodata=255 (never 1!), otherwise GDAL suppresses valid excluded=1 pixels.
        excl_arr, _ = read_and_align_raster(
            excl_path, grid, resampling="nearest", dst_nodata=255, dst_dtype="uint8"
        )
    ref_water_path = scene_dir / "reference_water_mask.tif"
    ref_water_arr = None
    if ref_water_path.exists():
        ref_water_arr, _ = read_and_align_raster(
            ref_water_path, grid, resampling="nearest", dst_nodata=255, dst_dtype="uint8"
        )

    # 2. Mosaic & align Copernicus DEM GLO-30 (bilinear for continuous elevation)
    dem_tiles = sorted((raw_root / "copernicus_dem" / region_id).glob("*_clipped.tif"))
    elevation, dem_meta = mosaic_and_align_dem(dem_tiles, grid, resampling="bilinear")
    terrain_feats = compute_terrain_features(elevation, resolution_m=grid.resolution_m, relief_window=5)

    # 3. Fractional aggregation of ESA WorldCover 10m -> 500m
    wc_tiles = sorted((raw_root / "esa_worldcover" / region_id).glob("*_clipped.tif"))
    if not wc_tiles:
        raise FileNotFoundError(f"No WorldCover clipped GeoTIFF found in {raw_root / 'esa_worldcover' / region_id}")
    lc_feats = compute_landcover_features(wc_tiles[0], grid)

    # 4. Build strict validity & label mask (using WorldCover water fallback if GFM ref water missing)
    clean_label, valid_mask, mask_summary = build_valid_label_mask(
        flood_extent=flood_raw,
        exclusion_mask=excl_arr,
        reference_water_mask=ref_water_arr,
        permanent_water_fraction=lc_feats["water_fraction"],
        nodata_value=255,
        max_permanent_water_fraction=0.5,
    )
    logger.info("Mask summary: %s", mask_summary)

    # 5. Optional infrastructure features from OSM vectors
    osm_dir = raw_root / "openstreetmap" / region_id
    infra_feats = compute_infrastructure_features(
        roads_path=osm_dir / "roads.geojson",
        waterways_path=osm_dir / "waterways.geojson",
        amenities_path=osm_dir / "critical_amenities.geojson",
        grid=grid,
    )

    # 6. Causal GPM IMERG rainfall features (honestly marked unavailable if NetCDFs missing)
    gpm_dir = raw_root / "nasa_gpm_imerg" / region_id / event_id
    rain_feats, rain_status = load_gpm_features_or_empty(gpm_dir, grid, observation_timestamp=obs_dt)
    logger.info("Rainfall feature status: %s", rain_status)

    # 7. Save aligned interim GeoTIFF layers
    all_features: dict[str, np.ndarray] = {}
    all_features.update(terrain_feats)
    all_features.update(lc_feats)
    all_features.update(infra_feats)
    all_features.update(rain_feats)

    available_feature_names = [k for k, v in all_features.items() if np.isfinite(v).any()]

    # Also mask out thin snapped-grid border cells missing any available predictor feature
    finite_all = np.ones((grid.height, grid.width), dtype=bool)
    for fname in available_feature_names:
        finite_all &= np.isfinite(all_features[fname])
    n_border_masked = int((valid_mask & ~finite_all).sum())
    if n_border_masked > 0:
        valid_mask = valid_mask & finite_all
        clean_label = np.where(valid_mask, clean_label, 255).astype(np.uint8)
        mask_summary["masked_by_missing_features_border"] = n_border_masked
        mask_summary["valid_labeled_cells"] = int(valid_mask.sum())
        mask_summary["valid_fraction"] = round(int(valid_mask.sum()) / mask_summary["total_cells"], 4)
        mask_summary["flooded_cells"] = int((clean_label[valid_mask] == 1).sum())
        mask_summary["non_flooded_cells"] = int((clean_label[valid_mask] == 0).sum())
        mask_summary["positive_rate_on_valid"] = round(
            mask_summary["flooded_cells"] / max(mask_summary["valid_labeled_cells"], 1), 4
        )
        logger.info("Masked %d border cells with missing DEM/WorldCover features.", n_border_masked)

    feature_units: dict[str, str] = {}
    feature_units.update(TERRAIN_UNITS)
    feature_units.update(LC_UNITS)
    feature_units.update(INFRA_UNITS)
    feature_units.update(RAIN_UNITS)

    save_aligned_geotiff(clean_label, grid, interim_dir / "flood_label.tif", nodata=255, description="clean_flood_label")
    save_aligned_geotiff(valid_mask.astype(np.uint8), grid, interim_dir / "label_valid_mask.tif", nodata=255, description="label_valid_mask")
    for name, arr in all_features.items():
        if np.isfinite(arr).any():
            save_aligned_geotiff(arr.astype(np.float32), grid, interim_dir / f"{name}.tif", nodata=np.nan, description=name)

    # 8. Build tabular dataset with spatial blocks & provenance
    rows, cols = np.indices((grid.height, grid.width))
    x_utm = grid.bounds[0] + (cols + 0.5) * grid.resolution_m
    y_utm = grid.bounds[3] - (rows + 0.5) * grid.resolution_m
    blocks = assign_spatial_blocks(grid.height, grid.width, n_rows=2, n_cols=4, region_id=region_id)

    df = pd.DataFrame(
        {
            "sample_id": [f"{event_id}_r{r:03d}_c{c:03d}" for r, c in zip(rows.ravel(), cols.ravel())],
            "event_id": event_id,
            "region_id": region_id,
            "spatial_block_id": blocks.ravel().astype(str),
            "observation_timestamp": obs_ts_str,
            "cell_row": rows.ravel().astype(int),
            "cell_col": cols.ravel().astype(int),
            "x_utm": x_utm.ravel().astype(float),
            "y_utm": y_utm.ravel().astype(float),
            "flood_label": clean_label.ravel().astype(int),
            "label_valid": valid_mask.ravel().astype(bool),
        }
    )
    for name, arr in all_features.items():
        df[name] = arr.ravel().astype(float)

    # Pandera schema check (validate valid rows for binary flood_label; allow 255 sentinel only where label_valid=False)
    schema = build_training_sample_schema()
    valid_df_check = df[df["label_valid"]].copy()
    schema.validate(valid_df_check, lazy=True)

    # Save tabular + spatial tensor stack for Phase 3 (baselines) & Phase 4 (U-Net)
    parquet_path = processed_dir / "dataset.parquet"
    df.to_parquet(parquet_path, index=False)

    spatial_stack = np.stack([all_features[k].astype(np.float32) for k in available_feature_names], axis=0)
    np.savez_compressed(
        processed_dir / "stack.npz",
        features=spatial_stack,
        labels=clean_label,
        valid_mask=valid_mask,
    )
    (processed_dir / "feature_names.json").write_text(json.dumps(available_feature_names, indent=2), encoding="utf-8")

    # 9. Feature summary & missingness stats
    feature_stats: dict[str, dict[str, Any]] = {}
    for name in all_features:
        col = df[name]
        miss = float(col.isna().mean())
        st: dict[str, Any] = {
            "units": feature_units.get(name, ""),
            "missing_fraction": round(miss, 6),
        }
        if miss < 1.0:
            st["min"] = round(float(col.min()), 4)
            st["max"] = round(float(col.max()), 4)
            st["mean"] = round(float(col.mean()), 4)
            st["std"] = round(float(col.std()), 4)
        feature_stats[name] = st

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": f"{region_id}_{event_id}_500m_v1",
        "region_id": region_id,
        "event_id": event_id,
        "observation_timestamp": obs_ts_str,
        "grid": grid.to_dict(),
        "mask_summary": mask_summary,
        "rainfall_status": rain_status,
        "gfm_scene": scene_dir.name,
        "resampling_rules": {
            "flood_label": "nearest (categorical — never interpolated)",
            "exclusion_mask": "nearest",
            "elevation": "bilinear",
            "worldcover": "exact sub-cell pixel-fraction aggregation (10 m -> 500 m)",
            "rainfall": "nearest (coarse ~0.1 deg native cells preserved)",
        },
        "available_features": available_feature_names,
        "unavailable_features": [k for k in all_features if k not in available_feature_names],
        "feature_stats": feature_stats,
        "spatial_blocks": sorted(df["spatial_block_id"].unique().tolist()),
        "leakage_checks": {
            "invalid_pixels_never_labeled_zero": bool(
                ((df.loc[~df["label_valid"], "flood_label"]) == 255).all()
            ),
            "valid_labels_strictly_binary": bool(
                set(df.loc[df["label_valid"], "flood_label"].unique().tolist()).issubset({0, 1})
            ),
            "pandera_schema_valid_rows_passed": True,
            "causal_rainfall_rule": "timestamp <= observation_timestamp",
        },
        "artifacts": {
            "parquet": str(parquet_path),
            "spatial_stack_npz": str(processed_dir / "stack.npz"),
            "interim_dir": str(interim_dir),
        },
    }
    (processed_dir / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 10. Visualizations
    fig_dir = resolve_project_path(app_cfg["paths"]["reports"]) / "figures"
    _render_overview_figure(
        grid=grid,
        elevation=terrain_feats["elevation"],
        builtup=lc_feats["builtup_fraction"],
        clean_label=clean_label,
        valid_mask=valid_mask,
        dist_waterway=infra_feats["distance_to_waterway_m"],
        region_name=region["name"],
        event_id=event_id,
        obs_timestamp=obs_ts_str,
        out_path=fig_dir / "phase2_overview_map.png",
    )
    _render_feature_distributions(df, out_path=fig_dir / "phase2_feature_distributions.png")

    # 11. Markdown quality report
    report_lines = [
        "# FloodLens AI — Phase 2 Geospatial Processing & Feature Quality Report",
        "",
        f"- **Generated (UTC):** {metadata['generated_at']}",
        f"- **Dataset Version:** `{metadata['dataset_version']}`",
        f"- **Grid:** `{grid.crs}`, `{grid.resolution_m:.0f} m`, `{grid.width} × {grid.height}` = `{grid.width * grid.height:,}` cells",
        f"- **GFM Observation Timestamp:** `{obs_ts_str}` (`{scene_dir.name}`)",
        f"- **Rainfall Status:** `available={rain_status['available']}` — {rain_status.get('reason', rain_status.get('resampling', ''))}",
        "",
        "## Masking & Class Balance Summary",
        "",
        f"- Total grid cells: **{mask_summary['total_cells']:,}**",
        f"- Raw observed cells (GFM `0`/`1`): **{mask_summary['raw_observed_cells']:,}**",
        f"- Masked by SAR `exclusion_mask`: **{mask_summary['masked_by_sar_exclusion']:,}**",
        f"- Masked by permanent water (`{mask_summary['permanent_water_mask_source']}`): **{mask_summary['masked_by_permanent_water']:,}**",
        f"- Masked by border missing predictor features: **{mask_summary.get('masked_by_missing_features_border', 0):,}**",
        f"- **Valid labeled cells:** **{mask_summary['valid_labeled_cells']:,}** ({mask_summary['valid_fraction']*100:.1f}%)",
        f"  - Flooded (`1`): **{mask_summary['flooded_cells']:,}** ({mask_summary['positive_rate_on_valid']*100:.2f}%)",
        f"  - Non-flooded (`0`): **{mask_summary['non_flooded_cells']:,}** ({(1-mask_summary['positive_rate_on_valid'])*100:.2f}%)",
        "",
        "## Engineered Features",
        "",
        "| Feature | Missing % | Min | Max | Mean | Std | Units |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, st in feature_stats.items():
        report_lines.append(
            f"| `{name}` | {st['missing_fraction']*100:.2f}% | {st.get('min', '—')} | {st.get('max', '—')} "
            f"| {st.get('mean', '—')} | {st.get('std', '—')} | {st['units']} |"
        )

    report_lines.extend(
        [
            "",
            "## Automated Leakage & Schema Checks",
            "",
            f"- Invalid pixels never labeled `0`: **`{metadata['leakage_checks']['invalid_pixels_never_labeled_zero']}`**",
            f"- Valid labels strictly binary `{{0, 1}}`: **`{metadata['leakage_checks']['valid_labels_strictly_binary']}`**",
            f"- Pandera schema validation passed: **`{metadata['leakage_checks']['pandera_schema_valid_rows_passed']}`**",
            f"- Macro spatial blocks created: **{len(metadata['spatial_blocks'])}** (`{', '.join(metadata['spatial_blocks'])}`)",
            "",
            "## Figures Generated",
            "",
            "- `reports/figures/phase2_overview_map.png`",
            "- `reports/figures/phase2_feature_distributions.png`",
            "",
        ]
    )
    report_path = resolve_project_path(app_cfg["paths"]["reports"]) / "data_quality_phase2.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("Phase 2 complete! Report saved to %s", report_path)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FloodLens AI Phase 2 preprocessing pipeline.")
    parser.add_argument("--region", default="assam_guwahati_pilot")
    parser.add_argument("--event", default="assam_2022_06")
    args = parser.parse_args()
    setup_logging(level="INFO", log_format="text")
    run_phase2(args.region, args.event)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
