"""Geospatial file integrity and quality inspection checks (Phase 1).

Inspects downloaded GeoTIFF rasters and GeoJSON vector files to report real
CRS, spatial bounds, resolution, nodata/missing fraction, value ranges, and
unique class values without fabricating statistics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.ingestion.base import sha256_file


def inspect_raster(path: str | Path, max_unique_report: int = 20) -> dict[str, Any]:
    """Inspect a GeoTIFF file and return real integrity & quality metrics."""
    import rasterio

    raster_path = Path(path)
    if not raster_path.exists():
        return {"path": str(raster_path), "valid": False, "error": "file_not_found"}

    try:
        with rasterio.open(raster_path) as src:
            band = src.read(1, masked=False)
            nodata = src.nodata
            total_pixels = int(band.size)

            if np.issubdtype(band.dtype, np.floating):
                invalid_mask = ~np.isfinite(band)
                if nodata is not None and not np.isnan(nodata):
                    invalid_mask |= band == nodata
            elif nodata is not None:
                invalid_mask = band == nodata
            else:
                invalid_mask = np.zeros_like(band, dtype=bool)

            valid_values = band[~invalid_mask]
            invalid_count = int(invalid_mask.sum())
            missing_fraction = float(invalid_count / total_pixels) if total_pixels else 1.0

            stats: dict[str, Any] = {
                "valid_pixel_count": int(valid_values.size),
                "invalid_pixel_count": invalid_count,
                "missing_fraction": round(missing_fraction, 6),
            }
            if valid_values.size > 0:
                stats["min"] = float(valid_values.min())
                stats["max"] = float(valid_values.max())
                stats["mean"] = float(valid_values.mean())
                if np.issubdtype(band.dtype, np.integer):
                    uniques, counts = np.unique(valid_values, return_counts=True)
                    if len(uniques) <= max_unique_report:
                        stats["value_counts"] = {
                            str(int(u)): int(c) for u, c in zip(uniques, counts)
                        }
                    else:
                        stats["unique_value_count"] = int(len(uniques))

            return {
                "path": str(raster_path),
                "valid": True,
                "bytes": raster_path.stat().st_size,
                "sha256": sha256_file(raster_path),
                "driver": src.driver,
                "crs": str(src.crs),
                "width": int(src.width),
                "height": int(src.height),
                "band_count": int(src.count),
                "dtype": str(band.dtype),
                "nodata": None if (nodata is not None and isinstance(nodata, float) and np.isnan(nodata)) else nodata,
                "resolution": [float(src.res[0]), float(src.res[1])],
                "bounds": [float(b) for b in src.bounds],
                "stats": stats,
            }
    except Exception as exc:
        return {"path": str(raster_path), "valid": False, "error": str(exc)}


def inspect_geojson(path: str | Path) -> dict[str, Any]:
    """Inspect a GeoJSON FeatureCollection for integrity, geometry types, and count."""
    vec_path = Path(path)
    if not vec_path.exists():
        return {"path": str(vec_path), "valid": False, "error": "file_not_found"}

    try:
        data = json.loads(vec_path.read_text(encoding="utf-8"))
        if data.get("type") != "FeatureCollection":
            return {
                "path": str(vec_path),
                "valid": False,
                "error": f"Expected FeatureCollection, got {data.get('type')}",
            }
        features = data.get("features", [])
        geom_counts: dict[str, int] = {}
        invalid_geom_count = 0
        for feat in features:
            geom = feat.get("geometry")
            if not geom or "type" not in geom or not geom.get("coordinates"):
                invalid_geom_count += 1
                continue
            gtype = geom["type"]
            geom_counts[gtype] = geom_counts.get(gtype, 0) + 1

        return {
            "path": str(vec_path),
            "valid": True,
            "bytes": vec_path.stat().st_size,
            "sha256": sha256_file(vec_path),
            "feature_count": len(features),
            "invalid_geometry_count": invalid_geom_count,
            "geometry_types": geom_counts,
            "attribution": data.get("attribution"),
        }
    except Exception as exc:
        return {"path": str(vec_path), "valid": False, "error": str(exc)}


def format_phase1_quality_report(
    inventory: dict[str, Any],
    quality_checks: dict[str, list[dict[str, Any]]],
) -> str:
    """Render an honest Phase 1 data ingestion & quality Markdown report."""
    lines = [
        "# FloodLens AI — Phase 1 Data Ingestion & Quality Report",
        "",
        f"- **Generated (UTC):** {inventory['generated_at']}",
        f"- **Study Region:** `{inventory['region_id']}` — {inventory['region_name']}",
        f"- **Bounding Box (EPSG:4326):** `{inventory['bbox_epsg4326']}`",
        f"- **Event Window:** `{inventory['event_id']}` ({inventory['event_window_utc']['start']} → {inventory['event_window_utc']['end']})",
        "",
        "## Source Ingestion Summary",
        "",
        "| Source | Status | Files Saved | Errors | Notes |",
        "|---|---|---:|---:|---|",
    ]
    for src in inventory["sources"]:
        notes = src.get("metadata", {}).get("auth_instructions") or src.get("license") or ""
        if src.get("errors"):
            notes = "; ".join(src["errors"][:2])
        lines.append(
            f"| `{src['source']}` | `{src['status']}` | {len(src.get('files', []))} | {len(src.get('errors', []))} | {notes} |"
        )

    lines.extend(["", "## File-Level Quality Inspection", ""])
    for source_name, checks in quality_checks.items():
        lines.append(f"### `{source_name}`")
        lines.append("")
        if not checks:
            lines.append("_No local files downloaded for this source._")
            lines.append("")
            continue
        for chk in checks:
            fname = Path(chk["path"]).name
            if not chk.get("valid"):
                lines.append(f"- `{fname}`: **INVALID** — {chk.get('error')}")
            elif "band_count" in chk:
                st = chk["stats"]
                lines.append(
                    f"- `{fname}`: `{chk['width']}x{chk['height']}` | CRS `{chk['crs']}` | dtype `{chk['dtype']}` "
                    f"| nodata `{chk['nodata']}` | missing `{st['missing_fraction']*100:.2f}%` "
                    f"| range `[{st.get('min')}, {st.get('max')}]` | bytes `{chk['bytes']}`"
                )
            else:
                lines.append(
                    f"- `{fname}`: `{chk['feature_count']}` features | geometries `{chk['geometry_types']}` "
                    f"| invalid `{chk['invalid_geometry_count']}` | bytes `{chk['bytes']}`"
                )
        lines.append("")

    return "\n".join(lines)
