"""Copernicus Global Flood Monitoring (CEMS GFM) ingestion module.

Queries the EODC STAC API (``https://stac.eodc.eu/api/v1``, collection ``GFM``),
selects matching Sentinel-1 SAR flood observation items for the configured
region and event window, and reads bbox-clipped Cloud-Optimized GeoTIFFs for:
- ``ensemble_flood_extent`` (target flood observation)
- ``ensemble_likelihood`` (ensemble confidence 0-100%)
- ``reference_water_mask`` (permanent/seasonal water baseline)
- ``exclusion_mask`` (unreliable SAR areas — MUST be masked, not labeled 0)
- ``advisory_flags`` (wind/snow/quality advisory indicators)

Licence: Copernicus Full, Free and Open (credit EU Copernicus / CEMS).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.ingestion.base import (
    BaseIngestor,
    IngestionResult,
    clip_remote_cog_to_bbox,
    validate_bbox,
)
from src.utils.logging import get_logger

logger = get_logger("data.ingestion.copernicus")

DEFAULT_GFM_ASSETS = (
    "ensemble_flood_extent",
    "ensemble_likelihood",
    "reference_water_mask",
    "exclusion_mask",
    "advisory_flags",
)


class CopernicusGFMIngestor(BaseIngestor):
    """Ingests bbox-clipped Sentinel-1 flood rasters from Copernicus GFM STAC."""

    source_name = "copernicus_gfm"

    def search_items(
        self,
        bbox: list[float],
        start: str,
        end: str,
        limit: int = 20,
        timeout: int = 30,
    ) -> list[dict[str, Any]]:
        """Query the EODC STAC API for GFM items intersecting bbox and window."""
        validate_bbox(bbox)
        search_url = f"{self.source_config['stac_url'].rstrip('/')}/search"
        payload = {
            "collections": [self.source_config["collection"]],
            "bbox": bbox,
            "datetime": f"{start}/{end}",
            "limit": limit,
        }
        resp = self.session.post(search_url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("features", [])

    @staticmethod
    def estimate_valid_fraction(href: str, bbox: list[float]) -> float:
        """Read a tiny COG overview inside ``bbox`` to measure real valid-pixel coverage.

        Equi7 STAC geometries cover the full tile even when an individual 25 s
        Sentinel-1 burst lies outside the bbox and reads as 100% nodata (255).
        """
        import rasterio
        from rasterio.warp import transform_bounds
        from rasterio.windows import Window, from_bounds

        env_opts = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff,.TIFF",
            "GDAL_HTTP_TIMEOUT": "20",
            "GDAL_HTTP_MAX_RETRY": "1",
        }
        with rasterio.Env(**env_opts):
            with rasterio.open(href) as src:
                left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox)
                win = from_bounds(left, bottom, right, top, transform=src.transform)
                win = win.intersection(Window(0, 0, src.width, src.height))
                if win.width <= 0 or win.height <= 0:
                    return 0.0
                sample = src.read(1, window=win, out_shape=(64, 128))
                nodata = src.nodata if src.nodata is not None else 255
                return float((sample != nodata).sum() / sample.size) if sample.size else 0.0

    def ingest(
        self,
        region_id: str,
        bbox: list[float],
        event_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        overwrite: bool = False,
        max_items: int = 2,
        min_valid_fraction: float = 0.5,
        asset_keys: tuple[str, ...] = DEFAULT_GFM_ASSETS,
        preferred_item_ids: list[str] | None = None,
    ) -> IngestionResult:
        validate_bbox(bbox)
        if not start or not end:
            raise ValueError("Copernicus GFM ingestion requires both start and end timestamps.")

        ev = event_id or f"{start[:10]}_{end[:10]}"
        out_dir = self.raw_data_root / self.source_name / region_id / ev
        out_dir.mkdir(parents=True, exist_ok=True)

        result = IngestionResult(
            source=self.source_name,
            status="failed",
            region_id=region_id,
            event_id=ev,
            bbox_epsg4326=bbox,
            output_dir=str(out_dir),
            dataset_version="GFM-STAC-v1",
            license=self.source_config.get("license"),
            metadata={"event_window": {"start": start, "end": end}},
        )

        try:
            items = self.search_items(bbox=bbox, start=start, end=end, limit=30)
        except Exception as exc:
            msg = f"GFM STAC search failed: {exc}"
            logger.error(msg)
            result.errors.append(msg)
            result.save_metadata()
            return result

        result.metadata["items_found_total"] = len(items)
        if not items:
            result.status = "no_data_found"
            result.save_metadata()
            return result

        candidates = sorted(
            items,
            key=lambda f: f.get("properties", {}).get("datetime", ""),
            reverse=True,
        )
        if preferred_item_ids:
            pref = set(preferred_item_ids)
            selected = [f for f in candidates if f.get("id") in pref][:max_items]
        else:
            selected = []
            screened_scores: dict[str, float] = {}
            for item in candidates:
                item_id = item.get("id", "unknown_item")
                flood_href = item.get("assets", {}).get("ensemble_flood_extent", {}).get("href")
                if not flood_href:
                    continue
                try:
                    vf = self.estimate_valid_fraction(flood_href, bbox)
                except Exception as exc:
                    logger.warning("Coverage screen failed for %s: %s", item_id, exc)
                    vf = 0.0
                screened_scores[item_id] = round(vf, 4)
                logger.info("Screened GFM %s: valid_fraction=%.3f", item_id, vf)
                if vf >= min_valid_fraction:
                    selected.append(item)
                if len(selected) >= max_items:
                    break
            result.metadata["screened_valid_fractions"] = screened_scores

        if not selected:
            result.status = "no_data_found"
            result.errors.append(f"No GFM item met min_valid_fraction={min_valid_fraction}")
            result.save_metadata()
            return result

        result.metadata["selected_item_ids"] = [f.get("id") for f in selected]
        result.metadata["selected_timestamps"] = [
            f.get("properties", {}).get("datetime") for f in selected
        ]

        for item in selected:
            item_id = item.get("id", "unknown_item")
            item_dt = item.get("properties", {}).get("datetime")
            assets = item.get("assets", {})
            item_dir = out_dir / item_id
            for key in asset_keys:
                asset = assets.get(key)
                if not asset or "href" not in asset:
                    result.errors.append(f"Asset '{key}' missing on item '{item_id}'")
                    continue
                dest = item_dir / f"{key}.tif"
                try:
                    info = clip_remote_cog_to_bbox(
                        href=asset["href"],
                        bbox_wgs84=bbox,
                        dest_path=dest,
                        overwrite=overwrite,
                    )
                    info.update({"asset_key": key, "item_id": item_id, "observation_datetime": item_dt})
                    result.files.append(info)
                    logger.info("Ingested GFM asset %s/%s -> %s", item_id, key, dest)
                except Exception as exc:
                    msg = f"Failed clipping {item_id}/{key}: {exc}"
                    logger.error(msg)
                    result.errors.append(msg)

        if result.files and not result.errors:
            result.status = "ok"
        elif result.files:
            result.status = "partial"
        else:
            result.status = "failed"

        result.save_metadata()
        return result
