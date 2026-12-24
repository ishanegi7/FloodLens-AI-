"""ESA WorldCover 10m (2021 v200) land-cover ingestion module.

Uses Microsoft Planetary Computer STAC (``esa-worldcover``), selects the
configured version/year (default: 2021 ``v200``), and clips the intersecting
3°×3° Cloud-Optimized GeoTIFF tile to the pilot bounding box.

Licence: CC-BY-4.0.
"""

from __future__ import annotations

from typing import Any

from src.data.ingestion.base import (
    BaseIngestor,
    IngestionResult,
    clip_remote_cog_to_bbox,
    validate_bbox,
)
from src.utils.logging import get_logger

logger = get_logger("data.ingestion.worldcover")

# Official ESA WorldCover v200 class codes
WORLDCOVER_CLASSES: dict[int, str] = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built_up",
    60: "bare_sparse_vegetation",
    70: "snow_and_ice",
    80: "permanent_water_bodies",
    90: "herbaceous_wetland",
    95: "mangroves",
    100: "moss_and_lichen",
}


class ESAWorldCoverIngestor(BaseIngestor):
    """Ingests bbox-clipped ESA WorldCover 10m land-cover rasters."""

    source_name = "esa_worldcover"

    def search_items(self, bbox: list[float], limit: int = 10, timeout: int = 30) -> list[dict[str, Any]]:
        validate_bbox(bbox)
        url = f"{self.source_config['stac_alternative'].rstrip('/')}/search"
        payload = {
            "collections": [self.source_config["stac_collection"]],
            "bbox": bbox,
            "limit": limit,
        }
        resp = self.session.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("features", [])

    def _sign_href_if_needed(self, href: str) -> str:
        try:
            import planetary_computer

            return planetary_computer.sign(href)
        except ImportError:
            return href

    def ingest(
        self,
        region_id: str,
        bbox: list[float],
        event_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        overwrite: bool = False,
    ) -> IngestionResult:
        validate_bbox(bbox)
        target_version = str(self.source_config.get("version", "v200"))
        target_year = str(self.source_config.get("year", 2021))
        out_dir = self.raw_data_root / self.source_name / region_id
        out_dir.mkdir(parents=True, exist_ok=True)

        result = IngestionResult(
            source=self.source_name,
            status="failed",
            region_id=region_id,
            event_id=None,  # Static epoch layer
            bbox_epsg4326=bbox,
            output_dir=str(out_dir),
            dataset_version=f"{target_year}_{target_version}",
            license=self.source_config.get("license"),
            metadata={
                "epoch_year": target_year,
                "class_legend": WORLDCOVER_CLASSES,
                "caveat": f"Static {target_year} land cover; post-{target_year} urban growth is not reflected.",
            },
        )

        try:
            items = self.search_items(bbox=bbox)
        except Exception as exc:
            msg = f"ESA WorldCover STAC search failed: {exc}"
            logger.error(msg)
            result.errors.append(msg)
            result.save_metadata()
            return result

        # Prefer items matching configured year/version (e.g., 2021_v200)
        matched = [
            i for i in items if target_version in i.get("id", "") or target_year in i.get("id", "")
        ] or items
        result.metadata["tiles_matched"] = len(matched)
        result.metadata["item_ids"] = [i.get("id") for i in matched]
        if not matched:
            result.status = "no_data_found"
            result.save_metadata()
            return result

        for item in matched:
            item_id = item.get("id", "unknown_wc")
            map_asset = item.get("assets", {}).get("map")
            if not map_asset or "href" not in map_asset:
                result.errors.append(f"Missing 'map' asset for WorldCover tile {item_id}")
                continue
            href = self._sign_href_if_needed(map_asset["href"])
            dest = out_dir / f"{item_id}_clipped.tif"
            try:
                info = clip_remote_cog_to_bbox(
                    href=href,
                    bbox_wgs84=bbox,
                    dest_path=dest,
                    overwrite=overwrite,
                )
                info["item_id"] = item_id
                result.files.append(info)
                logger.info("Ingested WorldCover tile %s -> %s", item_id, dest)
            except Exception as exc:
                msg = f"Failed clipping WorldCover tile {item_id}: {exc}"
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
