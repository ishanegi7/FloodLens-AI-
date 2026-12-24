"""Copernicus DEM GLO-30 ingestion module.

Queries Microsoft Planetary Computer STAC (``cop-dem-glo-30``) with signed COG
URLs and clips each intersecting tile to the configured pilot bounding box.
Also preserves source tile IDs and notes that GLO-30 is a Digital Surface Model
(includes tree canopy and buildings).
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

logger = get_logger("data.ingestion.dem")


class CopernicusDEMIngestor(BaseIngestor):
    """Ingests bbox-clipped Copernicus DEM GLO-30 elevation tiles."""

    source_name = "copernicus_dem"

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
        out_dir = self.raw_data_root / self.source_name / region_id
        out_dir.mkdir(parents=True, exist_ok=True)

        result = IngestionResult(
            source=self.source_name,
            status="failed",
            region_id=region_id,
            event_id=None,  # Static terrain layer
            bbox_epsg4326=bbox,
            output_dir=str(out_dir),
            dataset_version="COP-DEM-GLO-30",
            license=self.source_config.get("license"),
            metadata={"surface_type": "DSM (Digital Surface Model; includes canopy/buildings)"},
        )

        try:
            items = self.search_items(bbox=bbox)
        except Exception as exc:
            msg = f"Copernicus DEM STAC search failed: {exc}"
            logger.error(msg)
            result.errors.append(msg)
            result.save_metadata()
            return result

        result.metadata["tiles_found"] = len(items)
        result.metadata["item_ids"] = [i.get("id") for i in items]
        if not items:
            result.status = "no_data_found"
            result.save_metadata()
            return result

        for item in items:
            item_id = item.get("id", "unknown_dem")
            data_asset = item.get("assets", {}).get("data")
            if not data_asset or "href" not in data_asset:
                result.errors.append(f"Missing 'data' asset for DEM tile {item_id}")
                continue
            href = self._sign_href_if_needed(data_asset["href"])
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
                logger.info("Ingested DEM tile %s -> %s", item_id, dest)
            except Exception as exc:
                msg = f"Failed clipping DEM tile {item_id}: {exc}"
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
