"""OpenStreetMap infrastructure ingestion module via Overpass API.

Downloads GeoJSON-converted vector layers for the configured pilot bbox:
- Roads (``motorway``, ``trunk``, ``primary``, ``secondary``, ``tertiary``)
- Critical amenities (``hospital``, ``clinic``, ``school``, ``college``, ``fire_station``)
- Waterways (``river``, ``canal``, ``stream``)

Saves clean GeoJSON files with explicit ODbL 1.0 attribution and completeness
caveats (e.g., rural building/amenity sparsity vs urban centers).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.ingestion.base import BaseIngestor, IngestionResult, sha256_file, validate_bbox
from src.utils.logging import get_logger

logger = get_logger("data.ingestion.osm")


def _overpass_to_geojson(data: dict[str, Any], layer_type: str) -> dict[str, Any]:
    """Convert Overpass JSON elements (with ``out geom;``) to RFC 7946 GeoJSON."""
    features: list[dict[str, Any]] = []
    for elem in data.get("elements", []):
        etype = elem.get("type")
        tags = elem.get("tags", {})
        props = {"osm_id": f"{etype}/{elem.get('id')}", "layer": layer_type, **tags}

        geom: dict[str, Any] | None = None
        if etype == "node" and "lon" in elem and "lat" in elem:
            geom = {"type": "Point", "coordinates": [elem["lon"], elem["lat"]]}
        elif etype == "way" and elem.get("geometry"):
            coords = [[pt["lon"], pt["lat"]] for pt in elem["geometry"]]
            if len(coords) >= 4 and coords[0] == coords[-1] and layer_type == "critical_amenities":
                geom = {"type": "Polygon", "coordinates": [coords]}
            elif len(coords) >= 2:
                geom = {"type": "LineString", "coordinates": coords}

        if geom is not None:
            features.append({"type": "Feature", "geometry": geom, "properties": props})

    return {
        "type": "FeatureCollection",
        "name": f"osm_{layer_type}",
        "attribution": "© OpenStreetMap contributors (ODbL 1.0)",
        "features": features,
    }


class OpenStreetMapIngestor(BaseIngestor):
    """Ingests roads, waterways, and critical facilities from OSM Overpass API."""

    source_name = "openstreetmap"

    def _query_layer(self, layer_name: str, overpass_query: str, dest: Path, overwrite: bool) -> dict[str, Any]:
        if dest.exists() and dest.stat().st_size > 0 and not overwrite:
            logger.info("Skipping existing OSM layer: %s", dest)
            existing = json.loads(dest.read_text(encoding="utf-8"))
            return {
                "path": str(dest),
                "layer": layer_name,
                "feature_count": len(existing.get("features", [])),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "skipped": True,
            }

        timeout = int(self.source_config.get("timeout_seconds", 60))
        resp = self.session.post(
            self.source_config["overpass_url"],
            data={"data": overpass_query},
            timeout=timeout + 15,
        )
        resp.raise_for_status()
        geojson = _overpass_to_geojson(resp.json(), layer_name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(geojson), encoding="utf-8")
        return {
            "path": str(dest),
            "layer": layer_name,
            "feature_count": len(geojson["features"]),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "skipped": False,
        }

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
        min_lon, min_lat, max_lon, max_lat = bbox
        ob = f"{min_lat},{min_lon},{max_lat},{max_lon}"
        timeout = int(self.source_config.get("timeout_seconds", 60))
        out_dir = self.raw_data_root / self.source_name / region_id
        out_dir.mkdir(parents=True, exist_ok=True)

        queries = {
            "roads": (
                f"[out:json][timeout:{timeout}];"
                f'(way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"]({ob}););'
                f"out geom;"
            ),
            "waterways": (
                f"[out:json][timeout:{timeout}];"
                f'(way["waterway"~"^(river|canal|stream)$"]({ob}););'
                f"out geom;"
            ),
            "critical_amenities": (
                f"[out:json][timeout:{timeout}];"
                f'('
                f'node["amenity"~"^(hospital|clinic|school|college|fire_station)$"]({ob});'
                f'way["amenity"~"^(hospital|clinic|school|college|fire_station)$"]({ob});'
                f');'
                f"out geom;"
            ),
        }

        result = IngestionResult(
            source=self.source_name,
            status="failed",
            region_id=region_id,
            event_id=None,
            bbox_epsg4326=bbox,
            output_dir=str(out_dir),
            dataset_version="overpass_snapshot",
            license=self.source_config.get("license"),
            metadata={
                "attribution": "© OpenStreetMap contributors (ODbL 1.0)",
                "completeness_note": (
                    "OSM completeness varies sharply between urban Guwahati and rural floodplains; "
                    "exposure counts represent mapped assets only, not a complete census."
                ),
            },
        )

        layer_counts: dict[str, int] = {}
        for layer_name, query in queries.items():
            dest = out_dir / f"{layer_name}.geojson"
            try:
                info = self._query_layer(layer_name, query, dest, overwrite=overwrite)
                result.files.append(info)
                layer_counts[layer_name] = info["feature_count"]
                logger.info("Ingested OSM layer %s (%d features) -> %s", layer_name, info["feature_count"], dest)
            except Exception as exc:
                msg = f"Failed querying OSM layer '{layer_name}': {exc}"
                logger.error(msg)
                result.errors.append(msg)

        result.metadata["feature_counts"] = layer_counts
        if result.files and not result.errors:
            result.status = "ok"
        elif result.files:
            result.status = "partial"
        else:
            result.status = "failed"

        result.save_metadata()
        return result
