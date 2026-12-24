"""CLI orchestrator for FloodLens AI Phase 1 data ingestion and validation.

Runs all five independent ingestion modules for a configured study region and
event, validates every downloaded GeoTIFF/GeoJSON file, and writes:
- ``reports/dataset_inventory_phase1.json``
- ``reports/data_quality_phase1.md``
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingestion.copernicus import CopernicusGFMIngestor
from src.data.ingestion.dem import CopernicusDEMIngestor
from src.data.ingestion.gpm import NASAGPMIngestor
from src.data.ingestion.osm import OpenStreetMapIngestor
from src.data.ingestion.worldcover import ESAWorldCoverIngestor
from src.data.validation.quality_checks import (
    format_phase1_quality_report,
    inspect_geojson,
    inspect_raster,
)
from src.data.validation.schema import validate_ingestion_metadata
from src.utils.config import get_study_region, load_yaml_config, resolve_project_path
from src.utils.logging import get_logger, setup_logging


def run_ingestion(
    region_id: str,
    event_id: str,
    sources_filter: set[str] | None = None,
    max_gfm_items: int = 2,
    overwrite: bool = False,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    app_cfg = load_yaml_config("configs/app.yaml")
    data_cfg = load_yaml_config("configs/data.yaml")
    region = get_study_region(region_id, data_cfg)
    event = next(
        (e for e in region.get("candidate_events", []) if e["event_id"] == event_id),
        None,
    )
    if event is None:
        raise KeyError(f"Unknown event '{event_id}' for region '{region_id}'")

    raw_root = resolve_project_path(app_cfg["paths"]["data_raw"])
    src_cfg = data_cfg["sources"]
    bbox = region["bbox"]
    start, end = event["start"], event["end"]

    ingestors = [
        ("copernicus_gfm", CopernicusGFMIngestor(src_cfg["copernicus_gfm"], raw_root), {"max_items": max_gfm_items}),
        ("nasa_gpm_imerg", NASAGPMIngestor(src_cfg["nasa_gpm_imerg"], raw_root), {"max_granules": 10}),
        ("copernicus_dem", CopernicusDEMIngestor(src_cfg["copernicus_dem"], raw_root), {}),
        ("esa_worldcover", ESAWorldCoverIngestor(src_cfg["esa_worldcover"], raw_root), {}),
        ("openstreetmap", OpenStreetMapIngestor(src_cfg["openstreetmap"], raw_root), {}),
    ]

    logger = get_logger("run_ingestion")
    source_results: list[dict[str, Any]] = []
    quality_checks: dict[str, list[dict[str, Any]]] = {}

    for key, ingestor, kwargs in ingestors:
        if sources_filter and key not in sources_filter:
            continue
        logger.info("Starting ingestion for source=%s region=%s event=%s", key, region_id, event_id)
        res = ingestor.ingest(
            region_id=region_id,
            bbox=bbox,
            event_id=event_id,
            start=start,
            end=end,
            overwrite=overwrite,
            **kwargs,
        )
        payload = res.to_dict()
        schema_errors = validate_ingestion_metadata(payload)
        if schema_errors:
            payload["errors"].extend(f"metadata_schema: {e}" for e in schema_errors)
        source_results.append(payload)

        checks: list[dict[str, Any]] = []
        for f_info in payload["files"]:
            fpath = f_info["path"]
            if fpath.lower().endswith((".tif", ".tiff")):
                checks.append(inspect_raster(fpath))
            elif fpath.lower().endswith(".geojson"):
                checks.append(inspect_geojson(fpath))
        quality_checks[key] = checks

    inventory = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "region_id": region_id,
        "region_name": region["name"],
        "bbox_epsg4326": bbox,
        "event_id": event_id,
        "event_window_utc": {"start": start, "end": end},
        "sources": source_results,
    }
    return inventory, quality_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FloodLens AI Phase 1 data ingestion.")
    parser.add_argument("--region", default="assam_guwahati_pilot")
    parser.add_argument("--event", default="assam_2022_06")
    parser.add_argument(
        "--sources",
        default="",
        help="Optional comma-separated subset of sources (e.g. copernicus_gfm,openstreetmap)",
    )
    parser.add_argument("--max-gfm-items", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging(level="INFO", log_format="text")
    sources_filter = {s.strip() for s in args.sources.split(",") if s.strip()} or None

    inventory, quality_checks = run_ingestion(
        region_id=args.region,
        event_id=args.event,
        sources_filter=sources_filter,
        max_gfm_items=args.max_gfm_items,
        overwrite=args.overwrite,
    )

    out_json = PROJECT_ROOT / "reports" / "dataset_inventory_phase1.json"
    out_md = PROJECT_ROOT / "reports" / "data_quality_phase1.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"inventory": inventory, "quality_checks": quality_checks}, indent=2), encoding="utf-8")
    out_md.write_text(format_phase1_quality_report(inventory, quality_checks), encoding="utf-8")

    logger = get_logger("run_ingestion")
    logger.info("Phase 1 ingestion finished. Report saved to %s", out_md)
    statuses = {s["source"]: s["status"] for s in inventory["sources"]}
    logger.info("Statuses: %s", statuses)
    failed = [k for k, v in statuses.items() if v == "failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
