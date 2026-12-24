"""Minimal pilot data-source probe and metadata inventory script for FloodLens AI.

Verifies real official endpoints for the configured study region and event:
1. Copernicus GFM STAC API (stac.eodc.eu)
2. NASA GPM IMERG V07 CMR metadata search (public metadata query; downloads require Earthdata Login)
3. Copernicus DEM GLO-30 (AWS S3 HTTP HEAD check)
4. ESA WorldCover 2021 v200 (Planetary Computer STAC check)
5. OpenStreetMap Overpass API (lightweight count query in bbox)

Does NOT fabricate data, schemas, or flood labels. Any unreachable or failed
endpoint is recorded honestly with its error message.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import get_study_region, load_yaml_config
from src.utils.logging import get_logger, setup_logging


def build_session(retries: int = 2, backoff_factor: float = 0.5) -> requests.Session:
    """Create an HTTP session with retry logic for transient failures."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "FloodLens-AI/0.1 (pilot-data-probe)"})
    return session


def probe_copernicus_gfm(
    session: requests.Session,
    source_cfg: dict[str, Any],
    bbox: list[float],
    start: str,
    end: str,
    timeout: int = 20,
) -> dict[str, Any]:
    """Query Copernicus GFM STAC API for matching Sentinel-1 flood items."""
    url = f"{source_cfg['stac_url'].rstrip('/')}/search"
    payload = {
        "collections": [source_cfg["collection"]],
        "bbox": bbox,
        "datetime": f"{start}/{end}",
        "limit": 10,
    }
    try:
        resp = session.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        features = data.get("features", [])
        sample_assets = sorted(features[0].get("assets", {}).keys()) if features else []
        timestamps = [
            f.get("properties", {}).get("datetime") for f in features if f.get("properties")
        ]
        return {
            "source": "copernicus_gfm",
            "status": "ok" if features else "no_items_in_window",
            "endpoint": url,
            "items_found": len(features),
            "sample_timestamps": timestamps[:5],
            "sample_asset_keys": sample_assets,
            "auth_required": False,
        }
    except Exception as exc:
        return {
            "source": "copernicus_gfm",
            "status": "unreachable",
            "endpoint": url,
            "error": str(exc),
            "auth_required": False,
        }


def probe_nasa_gpm_cmr(
    session: requests.Session,
    source_cfg: dict[str, Any],
    bbox: list[float],
    start: str,
    end: str,
    timeout: int = 20,
) -> dict[str, Any]:
    """Query NASA CMR public metadata for GPM IMERG V07 daily granules."""
    url = source_cfg["cmr_url"]
    bbox_str = ",".join(str(x) for x in bbox)
    params = {
        "short_name": source_cfg["collections"]["final_daily"],
        "version": source_cfg["version"],
        "bounding_box": bbox_str,
        "temporal": f"{start},{end}",
        "page_size": 10,
    }
    try:
        resp = session.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        entries = resp.json().get("feed", {}).get("entry", [])
        return {
            "source": "nasa_gpm_imerg",
            "status": "ok" if entries else "no_granules_in_window",
            "endpoint": url,
            "collection": f"{source_cfg['collections']['final_daily']} v{source_cfg['version']}",
            "granules_found": len(entries),
            "sample_titles": [e.get("title") for e in entries[:3]],
            "auth_required_for_download": True,
        }
    except Exception as exc:
        return {
            "source": "nasa_gpm_imerg",
            "status": "unreachable",
            "endpoint": url,
            "error": str(exc),
            "auth_required_for_download": True,
        }


def probe_stac_static_layer(
    session: requests.Session,
    source_key: str,
    source_cfg: dict[str, Any],
    bbox: list[float],
    timeout: int = 20,
) -> dict[str, Any]:
    """Query Planetary Computer STAC for DEM or WorldCover tile overlap."""
    url = f"{source_cfg['stac_alternative'].rstrip('/')}/search"
    payload = {
        "collections": [source_cfg["stac_collection"]],
        "bbox": bbox,
        "limit": 5,
    }
    try:
        resp = session.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        features = resp.json().get("features", [])
        return {
            "source": source_key,
            "status": "ok" if features else "no_tiles_found",
            "endpoint": url,
            "collection": source_cfg["stac_collection"],
            "tiles_found": len(features),
            "sample_item_ids": [f.get("id") for f in features[:3]],
            "auth_required": False,
        }
    except Exception as exc:
        return {
            "source": source_key,
            "status": "unreachable",
            "endpoint": url,
            "error": str(exc),
            "auth_required": False,
        }


def probe_osm_overpass(
    session: requests.Session,
    source_cfg: dict[str, Any],
    bbox: list[float],
    timeout: int = 25,
) -> dict[str, Any]:
    """Run a lightweight Overpass count query for primary/secondary roads in bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox
    overpass_bbox = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    query = (
        f"[out:json][timeout:20];"
        f'(way["highway"~"^(motorway|trunk|primary|secondary)$"]({overpass_bbox}););'
        f"out count;"
    )
    url = source_cfg["overpass_url"]
    try:
        resp = session.post(url, data={"data": query}, timeout=timeout)
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
        tags = elements[0].get("tags", {}) if elements else {}
        return {
            "source": "openstreetmap",
            "status": "ok" if elements else "no_elements",
            "endpoint": url,
            "major_road_counts": tags,
            "auth_required": False,
        }
    except Exception as exc:
        return {
            "source": "openstreetmap",
            "status": "unreachable",
            "endpoint": url,
            "error": str(exc),
            "auth_required": False,
        }


def run_pilot_probe(region_id: str, event_id: str) -> dict[str, Any]:
    """Execute read-only metadata checks across all 5 FloodLens AI data sources."""
    data_cfg = load_yaml_config("configs/data.yaml")
    region = get_study_region(region_id, data_cfg)
    event = next(
        (e for e in region.get("candidate_events", []) if e["event_id"] == event_id),
        None,
    )
    if event is None:
        available = ", ".join(e["event_id"] for e in region.get("candidate_events", []))
        raise KeyError(f"Unknown event '{event_id}' for '{region_id}'. Available: {available}")

    sources = data_cfg["sources"]
    bbox = region["bbox"]
    start, end = event["start"], event["end"]

    session = build_session()
    results = [
        probe_copernicus_gfm(session, sources["copernicus_gfm"], bbox, start, end),
        probe_nasa_gpm_cmr(session, sources["nasa_gpm_imerg"], bbox, start, end),
        probe_stac_static_layer(session, "copernicus_dem", sources["copernicus_dem"], bbox),
        probe_stac_static_layer(session, "esa_worldcover", sources["esa_worldcover"], bbox),
        probe_osm_overpass(session, sources["openstreetmap"], bbox),
    ]

    ok_count = sum(1 for r in results if r["status"] == "ok")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "region_id": region_id,
        "region_name": region["name"],
        "bbox_epsg4326": bbox,
        "event_id": event_id,
        "event_window_utc": {"start": start, "end": end},
        "summary": {
            "total_sources": len(results),
            "verified_ok": ok_count,
            "unreachable_or_empty": len(results) - ok_count,
        },
        "sources": results,
    }


def format_markdown_report(inventory: dict[str, Any]) -> str:
    """Render an honest Markdown data-availability report from probe results."""
    lines = [
        "# FloodLens AI — Phase 0 Pilot Data Quality & Availability Report",
        "",
        f"- **Generated (UTC):** {inventory['generated_at']}",
        f"- **Study Region:** `{inventory['region_id']}` — {inventory['region_name']}",
        f"- **Bounding Box (EPSG:4326):** `{inventory['bbox_epsg4326']}`",
        f"- **Event Window:** `{inventory['event_id']}` ({inventory['event_window_utc']['start']} → {inventory['event_window_utc']['end']})",
        f"- **Verified Sources:** {inventory['summary']['verified_ok']} / {inventory['summary']['total_sources']}",
        "",
        "| Source | Status | Endpoint | Details / Error |",
        "|---|---|---|---|",
    ]
    for src in inventory["sources"]:
        details = src.get("error") or json.dumps(
            {k: v for k, v in src.items() if k not in {"source", "status", "endpoint"}},
            ensure_ascii=False,
        )
        lines.append(f"| `{src['source']}` | `{src['status']}` | `{src['endpoint']}` | {details} |")

    lines.extend(
        [
            "",
            "> Note: `unreachable` indicates the current execution environment could not reach the live endpoint (for example, offline sandbox or network outage). It does **not** mean the dataset is missing or fabricated.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe FloodLens AI pilot data sources.")
    parser.add_argument("--region", default="assam_guwahati_pilot", help="Region ID in data.yaml")
    parser.add_argument("--event", default="assam_2022_06", help="Event ID for the selected region")
    parser.add_argument(
        "--output-json",
        default="reports/pilot_inventory.json",
        help="Output path for JSON metadata inventory",
    )
    parser.add_argument(
        "--output-md",
        default="reports/data_quality_phase0.md",
        help="Output path for Markdown data quality report",
    )
    args = parser.parse_args()

    setup_logging(level="INFO", log_format="text")
    logger = get_logger("pilot_ingest")
    logger.info("Running pilot probe for region=%s event=%s", args.region, args.event)

    inventory = run_pilot_probe(args.region, args.event)

    out_json = PROJECT_ROOT / args.output_json
    out_md = PROJECT_ROOT / args.output_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    out_md.write_text(format_markdown_report(inventory), encoding="utf-8")

    logger.info(
        "Probe complete: %d/%d sources verified. Report written to %s",
        inventory["summary"]["verified_ok"],
        inventory["summary"]["total_sources"],
        out_md,
    )
    return 0 if inventory["summary"]["verified_ok"] == inventory["summary"]["total_sources"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
