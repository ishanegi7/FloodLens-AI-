"""Unit tests for Phase 1 ingestion modules, validation, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.data.ingestion.base import (
    IngestionResult,
    download_file_atomic,
    sha256_file,
    validate_bbox,
)
from src.data.ingestion.copernicus import CopernicusGFMIngestor
from src.data.ingestion.gpm import NASAGPMIngestor
from src.data.ingestion.osm import _overpass_to_geojson
from src.data.validation.quality_checks import (
    format_phase1_quality_report,
    inspect_geojson,
    inspect_raster,
)
from src.data.validation.schema import validate_ingestion_metadata


def test_validate_bbox_rejects_invalid_bounds() -> None:
    validate_bbox([91.5, 26.05, 92.4, 26.45])
    with pytest.raises(ValueError, match="4-element"):
        validate_bbox([91.5, 26.05])
    with pytest.raises(ValueError, match="longitude"):
        validate_bbox([92.5, 26.05, 91.5, 26.45])
    with pytest.raises(ValueError, match="latitude"):
        validate_bbox([91.5, 95.0, 92.4, 96.0])


def test_download_file_atomic_writes_and_skips_duplicate(tmp_path: Path) -> None:
    session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    mock_resp.raise_for_status.return_value = None
    mock_resp.iter_content.return_value = [b"hello ", b"floodlens"]
    session.get.return_value = mock_resp

    dest = tmp_path / "sample.bin"
    first = download_file_atomic(session, "https://example.com/file.bin", dest)
    assert first["skipped"] is False
    assert first["bytes"] == len(b"hello floodlens")
    assert first["sha256"] == sha256_file(dest)

    second = download_file_atomic(session, "https://example.com/file.bin", dest)
    assert second["skipped"] is True
    assert session.get.call_count == 1


def test_validate_ingestion_metadata_contract(tmp_path: Path) -> None:
    res = IngestionResult(
        source="copernicus_dem",
        status="ok",
        region_id="assam_guwahati_pilot",
        event_id=None,
        bbox_epsg4326=[91.5, 26.05, 92.4, 26.45],
        output_dir=str(tmp_path),
    )
    meta_path = res.save_metadata()
    assert meta_path.exists()
    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    assert validate_ingestion_metadata(loaded) == []

    loaded["status"] = "fabricated"
    errors = validate_ingestion_metadata(loaded)
    assert any("Invalid ingestion status" in e for e in errors)


def test_gpm_ingestor_skips_without_credentials_honestly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("EARTHDATA_TOKEN", "EARTHDATA_USERNAME", "EARTHDATA_PASSWORD"):
        monkeypatch.delenv(var, raising=False)

    cfg = {
        "cmr_url": "https://cmr.earthdata.nasa.gov/search/granules.json",
        "collections": {"final_daily": "GPM_3IMERGDF"},
        "version": "07",
        "license": "NASA Earthdata Open Data",
    }
    ingestor = NASAGPMIngestor(cfg, raw_data_root=tmp_path)
    with patch.object(
        ingestor,
        "search_granules",
        return_value=[{"title": "GPM_20220615.nc4", "time_start": "2022-06-15T00:00:00Z", "time_end": "2022-06-15T23:59:59Z"}],
    ):
        res = ingestor.ingest(
            region_id="assam_guwahati_pilot",
            bbox=[91.5, 26.05, 92.4, 26.45],
            event_id="assam_2022_06",
            start="2022-06-15T00:00:00Z",
            end="2022-06-16T00:00:00Z",
        )
    assert res.status == "skipped_missing_credentials"
    assert res.files == []
    assert res.metadata["granules_found"] == 1
    assert (tmp_path / "nasa_gpm_imerg" / "assam_guwahati_pilot" / "assam_2022_06" / "metadata.json").exists()


def test_copernicus_gfm_handles_empty_search(tmp_path: Path) -> None:
    ingestor = CopernicusGFMIngestor(
        {"stac_url": "https://stac.eodc.eu/api/v1", "collection": "GFM", "license": "Copernicus Open"},
        raw_data_root=tmp_path,
    )
    with patch.object(ingestor, "search_items", return_value=[]):
        res = ingestor.ingest(
            region_id="assam_guwahati_pilot",
            bbox=[91.5, 26.05, 92.4, 26.45],
            event_id="assam_2022_06",
            start="2022-06-15T00:00:00Z",
            end="2022-06-16T00:00:00Z",
        )
    assert res.status == "no_data_found"
    assert validate_ingestion_metadata(res.to_dict()) == []


def test_overpass_to_geojson_and_inspect_geojson(tmp_path: Path) -> None:
    overpass_payload = {
        "elements": [
            {"type": "node", "id": 1, "lon": 91.75, "lat": 26.18, "tags": {"amenity": "hospital"}},
            {
                "type": "way",
                "id": 2,
                "geometry": [{"lon": 91.70, "lat": 26.10}, {"lon": 91.80, "lat": 26.20}],
                "tags": {"highway": "primary"},
            },
        ]
    }
    fc = _overpass_to_geojson(overpass_payload, layer_type="roads")
    assert len(fc["features"]) == 2
    assert fc["attribution"] == "© OpenStreetMap contributors (ODbL 1.0)"

    vec_path = tmp_path / "roads.geojson"
    vec_path.write_text(json.dumps(fc), encoding="utf-8")
    chk = inspect_geojson(vec_path)
    assert chk["valid"] is True
    assert chk["feature_count"] == 2
    assert chk["invalid_geometry_count"] == 0
    assert chk["geometry_types"] == {"Point": 1, "LineString": 1}

    report = format_phase1_quality_report(
        {
            "generated_at": "2026-12-23T00:00:00Z",
            "region_id": "assam_guwahati_pilot",
            "region_name": "Assam Pilot",
            "bbox_epsg4326": [91.5, 26.05, 92.4, 26.45],
            "event_id": "assam_2022_06",
            "event_window_utc": {"start": "2022-06-15T00:00:00Z", "end": "2022-06-30T23:59:59Z"},
            "sources": [{"source": "openstreetmap", "status": "ok", "files": [{"path": str(vec_path)}], "errors": []}],
        },
        {"openstreetmap": [chk]},
    )
    assert "roads.geojson" in report
    assert "2" in report


def test_inspect_raster_computes_real_mask_and_class_stats(tmp_path: Path) -> None:
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    arr = np.array([[0, 1, 255], [0, 0, 1]], dtype=np.uint8)
    tif_path = tmp_path / "flood_sample.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=2,
        width=3,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(91.5, 26.45, 0.01, 0.01),
        nodata=255,
    ) as dst:
        dst.write(arr, 1)

    chk = inspect_raster(tif_path)
    assert chk["valid"] is True
    assert chk["width"] == 3
    assert chk["height"] == 2
    assert chk["nodata"] == 255
    assert chk["stats"]["valid_pixel_count"] == 5
    assert chk["stats"]["invalid_pixel_count"] == 1
    assert chk["stats"]["value_counts"] == {"0": 3, "1": 2}

