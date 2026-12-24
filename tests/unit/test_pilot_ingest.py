"""Unit tests for pilot_ingest probe logic using mocked HTTP responses."""

from __future__ import annotations

from unittest.mock import MagicMock

import requests

from scripts.pilot_ingest import (
    format_markdown_report,
    probe_copernicus_gfm,
    probe_nasa_gpm_cmr,
)


def test_probe_copernicus_gfm_parses_stac_response() -> None:
    session = MagicMock(spec=requests.Session)
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "features": [
            {
                "properties": {"datetime": "2022-06-20T12:00:00Z"},
                "assets": {"ensemble_flood_extent": {}, "exclusion_mask": {}},
            }
        ]
    }
    session.post.return_value = mock_resp

    res = probe_copernicus_gfm(
        session,
        {"stac_url": "https://stac.eodc.eu/api/v1", "collection": "GFM"},
        [91.5, 26.05, 92.4, 26.45],
        "2022-06-15T00:00:00Z",
        "2022-06-30T23:59:59Z",
    )
    assert res["status"] == "ok"
    assert res["items_found"] == 1
    assert "ensemble_flood_extent" in res["sample_asset_keys"]


def test_probe_nasa_gpm_handles_network_failure_honestly() -> None:
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.ConnectionError("offline")

    res = probe_nasa_gpm_cmr(
        session,
        {
            "cmr_url": "https://cmr.earthdata.nasa.gov/search/granules.json",
            "collections": {"final_daily": "GPM_3IMERGDF"},
            "version": "07",
        },
        [91.5, 26.05, 92.4, 26.45],
        "2022-06-15T00:00:00Z",
        "2022-06-30T23:59:59Z",
    )
    assert res["status"] == "unreachable"
    assert "offline" in res["error"]

    report = format_markdown_report(
        {
            "generated_at": "2026-12-23T00:00:00+00:00",
            "region_id": "assam_guwahati_pilot",
            "region_name": "Assam Pilot",
            "bbox_epsg4326": [91.5, 26.05, 92.4, 26.45],
            "event_id": "assam_2022_06",
            "event_window_utc": {"start": "2022-06-15T00:00:00Z", "end": "2022-06-30T23:59:59Z"},
            "summary": {"total_sources": 1, "verified_ok": 0, "unreachable_or_empty": 1},
            "sources": [res],
        }
    )
    assert "0 / 1" in report
    assert "unreachable" in report
