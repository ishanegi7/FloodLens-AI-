"""Unit tests for the Phase 0 FastAPI foundation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


def test_health_endpoint_reports_honest_phase_zero_status() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "FloodLens AI"
    assert body["models_trained"] is False
    assert "python_version" in body["runtime"]


def test_regions_endpoint_matches_data_config() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/regions")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] >= 1
    ids = {r["region_id"] for r in body["regions"]}
    assert "assam_guwahati_pilot" in ids
