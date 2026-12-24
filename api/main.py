"""FloodLens AI FastAPI application (Phase 0 foundation).

Exposes ``/api/v1/health`` and read-only metadata endpoints driven directly
from ``configs/``. Prediction endpoints will be added in Phase 8 once trained
model artifacts exist — no fabricated predictions are served.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.utils.config import load_all_configs
from src.utils.logging import setup_logging
from src.utils.reproducibility import get_runtime_metadata


class HealthResponse(BaseModel):
    """Response schema for the health check endpoint."""

    status: str
    app_name: str
    version: str
    phase: str
    timestamp: str
    models_trained: bool
    runtime: dict[str, Any]


def create_app() -> FastAPI:
    """Application factory for the FloodLens AI REST API."""
    configs = load_all_configs()
    app_cfg = configs["app"]
    log_cfg = app_cfg.get("logging", {})
    logger = setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_format=log_cfg.get("format", "json"),
    )

    api_prefix = app_cfg.get("api_prefix", "/api/v1")
    application = FastAPI(
        title=app_cfg.get("name", "FloodLens AI"),
        version=app_cfg.get("version", "0.1.0"),
        description=app_cfg.get("description", ""),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get(f"{api_prefix}/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Return application health and honest model-readiness status."""
        return HealthResponse(
            status="ok",
            app_name=app_cfg.get("name", "FloodLens AI"),
            version=app_cfg.get("version", "0.1.0"),
            phase=app_cfg.get("phase", "phase_0_foundation"),
            timestamp=datetime.now(timezone.utc).isoformat(),
            models_trained=False,
            runtime=get_runtime_metadata(),
        )

    @application.get(f"{api_prefix}/regions", tags=["metadata"])
    def list_regions() -> dict[str, Any]:
        """Return configured study regions from ``configs/data.yaml``."""
        regions = configs["data"].get("study_regions", {})
        return {"count": len(regions), "regions": list(regions.values())}

    logger.info("FloodLens AI Phase 0 API initialized (no models trained yet).")
    return application


app = create_app()
