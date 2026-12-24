"""Dataset and feature schema validation for FloodLens AI.

Defines expected metadata and raster/tabular contracts so invalid or corrupted
inputs are caught early before entering preprocessing or model training.
"""

from __future__ import annotations

from typing import Any

REQUIRED_INGESTION_METADATA_KEYS = (
    "source",
    "status",
    "region_id",
    "bbox_epsg4326",
    "output_dir",
    "acquisition_timestamp",
    "files",
    "metadata",
    "errors",
)

VALID_INGESTION_STATUSES = {
    "ok",
    "partial",
    "skipped_missing_credentials",
    "no_data_found",
    "failed",
}


def validate_ingestion_metadata(payload: dict[str, Any]) -> list[str]:
    """Validate an ingestion ``metadata.json`` payload.

    Returns a list of error strings (empty list means valid).
    """
    errors: list[str] = []
    for key in REQUIRED_INGESTION_METADATA_KEYS:
        if key not in payload:
            errors.append(f"Missing required metadata key: '{key}'")

    status = payload.get("status")
    if status not in VALID_INGESTION_STATUSES:
        errors.append(f"Invalid ingestion status '{status}'. Expected one of {sorted(VALID_INGESTION_STATUSES)}")

    bbox = payload.get("bbox_epsg4326")
    if not isinstance(bbox, list) or len(bbox) != 4:
        errors.append(f"Invalid bbox_epsg4326: expected 4-element list, got {bbox!r}")
    else:
        min_lon, min_lat, max_lon, max_lat = bbox
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            errors.append(f"Out-of-range bbox_epsg4326: {bbox}")

    if not isinstance(payload.get("files", []), list):
        errors.append("'files' must be a list")
    if not isinstance(payload.get("errors", []), list):
        errors.append("'errors' must be a list")

    return errors


def build_training_sample_schema() -> Any:
    """Return a Pandera schema for aligned tabular training samples (Phase 2+).

    Uses lazy Pandera import so Phase 0/1 utilities stay usable in minimal envs.
    """
    import pandera.pandas as pa

    return pa.DataFrameSchema(
        {
            "sample_id": pa.Column(str, nullable=False, unique=True),
            "event_id": pa.Column(str, nullable=False),
            "region_id": pa.Column(str, nullable=False),
            "spatial_block_id": pa.Column(str, nullable=False),
            "observation_timestamp": pa.Column(str, nullable=False),
            "elevation": pa.Column(float, nullable=True),
            "slope": pa.Column(float, pa.Check.greater_than_or_equal_to(0.0), nullable=True),
            "builtup_fraction": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=True),
            "vegetation_fraction": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=True),
            "water_fraction": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=True),
            "flood_label": pa.Column(int, pa.Check.isin([0, 1]), nullable=True),
            "label_valid": pa.Column(bool, nullable=False),
        },
        strict=False,
        coerce=False,
    )
