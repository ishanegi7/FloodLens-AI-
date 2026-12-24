"""Shared interface and helpers for FloodLens AI data ingestion modules.

Provides:
- ``IngestionResult`` dataclass recording provenance, checksums, and status.
- ``BaseIngestor`` abstract interface ensuring consistent source modules.
- Retryable HTTP session, SHA-256 checksums, atomic file downloads, and
  duplicate-download avoidance.
- Bbox-clipped Cloud-Optimized GeoTIFF (COG) extraction via Rasterio so we
  never pull entire global tiles when only a pilot region is needed.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.utils.logging import get_logger

logger = get_logger("data.ingestion.base")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_http_session(
    retries: int = 3,
    backoff_factor: float = 0.75,
    user_agent: str = "FloodLens-AI/0.1 (geospatial-ml-pipeline)",
) -> requests.Session:
    """Create a retry-enabled HTTP session for resilient downloads."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD", "POST"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": user_agent})
    return session


def download_file_atomic(
    session: requests.Session,
    url: str,
    dest_path: Path,
    timeout: int = 120,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream-download a file atomically with duplicate skip and checksum.

    Returns a dictionary containing ``path``, ``bytes``, ``sha256``, and
    ``skipped`` flags.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
        logger.info("Skipping existing file: %s", dest_path)
        return {
            "path": str(dest_path),
            "bytes": dest_path.stat().st_size,
            "sha256": sha256_file(dest_path),
            "skipped": True,
            "url": url,
        }

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with session.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
        if tmp_path.stat().st_size == 0:
            raise ValueError(f"Downloaded file is empty: {url}")
        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "path": str(dest_path),
        "bytes": dest_path.stat().st_size,
        "sha256": sha256_file(dest_path),
        "skipped": False,
        "url": url,
    }


def clip_remote_cog_to_bbox(
    href: str,
    bbox_wgs84: list[float],
    dest_path: Path,
    overwrite: bool = False,
    nodata_override: float | int | None = None,
) -> dict[str, Any]:
    """Read a bounding-box window from a remote COG and save as compressed GeoTIFF.

    Avoids downloading massive multi-hundred-MB tiles when only a compact study
    area is required. Transforms ``bbox_wgs84`` into the source raster's CRS
    before window calculation.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
        logger.info("Skipping existing clipped COG: %s", dest_path)
        return {
            "path": str(dest_path),
            "bytes": dest_path.stat().st_size,
            "sha256": sha256_file(dest_path),
            "skipped": True,
            "source_href": href,
        }

    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff,.TIFF",
        "GDAL_HTTP_TIMEOUT": "30",
        "GDAL_HTTP_MAX_RETRY": "2",
        "GDAL_HTTP_RETRY_DELAY": "2",
    }

    with rasterio.Env(**env_opts):
        with rasterio.open(href) as src:
            min_lon, min_lat, max_lon, max_lat = bbox_wgs84
            left, bottom, right, top = transform_bounds(
                "EPSG:4326", src.crs, min_lon, min_lat, max_lon, max_lat
            )
            window = from_bounds(left, bottom, right, top, transform=src.transform)
            window = window.round_offsets().round_lengths()
            # Clip window to raster dimensions
            full = rasterio.windows.Window(0, 0, src.width, src.height)
            clipped = window.intersection(full)
            if clipped.width <= 0 or clipped.height <= 0:
                raise ValueError(f"Requested bbox {bbox_wgs84} does not intersect {href}")

            data = src.read(window=clipped)
            transform = src.window_transform(clipped)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                height=int(clipped.height),
                width=int(clipped.width),
                transform=transform,
                compress="deflate",
                tiled=True,
                blockxsize=256 if clipped.width >= 256 else 16 * max(1, int(clipped.width // 16)),
                blockysize=256 if clipped.height >= 256 else 16 * max(1, int(clipped.height // 16)),
            )
            if nodata_override is not None:
                profile["nodata"] = nodata_override

            tmp_path = dest_path.with_suffix(".tif.part")
            try:
                with rasterio.open(tmp_path, "w", **profile) as dst:
                    dst.write(data)
                tmp_path.replace(dest_path)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise

    return {
        "path": str(dest_path),
        "bytes": dest_path.stat().st_size,
        "sha256": sha256_file(dest_path),
        "skipped": False,
        "source_href": href,
        "width": int(clipped.width),
        "height": int(clipped.height),
        "crs": str(src.crs),
        "dtype": str(data.dtype),
    }


def validate_bbox(bbox: list[float]) -> None:
    """Validate EPSG:4326 bounding box ordering and ranges."""
    if len(bbox) != 4:
        raise ValueError(f"Expected 4-element bbox [min_lon, min_lat, max_lon, max_lat], got {bbox}")
    min_lon, min_lat, max_lon, max_lat = bbox
    if not (-180.0 <= min_lon < max_lon <= 180.0):
        raise ValueError(f"Invalid longitude bounds in bbox: {bbox}")
    if not (-90.0 <= min_lat < max_lat <= 90.0):
        raise ValueError(f"Invalid latitude bounds in bbox: {bbox}")


@dataclass
class IngestionResult:
    """Standardized metadata output from every ingestion module."""

    source: str
    status: str  # "ok", "partial", "skipped_missing_credentials", "no_data_found", "failed"
    region_id: str
    event_id: str | None
    bbox_epsg4326: list[float]
    output_dir: str
    acquisition_timestamp: str = field(default_factory=utc_now_iso)
    dataset_version: str | None = None
    license: str | None = None
    files: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_metadata(self, filename: str = "metadata.json") -> Path:
        out_path = Path(self.output_dir) / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path


class BaseIngestor(ABC):
    """Abstract base class for FloodLens AI data ingestion modules."""

    source_name: str

    def __init__(self, source_config: dict[str, Any], raw_data_root: Path) -> None:
        self.source_config = source_config
        self.raw_data_root = Path(raw_data_root)
        self.session = build_http_session()

    @abstractmethod
    def ingest(
        self,
        region_id: str,
        bbox: list[float],
        event_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        overwrite: bool = False,
    ) -> IngestionResult:
        """Fetch, clip (if raster), validate, and persist metadata for this source."""
