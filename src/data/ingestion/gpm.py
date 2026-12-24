"""NASA GPM IMERG V07 precipitation ingestion module.

Queries NASA CMR public granule metadata for ``GPM_3IMERGDF`` (daily) or
``GPM_3IMERGHH`` (half-hourly) V07 products. Actual file downloads require a
free NASA Earthdata Login configured via ``.env``:
- ``EARTHDATA_TOKEN`` (Bearer token — preferred), OR
- ``EARTHDATA_USERNAME`` + ``EARTHDATA_PASSWORD``

If credentials are absent, this module does NOT fabricate rainfall data — it
saves the verified CMR granule inventory and returns
``status="skipped_missing_credentials"`` with clear setup instructions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.data.ingestion.base import (
    BaseIngestor,
    IngestionResult,
    download_file_atomic,
    validate_bbox,
)
from src.utils.logging import get_logger

logger = get_logger("data.ingestion.gpm")


class NASAGPMIngestor(BaseIngestor):
    """Ingests NASA GPM IMERG V07 precipitation granules via CMR & Earthdata."""

    source_name = "nasa_gpm_imerg"

    def search_granules(
        self,
        bbox: list[float],
        start: str,
        end: str,
        product: str = "final_daily",
        page_size: int = 20,
        timeout: int = 30,
    ) -> list[dict[str, Any]]:
        """Query NASA CMR for matching IMERG V07 granules."""
        validate_bbox(bbox)
        collection = self.source_config["collections"][product]
        params = {
            "short_name": collection,
            "version": self.source_config["version"],
            "bounding_box": ",".join(str(x) for x in bbox),
            "temporal": f"{start},{end}",
            "page_size": page_size,
        }
        resp = self.session.get(self.source_config["cmr_url"], params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("feed", {}).get("entry", [])

    @staticmethod
    def _extract_data_url(entry: dict[str, Any]) -> str | None:
        for link in entry.get("links", []):
            rel = link.get("rel", "")
            href = link.get("href", "")
            if rel.endswith("/data#") and href.startswith("https://") and href.endswith((".nc4", ".HDF5", ".h5")):
                return href
        return None

    def _configure_auth(self) -> str | None:
        """Configure Earthdata auth on ``self.session``. Returns auth mode or None."""
        load_dotenv()
        token = os.getenv("EARTHDATA_TOKEN", "").strip()
        user = os.getenv("EARTHDATA_USERNAME", "").strip()
        password = os.getenv("EARTHDATA_PASSWORD", "").strip()

        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
            return "bearer_token"
        if user and password:
            self.session.auth = (user, password)
            return "basic_auth"
        return None

    def ingest(
        self,
        region_id: str,
        bbox: list[float],
        event_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        overwrite: bool = False,
        product: str = "final_daily",
        max_granules: int = 10,
    ) -> IngestionResult:
        validate_bbox(bbox)
        if not start or not end:
            raise ValueError("GPM IMERG ingestion requires both start and end timestamps.")

        ev = event_id or f"{start[:10]}_{end[:10]}"
        out_dir = self.raw_data_root / self.source_name / region_id / ev
        out_dir.mkdir(parents=True, exist_ok=True)
        collection = self.source_config["collections"][product]
        version = self.source_config["version"]

        result = IngestionResult(
            source=self.source_name,
            status="failed",
            region_id=region_id,
            event_id=ev,
            bbox_epsg4326=bbox,
            output_dir=str(out_dir),
            dataset_version=f"{collection}.v{version}",
            license=self.source_config.get("license"),
            metadata={
                "collection": collection,
                "version": version,
                "native_resolution_deg": self.source_config.get("native_resolution_deg", 0.1),
                "event_window": {"start": start, "end": end},
            },
        )

        try:
            entries = self.search_granules(bbox=bbox, start=start, end=end, product=product, page_size=max_granules)
        except Exception as exc:
            msg = f"NASA CMR metadata query failed: {exc}"
            logger.error(msg)
            result.errors.append(msg)
            result.save_metadata()
            return result

        result.metadata["granules_found"] = len(entries)
        result.metadata["granule_titles"] = [e.get("title") for e in entries]
        result.metadata["granule_time_ranges"] = [
            {"start": e.get("time_start"), "end": e.get("time_end")} for e in entries
        ]

        if not entries:
            result.status = "no_data_found"
            result.save_metadata()
            return result

        auth_mode = self._configure_auth()
        if auth_mode is None:
            result.status = "skipped_missing_credentials"
            result.metadata["auth_instructions"] = (
                "Register free at https://urs.earthdata.nasa.gov/ and set EARTHDATA_TOKEN "
                "or EARTHDATA_USERNAME + EARTHDATA_PASSWORD in .env, then re-run ingestion."
            )
            logger.warning(
                "GPM CMR found %d granules for %s, but Earthdata credentials are missing; skipping downloads.",
                len(entries),
                ev,
            )
            result.save_metadata()
            return result

        result.metadata["auth_mode"] = auth_mode
        for entry in entries:
            data_url = self._extract_data_url(entry)
            if not data_url:
                result.errors.append(f"No direct HTTPS data link found for {entry.get('title')}")
                continue
            filename = Path(data_url.split("?")[0]).name
            dest = out_dir / filename
            try:
                info = download_file_atomic(
                    session=self.session,
                    url=data_url,
                    dest_path=dest,
                    timeout=180,
                    overwrite=overwrite,
                )
                info.update({"time_start": entry.get("time_start"), "time_end": entry.get("time_end")})
                result.files.append(info)
                logger.info("Downloaded GPM granule -> %s", dest)
            except Exception as exc:
                msg = f"Failed downloading {filename}: {exc}"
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
