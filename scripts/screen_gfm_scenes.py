"""Screen Copernicus GFM STAC items for real valid-pixel coverage in a pilot bbox.

Equi7 tiles always declare the full tile footprint as STAC geometry, so an
individual 25-second Sentinel-1 burst may be 100% nodata (255) inside the bbox.
This helper performs lightweight overview reads with short HTTP timeouts to
identify valid scenes containing actual flood observations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import get_study_region, load_yaml_config


def main() -> int:
    data_cfg = load_yaml_config("configs/data.yaml")
    region = get_study_region("assam_guwahati_pilot", data_cfg)
    bbox = region["bbox"]
    stac_url = f"{data_cfg['sources']['copernicus_gfm']['stac_url'].rstrip('/')}/search"

    resp = requests.post(
        stac_url,
        json={
            "collections": ["GFM"],
            "bbox": bbox,
            "datetime": "2022-06-15T00:00:00Z/2022-06-30T23:59:59Z",
            "limit": 30,
        },
        timeout=25,
    )
    resp.raise_for_status()
    feats = resp.json().get("features", [])
    print(f"Found {len(feats)} STAC items; screening overview pixels...", flush=True)

    env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_TIMEOUT": "20",
        "GDAL_HTTP_MAX_RETRY": "1",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff,.TIFF",
    }

    # First check all 23 bursts with 100x200 overview (very fast when valid)
    hits: list[dict] = []
    with rasterio.Env(**env):
        for f in feats:
            item_id = f["id"]
            href = f["assets"].get("ensemble_flood_extent", {}).get("href")
            if not href:
                continue
            try:
                with rasterio.open(href) as src:
                    lb = transform_bounds("EPSG:4326", src.crs, *bbox)
                    w = from_bounds(*lb, transform=src.transform).intersection(
                        rasterio.windows.Window(0, 0, src.width, src.height)
                    )
                    arr = src.read(1, window=w, out_shape=(100, 200))
                    nodata = src.nodata if src.nodata is not None else 255
                    valid = arr[arr != nodata]
                    valid_frac = float(valid.size / arr.size) if arr.size else 0.0
                    flood_px = int((valid == 1).sum())
                    nonflood_px = int((valid == 0).sum())
                    print(
                        f"{item_id} | valid={valid_frac:.3f} | flood={flood_px} | nonflood={nonflood_px}",
                        flush=True,
                    )
                    if valid_frac > 0.05:
                        hits.append(
                            {
                                "id": item_id,
                                "datetime": f["properties"].get("datetime"),
                                "valid_frac": round(valid_frac, 4),
                                "flood_px_overview": flood_px,
                                "nonflood_px_overview": nonflood_px,
                            }
                        )
            except Exception as exc:
                print(f"{item_id} | ERR: {exc}", flush=True)

    out_path = PROJECT_ROOT / "reports" / "gfm_screening_assam_2022_06.json"
    out_path.write_text(json.dumps(hits, indent=2), encoding="utf-8")
    print(f"Saved {len(hits)} valid scenes to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
