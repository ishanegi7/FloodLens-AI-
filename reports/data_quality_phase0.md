# FloodLens AI — Phase 0 Pilot Data Quality & Availability Report

- **Generated (UTC):** 2026-12-23T15:22:22.210210+00:00
- **Study Region:** `assam_guwahati_pilot` — Brahmaputra Floodplain (Guwahati - Morigaon, Assam)
- **Bounding Box (EPSG:4326):** `[91.5, 26.05, 92.4, 26.45]`
- **Event Window:** `assam_2022_06` (2022-06-15T00:00:00Z → 2022-06-30T23:59:59Z)
- **Verified Sources:** 5 / 5

| Source | Status | Endpoint | Details / Error |
|---|---|---|---|
| `copernicus_gfm` | `ok` | `https://stac.eodc.eu/api/v1/search` | {"items_found": 10, "sample_timestamps": ["2022-06-30T23:47:44Z", "2022-06-30T23:47:19Z", "2022-06-30T23:46:54Z", "2022-06-29T00:03:43Z", "2022-06-29T00:03:18Z"], "sample_asset_keys": ["advisory_flags", "dlr_flood_extent", "dlr_likelihood", "ensemble_flood_extent", "ensemble_likelihood", "ensemble_water_extent", "exclusion_mask", "list_flood_extent", "list_likelihood", "reference_water_mask", "thumbnail", "tilejson", "tuw_flood_extent", "tuw_likelihood"], "auth_required": false} |
| `nasa_gpm_imerg` | `ok` | `https://cmr.earthdata.nasa.gov/search/granules.json` | {"collection": "GPM_3IMERGDF v07", "granules_found": 10, "sample_titles": ["GPM_3IMERGDF.07:3B-DAY.MS.MRG.3IMERG.20220615-S000000-E235959.V07B.nc4", "GPM_3IMERGDF.07:3B-DAY.MS.MRG.3IMERG.20220616-S000000-E235959.V07B.nc4", "GPM_3IMERGDF.07:3B-DAY.MS.MRG.3IMERG.20220617-S000000-E235959.V07B.nc4"], "auth_required_for_download": true} |
| `copernicus_dem` | `ok` | `https://planetarycomputer.microsoft.com/api/stac/v1/search` | {"collection": "cop-dem-glo-30", "tiles_found": 2, "sample_item_ids": ["Copernicus_DSM_COG_10_N26_00_E092_00_DEM", "Copernicus_DSM_COG_10_N26_00_E091_00_DEM"], "auth_required": false} |
| `esa_worldcover` | `ok` | `https://planetarycomputer.microsoft.com/api/stac/v1/search` | {"collection": "esa-worldcover", "tiles_found": 2, "sample_item_ids": ["ESA_WorldCover_10m_2021_v200_N24E090", "ESA_WorldCover_10m_2020_v100_N24E090"], "auth_required": false} |
| `openstreetmap` | `ok` | `https://overpass-api.de/api/interpreter` | {"major_road_counts": {"nodes": "0", "ways": "1002", "relations": "0", "total": "1002"}, "auth_required": false} |

> Note: `unreachable` indicates the current execution environment could not reach the live endpoint (for example, offline sandbox or network outage). It does **not** mean the dataset is missing or fabricated.
