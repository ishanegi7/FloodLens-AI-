# FloodLens AI — Phase 1 Data Ingestion & Quality Report

- **Generated (UTC):** 2026-12-23T16:24:50.190494+00:00
- **Study Region:** `assam_guwahati_pilot` — Brahmaputra Floodplain (Guwahati - Morigaon, Assam)
- **Bounding Box (EPSG:4326):** `[91.5, 26.05, 92.4, 26.45]`
- **Event Window:** `assam_2022_06` (2022-06-15T00:00:00Z → 2022-06-30T23:59:59Z)

## Source Ingestion Summary

| Source | Status | Files Saved | Errors | Notes |
|---|---|---:|---:|---|
| `copernicus_gfm` | `partial` | 3 | 2 | Failed clipping ENSEMBLE_FLOOD_20220630T234719_VV_AS020M_E039N024T3/ensemble_likelihood: Read failed. See previous exception for details.; Failed clipping ENSEMBLE_FLOOD_20220630T234719_VV_AS020M_E039N024T3/reference_water_mask: Read failed. See previous exception for details. |
| `nasa_gpm_imerg` | `skipped_missing_credentials` | 0 | 0 | Register free at https://urs.earthdata.nasa.gov/ and set EARTHDATA_TOKEN or EARTHDATA_USERNAME + EARTHDATA_PASSWORD in .env, then re-run ingestion. |
| `copernicus_dem` | `ok` | 2 | 0 | Copernicus Full, Free and Open (attribution required) |
| `esa_worldcover` | `ok` | 1 | 0 | CC-BY-4.0 |
| `openstreetmap` | `ok` | 3 | 0 | ODbL 1.0 (attribution required) |

## File-Level Quality Inspection

### `copernicus_gfm`

- `ensemble_flood_extent.tif`: `4639x2322` | CRS `EPSG:27703` | dtype `uint8` | nodata `255.0` | missing `0.00%` | range `[0.0, 1.0]` | bytes `188979`
- `exclusion_mask.tif`: `4639x2322` | CRS `EPSG:27703` | dtype `uint8` | nodata `255.0` | missing `0.00%` | range `[0.0, 1.0]` | bytes `694764`
- `advisory_flags.tif`: `4639x2322` | CRS `EPSG:27703` | dtype `uint8` | nodata `255.0` | missing `0.00%` | range `[0.0, 3.0]` | bytes `41952`

### `nasa_gpm_imerg`

_No local files downloaded for this source._

### `copernicus_dem`

- `Copernicus_DSM_COG_10_N26_00_E092_00_DEM_clipped.tif`: `1440x1440` | CRS `EPSG:4326` | dtype `float32` | nodata `None` | missing `0.00%` | range `[40.72297668457031, 743.2709350585938]` | bytes `5772233`
- `Copernicus_DSM_COG_10_N26_00_E091_00_DEM_clipped.tif`: `1800x1440` | CRS `EPSG:4326` | dtype `float32` | nodata `None` | missing `0.00%` | range `[39.01598358154297, 573.1655883789062]` | bytes `7822912`

### `esa_worldcover`

- `ESA_WorldCover_10m_2021_v200_N24E090_clipped.tif`: `10800x4800` | CRS `EPSG:4326` | dtype `uint8` | nodata `0.0` | missing `0.00%` | range `[10.0, 90.0]` | bytes `2719204`

### `openstreetmap`

- `roads.geojson`: `1899` features | geometries `{'LineString': 1899}` | invalid `0` | bytes `1748214`
- `waterways.geojson`: `182` features | geometries `{'LineString': 182}` | invalid `0` | bytes `522382`
- `critical_amenities.geojson`: `453` features | geometries `{'Point': 393, 'Polygon': 60}` | invalid `0` | bytes `167836`
