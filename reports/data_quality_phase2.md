# FloodLens AI — Phase 2 Geospatial Processing & Feature Quality Report

- **Generated (UTC):** 2026-12-23T17:01:09.087495+00:00
- **Dataset Version:** `assam_guwahati_pilot_assam_2022_06_500m_v1`
- **Grid:** `EPSG:32646`, `500 m`, `182 × 91` = `16,562` cells
- **GFM Observation Timestamp:** `2022-06-30T23:47:19Z` (`ENSEMBLE_FLOOD_20220630T234719_VV_AS020M_E039N024T3`)
- **Rainfall Status:** `available=False` — No local GPM IMERG NetCDF files found (Earthdata credentials required for download).

## Masking & Class Balance Summary

- Total grid cells: **16,562**
- Raw observed cells (GFM `0`/`1`): **16,498**
- Masked by SAR `exclusion_mask`: **7,203**
- Masked by permanent water (`esa_worldcover_water_fraction<=0.5`): **1,621**
- Masked by border missing predictor features: **108**
- **Valid labeled cells:** **7,566** (45.7%)
  - Flooded (`1`): **1,623** (21.45%)
  - Non-flooded (`0`): **5,943** (78.55%)

## Engineered Features

| Feature | Missing % | Min | Max | Mean | Std | Units |
|---|---:|---:|---:|---:|---:|---|
| `elevation` | 3.87% | 40.4504 | 685.3798 | 80.6514 | 73.7852 | meters (Copernicus DEM GLO-30 DSM above EGM2008 geoid) |
| `slope` | 3.87% | 0.0 | 37.2642 | 1.3412 | 2.7889 | degrees |
| `local_relief` | 3.87% | 0.0 | 574.1984 | 22.1022 | 54.8732 | meters (elevation minus local 5x5 minimum) |
| `relative_elevation` | 3.87% | -93.6138 | 350.2751 | 1.5611 | 22.0785 | meters (elevation minus local 5x5 mean) |
| `terrain_curvature` | 3.87% | -0.0044 | 0.0012 | -0.0 | 0.0002 | 1/meters (discrete Laplacian of elevation) |
| `builtup_fraction` | 2.05% | 0.0 | 0.9831 | 0.0488 | 0.1331 | fraction [0, 1] of 10 m ESA WorldCover pixels in codes [50] |
| `vegetation_fraction` | 2.05% | 0.0 | 1.0 | 0.8333 | 0.3038 | fraction [0, 1] of 10 m ESA WorldCover pixels in codes [10, 20, 30, 40, 90, 95, 100] |
| `cropland_fraction` | 2.05% | 0.0 | 1.0 | 0.4048 | 0.358 | fraction [0, 1] of 10 m ESA WorldCover pixels in codes [40] |
| `wetland_fraction` | 2.05% | 0.0 | 0.9279 | 0.0031 | 0.0307 | fraction [0, 1] of 10 m ESA WorldCover pixels in codes [90] |
| `water_fraction` | 2.05% | 0.0 | 1.0 | 0.1112 | 0.2877 | fraction [0, 1] of 10 m ESA WorldCover pixels in codes [80] |
| `bare_land_fraction` | 2.05% | 0.0 | 0.492 | 0.0066 | 0.0223 | fraction [0, 1] of 10 m ESA WorldCover pixels in codes [60] |
| `road_density_km_per_km2` | 0.00% | 0.0 | 13.317 | 0.5026 | 1.1797 | km of mapped OSM major roads per km² cell |
| `amenity_count_in_cell` | 0.00% | 0.0 | 15.0 | 0.0274 | 0.3197 | count of mapped OSM critical amenities (hospitals/schools/clinics/fire stations) |
| `distance_to_waterway_m` | 0.00% | 0.0 | 12020.8154 | 1702.4633 | 1604.0066 | meters to nearest mapped OSM river/canal/stream centerline |
| `rainfall_24h` | 100.00% | — | — | — | — | mm (GPM IMERG V07 24h causal accumulation; native ~0.1 deg) |
| `rainfall_48h` | 100.00% | — | — | — | — | mm (GPM IMERG V07 48h causal accumulation; native ~0.1 deg) |
| `rainfall_72h` | 100.00% | — | — | — | — | mm (GPM IMERG V07 72h causal accumulation; native ~0.1 deg) |
| `rainfall_max_intensity` | 100.00% | — | — | — | — | mm/day or mm/hr max causal intensity prior to observation |

## Automated Leakage & Schema Checks

- Invalid pixels never labeled `0`: **`True`**
- Valid labels strictly binary `{0, 1}`: **`True`**
- Pandera schema validation passed: **`True`**
- Macro spatial blocks created: **8** (`assam_guwahati_pilot_b0_0, assam_guwahati_pilot_b0_1, assam_guwahati_pilot_b0_2, assam_guwahati_pilot_b0_3, assam_guwahati_pilot_b1_0, assam_guwahati_pilot_b1_1, assam_guwahati_pilot_b1_2, assam_guwahati_pilot_b1_3`)

## Figures Generated

- `reports/figures/phase2_overview_map.png`
- `reports/figures/phase2_feature_distributions.png`
