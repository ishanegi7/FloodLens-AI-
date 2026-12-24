# Pilot Study Region & Data Acquisition Plan

## 1. Selected Pilot Region

**Primary Pilot: `assam_guwahati_pilot` — Brahmaputra Floodplain (Guwahati – Morigaon, Assam, India)**

- **Bounding Box (EPSG:4326):** `[91.50, 26.05, 92.40, 26.45]` (~90 km × 45 km, ~4,050 km²)
- **Projected Analysis CRS:** `EPSG:32646` (WGS 84 / UTM Zone 46N)
- **Target Analysis Grid:** ~500 m × 500 m (~180 × 90 cells ≈ 16,200 cells per event snapshot)
- **Why this region?**
  1. **Recurring monsoon flooding:** Annual major events (2022, 2023, 2024) enable strict **chronological event-based splits** without temporal leakage.
  2. **Terrain diversity:** Flat alluvial Brahmaputra floodplain adjacent to Shillong plateau hills makes elevation, slope, and local relief physically informative.
  3. **Land-cover diversity:** Urban core (Guwahati), agriculture, wetlands, permanent braided river channel, and forested hills.
  4. **Infrastructure richness:** Dense OSM road network and building footprints for Phase 7 exposure prioritization.
  5. **Manageable size:** Fits in a small number of COG tiles — suitable for laptop CPU baselines and free Colab GPU U-Net training.

**Secondary Future Holdout: `sylhet_secondary` — Sylhet Basin, Bangladesh** (`[91.60, 24.65, 92.25, 25.15]`) reserved for out-of-region geographic generalization tests after the Assam pilot pipeline passes.

## 2. Candidate Chronological Event Splits (to verify against live GFM items)

| Event ID | Window (UTC) | Planned Split Role | Notes |
|---|---|---|---|
| `assam_2022_06` | 2022-06-15 to 2022-06-30 | `train` | Major monsoon inundation peak |
| `assam_2023_08` | 2023-08-20 to 2023-09-05 | `val` / `calibration` | Separate year; also partitioned by spatial block if more events added |
| `assam_2024_07` | 2024-07-01 to 2024-07-15 | `test` | Strictly held out until final evaluation |

> **Important:** Exact Sentinel-1 overpass timestamps inside these windows must be confirmed via the live Copernicus GFM STAC query (`scripts/pilot_ingest.py`) before locking training events.

## 3. Verified Data Sources, Access & Licences

| Source | Official Endpoint / Product | Native Res. | Auth Required | Licence / Attribution |
|---|---|---|---|---|
| **Copernicus GFM** | STAC `https://stac.eodc.eu/api/v1`, collection `GFM` (archive starts **2015-01-01**). Key assets: `ensemble_flood_extent`, `ensemble_water_extent`, `ensemble_likelihood`, `reference_water_mask`, `exclusion_mask`, `advisory_flags`. | ~20 m (Sentinel-1 SAR GRD) | No | Copernicus Full, Free & Open (credit EU Copernicus / CEMS) |
| **NASA GPM IMERG V07** | CMR `https://cmr.earthdata.nasa.gov/search/granules.json`; `GPM_3IMERGHH` (30-min) & `GPM_3IMERGDF` (daily) Final Run V07 (~3.5-month latency). | 0.1° (~10 km) | **Yes** (free Earthdata Login) | NASA Earthdata Open Data |
| **Copernicus DEM GLO-30** | AWS S3 public bucket `s3://copernicus-dem-30m` (COG folders `Copernicus_DSM_COG_10_*_DEM`) or Planetary Computer STAC `cop-dem-glo-30`. | ~30 m | No | Copernicus Full, Free & Open |
| **ESA WorldCover 2021 v200** | AWS S3 public bucket `s3://esa-worldcover` (COG tiles, v200 = 2021) or Planetary Computer STAC `esa-worldcover`. | 10 m | No | CC-BY-4.0 |
| **OpenStreetMap** | Overpass API `https://overpass-api.de/api/interpreter` (pilot bbox) or Geofabrik PBF extract (`north-eastern-zone-latest.osm.pbf`). | Vector | No | ODbL 1.0 (`© OpenStreetMap contributors`) |

## 4. Key Data Availability & Quality Risks

1. **Sentinel-1 revisit vs peak flood timing:** S1A/S1B pass over a given point roughly every 6–12 days (note: Sentinel-1B failed in Dec 2021, so 2022–2024 revisit is typically ~12 days). A snapshot may capture rising or receding water rather than the absolute peak.
2. **SAR exclusion mask in dense urban areas:** Double-bounce radar backscatter reduces flood detection reliability inside dense Guwahati streets. `exclusion_mask` pixels must be masked out (`label_valid=False`), **never** labeled `0` (non-flooded).
3. **Coarse rainfall vs fine terrain:** GPM IMERG (~10 km) yields only ~9 × 5 native rainfall cells across the pilot bbox. Models will rely on spatial context from DEM/WorldCover plus temporal rainfall accumulation across events.
4. **NASA Earthdata credentials:** Automated GPM IMERG downloads fail without a registered Earthdata profile (`.env` or `.netrc`).
5. **OSM completeness bias:** Building footprint coverage is typically much denser in Guwahati city than in rural Morigaon villages; exposure summaries must explicitly report OSM completeness caveats.
6. **Temporal mismatch:** ESA WorldCover v200 reflects **2021** land cover; urbanization occurring in 2022–2024 is not captured.
7. **Copernicus DEM is a DSM:** Includes tree canopy and building heights rather than bare-earth DTM; local elevation can be biased in forested/urban cells.

## 5. Minimal Pilot Acquisition Budget (Estimated)

- **GFM (1–3 event overpasses, bbox-clipped COG reads):** ~5–30 MB
- **DEM GLO-30 (1–2 tiles covering N26 E091–E092):** ~50–100 MB (or clipped via `/vsicurl/`)
- **WorldCover 2021 v200 (1 tile covering N24–N27 E090–E093):** ~150–300 MB (or clipped via `/vsicurl/`)
- **GPM IMERG V07 (3–7 days antecedent half-hourly/daily subset):** ~10–40 MB via subsetter
- **OSM (pilot bbox roads + hospitals/schools/buildings sample):** ~5–25 MB via Overpass (or Geofabrik regional extract)
