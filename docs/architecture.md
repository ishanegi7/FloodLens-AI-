# FloodLens AI — System Architecture (Phase 0)

## 1. Architecture Style

**Modular monolith** — independently maintainable Python packages for ingestion, validation, preprocessing, feature engineering, modeling, evaluation, calibration, inference, and decision prioritization, served through a single FastAPI backend and backed by PostgreSQL + PostGIS (Phase 9) and a React + TypeScript + MapLibre GL JS frontend (Phase 10). No microservices are introduced in the initial build.

## 2. High-Level Data & ML Flow

```mermaid
flowchart TD
    subgraph Sources["External Open Data Sources"]
        GFM["Copernicus GFM (Sentinel-1 SAR, ~20 m)"]
        GPM["NASA GPM IMERG V07 (~0.1 deg, 30 min / daily)"]
        DEM["Copernicus DEM GLO-30 (~30 m)"]
        WC["ESA WorldCover 2021 v200 (~10 m)"]
        OSM["OpenStreetMap (Overpass / Geofabrik)"]
    end

    subgraph ETL["Data & Feature Pipeline (Phases 1-2)"]
        ING["src/data/ingestion/"]
        VAL["src/data/validation/ (schemas + quality masks)"]
        PRE["src/data/preprocessing/ (CRS + 500 m grid + tiling)"]
        FEAT["src/features/ (rainfall, terrain, landcover)"]
    end

    subgraph ML["Modeling & Evaluation (Phases 3-6)"]
        BASE["Classical Baselines (LR, RF, XGBoost)"]
        UNET["Lightweight U-Net (masked BCE + Dice)"]
        ADV["Optional Extensions (CNN-GRU, GraphSAGE)"]
        EVAL["Spatial & Temporal Holdout Evaluation"]
        CAL["Calibration (Temp Scaling / Isotonic)"]
    end

    subgraph Serve["Decision & Serving (Phases 7-10)"]
        EXP["src/decision/ (Exposure & R_i = P_i * E_i * S_i)"]
        API["FastAPI REST API (api/)"]
        DB["PostgreSQL + PostGIS (metadata + vectors)"]
        FS["File/Object Store (COGs / model artifacts)"]
        UI["React + TypeScript + MapLibre Dashboard"]
    end

    GFM & GPM & DEM & WC & OSM --> ING --> VAL --> PRE --> FEAT
    FEAT --> BASE & UNET & ADV
    BASE & UNET & ADV --> EVAL --> CAL
    CAL --> FS
    FS --> API
    EXP --> API
    DB <--> API
    API <--> UI
```

## 3. Key Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Target analysis grid | ~500 m in `EPSG:32646` (UTM 46N) | Manageable patch count for laptop CPU / Colab free GPU while preserving valley-scale morphology |
| Flood label resampling | `nearest` only + preserve `exclusion_mask` & `reference_water_mask` | Never interpolate binary/categorical satellite flood labels as continuous values |
| Rainfall resampling | `nearest` (explicit coarse-resolution caveat) | Avoids implying GPM (~10 km) provides independent 500 m rainfall variability |
| Raster storage | Local/object GeoTIFF files, referenced by path in PostGIS | Keeps database lean and fast for vector/metadata queries |
| Split strategy | Chronological event splits + spatial block holdout | Eliminates spatial and temporal leakage present in random pixel splits |
| Calibration split | Dedicated held-out calibration event/block | Never fit temperature scaling or isotonic regression on the final test set |
| Compute strategy | Local CPU (baselines, API, tests) + optional Google Colab GPU (U-Net) | No paid cloud GPU dependency |
| Dependency hygiene | Phase-gated installation in `requirements.txt` | Keeps local Python environment clean and reproducible |

## 4. Environment Reality Check (Observed 2026-12-23)

| Item | Observed Status | Implication |
|---|---|---|
| OS | Windows | Use `num_workers: 0` for PyTorch DataLoader locally; handle paths with `pathlib` |
| Python | 3.13.7 | Core ML/API packages already installed (`torch 2.8.0`, `xgboost 3.2.0`, `scikit-learn 1.9.0`, `fastapi 0.115.0`) |
| Node.js / npm | v24.14.0 / 11.9.0 | Ready for Phase 10 React + TypeScript frontend |
| Git | 2.52.0.windows.1 | Available |
| GPU (`nvidia-smi`) | Not available locally | CPU-only locally; run U-Net GPU training on Google Colab if needed |
| Docker | Not installed / not in PATH | Docker Compose files will be authored in Phase 11, with explicit local verification note until Docker Desktop is installed |
| Geospatial stack | Not yet installed | Install `rasterio`, `geopandas`, `shapely`, `pyproj`, `xarray`, `pystac-client`, `pandera` at Phase 1 start |
