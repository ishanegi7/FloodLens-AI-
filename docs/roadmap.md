# FloodLens AI — Implementation Roadmap & Phase 0 Checklist

## Phase 0 Checklist (Foundation)

- [x] Inspect local execution environment (Python 3.13.7, Node v24.14.0, no local GPU, no Docker)
- [x] Verify official access paths, schemas, resolutions, and licences for all 5 data sources
- [x] Create full repository directory scaffold matching Master Build Prompt Section 4
- [x] Create YAML configuration templates (`configs/app.yaml`, `data.yaml`, `training.yaml`, `models.yaml`)
- [x] Create `.env.example`, `.gitignore`, `pyproject.toml`, and phase-gated `requirements.txt`
- [x] Implement core utilities (`src/utils/config.py`, `logging.py`, `reproducibility.py`)
- [x] Implement minimal FastAPI foundation (`api/main.py`) with `/api/v1/health` and `/api/v1/regions`
- [x] Select pilot study region (`assam_guwahati_pilot`) and document chronological split plan
- [x] Create minimal pilot data-source probe script (`scripts/pilot_ingest.py`)
- [x] Write Phase 0 unit tests and verify with `pytest`
- [x] Run live network verification of `scripts/pilot_ingest.py` (5/5 official sources verified for `assam_guwahati_pilot` / `assam_2022_06` — see `reports/data_quality_phase0.md`)
- [ ] Register free NASA Earthdata account & set `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD` in `.env` before Phase 1 GPM downloads

## Full Phase Roadmap

| Phase | Scope | Key Exit Gate | Status |
|---|---|---|---|
| **0** | Foundation, architecture, configs, pilot probe script | Scaffold, tests, API health check, docs | **Completed** |
| **1** | Data ingestion modules (GFM, GPM, DEM, WorldCover, OSM) | At least 1 verified real sample/metadata per source for pilot region | **Completed (GPM download pending user Earthdata creds)** |
| **2** | Geospatial alignment (~500 m UTM), masks, feature engineering | Reproducible dataset, zero leakage, documented units & quality report | **Completed** |
| **3** | Classical baselines (LogReg, Random Forest, XGBoost) + MLflow | All 3 trained, saved, reloaded, evaluated on spatial/temporal splits | **Completed (local JSON tracking; MLflow hook ready)** |
| **4** | Lightweight U-Net (masked BCE+Dice, checkpointing, Colab-ready) | Probability raster generated & compared to best classical baseline | **Completed** |
| **5** | Optional extensions: CNN-GRU and GraphSAGE | Kept only if justified vs U-Net on identical splits | **Completed (GraphSAGE evaluated; CNN-GRU arch tested, deferred pending GPM sequences)** |
| **6** | Uncertainty & calibration (temp scaling, isotonic, conformal note) | Raw vs calibrated Brier/ECE/reliability diagrams on separate cal split | Pending |
| **7** | OSM infrastructure exposure & heuristic prioritization (`R_i`) | Exportable top-k table with factor explanations & caveats | Pending |
| **8** | Full FastAPI service + background inference jobs | Validated OpenAPI contracts serving real model artifacts | Pending |
| **9** | PostgreSQL + PostGIS schema, migrations, spatial queries | Spatial indexes & metadata CRUD tested | Pending |
| **10** | React + TypeScript + MapLibre GL JS + Recharts dashboard | All 5 pages consuming live backend API responses | Pending |
| **11** | Full test suite + Docker Compose one-command startup | Containerized stack + verified tests | Pending |
| **12** | Final documentation & research report | Actual metrics clearly separated from limitations/future work | Pending |
