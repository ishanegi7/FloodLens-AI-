# FloodLens AI

**Spatiotemporal Flood Intelligence and Infrastructure Risk Prioritization System**

FloodLens AI is an end-to-end geospatial machine learning decision-support platform that combines satellite-derived flood observations, historical precipitation, digital elevation models, land cover, and OpenStreetMap infrastructure data to estimate calibrated flood susceptibility and rank potentially exposed infrastructure for inspection.

> **Current Status:** **Phase 0 (Foundation & Pilot Planning)** — repository scaffold, configuration templates, structured logging, reproducibility utilities, FastAPI health endpoint, architecture documentation, and pilot data-source probe script are in place. **No models have been trained yet, and no fabricated predictions or metrics are included.**

## Non-Objectives & Limitations

- Does **not** replace official flood warning systems or automatically trigger evacuations.
- Estimates relative **flood susceptibility** \(P(Y=1 \mid X)\) from satellite-observed flood labels under valid viewing conditions — not guaranteed flood depth or exact ground-truth inundation.
- NASA GPM IMERG precipitation has ~0.1° (~10 km) native resolution; resampling to the ~500 m analysis grid does not produce independent fine-scale rainfall observations.
- Infrastructure priority scores (\(R_i = P_i \times E_i \times S_i\)) are configurable decision-support heuristics, not validated economic-loss estimates.

## Repository Structure

```text
FloodLens-AI/
├── configs/                # YAML configs (app, data, training, models)
├── data/                   # raw/, interim/, processed/, sample/ (gitignored)
├── notebooks/              # Exploration notebooks (no core logic duplicated)
├── src/
│   ├── data/               # ingestion/, validation/, preprocessing/
│   ├── features/           # rainfall, terrain, landcover, infrastructure
│   ├── models/             # baseline, unet, cnn_gru, gnn
│   ├── training/           # Independent training entry points
│   ├── evaluation/         # metrics, spatial/temporal splits, calibration, ablation
│   ├── inference/          # predictor, raster_output
│   ├── decision/           # exposure, prioritization
│   └── utils/              # config, logging, reproducibility
├── api/                    # FastAPI app, routes, schemas, services
├── frontend/               # React + TypeScript + MapLibre dashboard (Phase 10)
├── database/               # PostgreSQL + PostGIS schema & migrations (Phase 9)
├── deployment/             # Dockerfiles & docker-compose.yml (Phase 11)
├── tests/                  # unit/, integration/, ml/
├── reports/                # experiments/, figures/, data quality reports
├── scripts/                # CLI helpers (pilot_ingest.py, etc.)
└── docs/                   # architecture, roadmap, data acquisition plan
```

## Quick Start (Phase 0)

1. **Create a virtual environment (recommended) or use Python 3.11+:**

   ```powershell
   python --version   # Verified with Python 3.13.7
   pip install -r requirements.txt
   ```

2. **Copy environment template:**

   ```powershell
   Copy-Item .env.example .env
   ```

   *(Register a free NASA Earthdata account later for Phase 1 GPM IMERG downloads.)*

3. **Run unit tests:**

   ```powershell
   pytest
   ```

4. **Start the Phase 0 API server:**

   ```powershell
   uvicorn api.main:app --reload
   ```

   Open `http://127.0.0.1:8000/docs` or query `GET /api/v1/health` and `GET /api/v1/regions`.

5. **Probe real pilot data sources (requires internet access):**

   ```powershell
   python scripts/pilot_ingest.py --region assam_guwahati_pilot --event assam_2022_06
   ```

   This verifies real STAC/CMR/S3/Overpass metadata overlap without fabricating data and writes a JSON inventory + Markdown report under `reports/`.

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Implementation Roadmap & Phase 0 Checklist](docs/roadmap.md)
- [Pilot Study Region & Data Acquisition Plan](docs/data_acquisition_plan.md)
