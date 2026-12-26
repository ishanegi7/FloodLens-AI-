# FloodLens AI — Phase 3 Classical ML Baseline Comparison

- **Generated (UTC):** 2026-12-23T17:20:09.886792+00:00
- **Dataset Version:** `assam_guwahati_pilot_assam_2022_06_500m_v1` (14 available features; rainfall excluded because GPM creds not configured)
- **Validation Strategy:** Strict East-West **spatial-block holdout** (zero random pixel splits):
  - Train (`4,296` valid cells, `703` flooded): `assam_guwahati_pilot_b0_0, assam_guwahati_pilot_b0_1, assam_guwahati_pilot_b0_2, assam_guwahati_pilot_b1_0, assam_guwahati_pilot_b1_1`
  - Val/Calibration (`1,023` valid cells, `295` flooded): `assam_guwahati_pilot_b1_2` *(used ONLY for threshold selection)*
  - Test (`2,247` valid cells, `625` flooded, pos rate `27.8%`): `assam_guwahati_pilot_b0_3, assam_guwahati_pilot_b1_3` *(strictly unseen)*
- **Best Baseline (by Test PR-AUC):** **`random_forest`**
- **Experiment Tracking:** Local JSON (`reports/experiments/phase3_baselines.json`); MLflow active: `False`

## Held-Out Spatial Test Metrics (Uncalibrated Probabilities)

| Model | Thr (val) | PR-AUC | ROC-AUC | F1 | Precision | Recall | IoU | Brier | ECE | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.61 | **0.4981** | 0.7317 | 0.4668 | 0.4782 | 0.4560 | 0.3045 | 0.2005 | 0.1422 | 0.01 |
| `random_forest` | 0.44 | **0.5160** | 0.7090 | 0.3822 | 0.5394 | 0.2960 | 0.2363 | 0.1805 | 0.0781 | 0.62 |
| `xgboost` | 0.29 | **0.4852** | 0.6648 | 0.4081 | 0.4795 | 0.3552 | 0.2564 | 0.2071 | 0.1518 | 0.76 |

## Spatial GroupKFold CV Summary (Train + Val Blocks Only)

| Model | Folds | PR-AUC Mean ± Std | ROC-AUC Mean | Brier Mean |
|---|---:|---:|---:|---:|
| `logistic_regression` | 3 | 0.4276 ± 0.0369 | 0.7979 | 0.1958 |
| `random_forest` | 3 | 0.4149 ± 0.0739 | 0.8067 | 0.1439 |
| `xgboost` | 3 | 0.3708 ± 0.0713 | 0.7761 | 0.1589 |

## Feature-Group Ablation (`random_forest`, Test Threshold = 0.50)

| Feature Group | # Features | PR-AUC | ROC-AUC | F1 | IoU | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `terrain_only` | 5 | 0.4226 | 0.6789 | 0.3333 | 0.2000 | 0.1991 | 0.1111 |
| `terrain_plus_landcover` | 11 | 0.4975 | 0.6999 | 0.3709 | 0.2276 | 0.1828 | 0.0866 |
| `full_with_osm_context` | 14 | 0.5160 | 0.7090 | 0.3740 | 0.2300 | 0.1805 | 0.0781 |

## Honest Scientific Limitations

- **Single flood event:** Evaluates **spatial** generalization across unseen eastern Brahmaputra blocks for `assam_2022_06` only. Multi-year **chronological** validation (`2022` → `2023` → `2024`) requires ingesting additional events.
- **No precipitation inputs yet:** GPM IMERG V07 requires free NASA Earthdata credentials; probabilities reflect static terrain, land cover, and optional OSM proximity.
- **Uncalibrated probabilities:** Class-weighted models shift base rates; Phase 6 will apply temperature scaling / isotonic regression on the dedicated calibration block (`b1_2`).

## Figures Generated

- `reports/figures/phase3_pr_roc_curves.png`
- `reports/figures/phase3_confusion_matrices.png`
- `reports/figures/phase3_feature_importance.png`
- `reports/figures/phase3_spatial_predictions.png`
