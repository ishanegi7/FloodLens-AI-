"""Feature-group ablation study helper (Phase 3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_predictions
from src.evaluation.spatial_validation import SpatialSplit

FEATURE_GROUPS: dict[str, list[str]] = {
    "terrain_only": [
        "elevation",
        "slope",
        "local_relief",
        "relative_elevation",
        "terrain_curvature",
    ],
    "terrain_plus_landcover": [
        "elevation",
        "slope",
        "local_relief",
        "relative_elevation",
        "terrain_curvature",
        "builtup_fraction",
        "vegetation_fraction",
        "cropland_fraction",
        "wetland_fraction",
        "water_fraction",
        "bare_land_fraction",
    ],
    "full_with_osm_context": [
        "elevation",
        "slope",
        "local_relief",
        "relative_elevation",
        "terrain_curvature",
        "builtup_fraction",
        "vegetation_fraction",
        "cropland_fraction",
        "wetland_fraction",
        "water_fraction",
        "bare_land_fraction",
        "road_density_km_per_km2",
        "amenity_count_in_cell",
        "distance_to_waterway_m",
    ],
}


def run_feature_ablation(
    df_valid: pd.DataFrame,
    split: SpatialSplit,
    build_model_fn,
    groups: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate identical model configuration across nested feature groups."""
    results: list[dict[str, Any]] = []
    target_groups = groups or FEATURE_GROUPS

    y_tr = df_valid.iloc[split.train_idx]["flood_label"].to_numpy(dtype=int)
    y_te = df_valid.iloc[split.test_idx]["flood_label"].to_numpy(dtype=int)

    for group_name, cols in target_groups.items():
        present = [c for c in cols if c in df_valid.columns and df_valid[c].notna().all()]
        if not present:
            continue
        x_tr = df_valid.iloc[split.train_idx][present].to_numpy(dtype=np.float32)
        x_te = df_valid.iloc[split.test_idx][present].to_numpy(dtype=np.float32)

        model = build_model_fn(y_tr)
        model.fit(x_tr, y_tr)
        probs = model.predict_proba(x_te)[:, 1]
        metrics = evaluate_predictions(y_te, probs, threshold=0.5)
        results.append(
            {
                "feature_group": group_name,
                "num_features": len(present),
                "features": present,
                "test_pr_auc": metrics["pr_auc"],
                "test_roc_auc": metrics["roc_auc"],
                "test_f1": metrics["f1"],
                "test_iou": metrics["iou"],
                "test_brier": metrics["brier_score"],
                "test_ece": metrics["ece"],
            }
        )
    return results
