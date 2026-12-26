"""ML artifact tests verifying saved Phase 3 models load and predict cleanly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.baseline import (
    SUPPORTED_BASELINES,
    load_baseline_artifact,
    predict_probabilities_checked,
)

PROCESSED_DIR = Path("data/processed/assam_guwahati_pilot/assam_2022_06")
ARTIFACTS_ROOT = Path("artifacts/models")


@pytest.mark.parametrize("model_name", SUPPORTED_BASELINES)
def test_saved_baseline_loads_independently_and_outputs_valid_probs(model_name: str) -> None:
    artifact_dir = ARTIFACTS_ROOT / f"{model_name}_v1"
    if not (artifact_dir / "model.joblib").exists() or not (PROCESSED_DIR / "dataset.parquet").exists():
        pytest.skip(f"Artifact {artifact_dir} not trained yet")

    model, meta = load_baseline_artifact(artifact_dir)
    df = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    valid_df = df[df["label_valid"]].head(50)

    probs = predict_probabilities_checked(model, valid_df, meta["features"])
    assert probs.shape == (len(valid_df),)
    assert np.isfinite(probs).all()
    assert probs.min() >= 0.0 and probs.max() <= 1.0

    # Deterministic repeat check
    probs2 = predict_probabilities_checked(model, valid_df, meta["features"])
    np.testing.assert_allclose(probs, probs2)

    # Rejects missing feature schema
    with pytest.raises(ValueError, match="Missing required input features"):
        predict_probabilities_checked(model, valid_df.drop(columns=[meta["features"][0]]), meta["features"])
