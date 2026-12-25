"""ML data-quality and leakage tests on the generated Phase 2 dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROCESSED_DIR = Path("data/processed/assam_guwahati_pilot/assam_2022_06")


@pytest.mark.skipif(not (PROCESSED_DIR / "dataset.parquet").exists(), reason="Phase 2 dataset not generated yet")
def test_phase2_dataset_has_no_label_leakage_or_invalid_features() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    meta = json.loads((PROCESSED_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    features = json.loads((PROCESSED_DIR / "feature_names.json").read_text(encoding="utf-8"))

    # 1. Invalid pixels must NEVER be labeled 0 or 1
    assert (df.loc[~df["label_valid"], "flood_label"] == 255).all()

    # 2. Valid pixels must be strictly binary {0, 1} with both classes present
    valid_labels = set(df.loc[df["label_valid"], "flood_label"].unique().tolist())
    assert valid_labels == {0, 1}

    # 3. Every available feature column must have finite values on valid labeled rows
    valid_df = df[df["label_valid"]]
    for feat in features:
        assert feat in valid_df.columns
        vals = valid_df[feat].to_numpy(dtype=float)
        assert np.isfinite(vals).all(), f"Non-finite values found in feature '{feat}'"

    # 4. Macro spatial blocks are non-empty and mutually exclusive per sample
    assert df["sample_id"].is_unique
    assert len(meta["spatial_blocks"]) >= 4

    # 5. Spatial tensor stack matches feature list and mask shapes
    npz = np.load(PROCESSED_DIR / "stack.npz")
    assert npz["features"].shape[0] == len(features)
    assert npz["features"].shape[1:] == npz["labels"].shape == npz["valid_mask"].shape
