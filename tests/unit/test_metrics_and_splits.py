"""Unit tests for evaluation metrics, spatial splits, and temporal splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import compute_ece, evaluate_predictions, select_best_f1_threshold
from src.evaluation.spatial_validation import make_spatial_block_split
from src.evaluation.temporal_validation import make_chronological_event_split


def test_evaluate_predictions_perfect_and_calibration_bounds() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.9, 0.95])
    m = evaluate_predictions(y_true, y_prob, threshold=0.5)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["iou"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["brier_score"] < 0.01
    assert 0.0 <= m["ece"] <= 1.0
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_evaluate_predictions_rejects_out_of_range_probs() -> None:
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        evaluate_predictions(np.array([0, 1]), np.array([-0.2, 1.3]))


def test_compute_ece_and_threshold_selector() -> None:
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.8])
    ece, bins = compute_ece(y, p, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(bins) > 0
    thr = select_best_f1_threshold(y, p)
    assert 0.30 <= thr <= 0.41


def test_spatial_block_split_forbids_overlap() -> None:
    df = pd.DataFrame({"spatial_block_id": ["a", "a", "b", "c"], "flood_label": [0, 1, 0, 1]})
    sp = make_spatial_block_split(df, ("a",), ("b",), ("c",))
    sp.verify_no_overlap()
    with pytest.raises(ValueError, match="leakage"):
        make_spatial_block_split(df, ("a", "b"), ("b",), ("c",))


def test_chronological_event_split_detects_temporal_leakage() -> None:
    df_ok = pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3"],
            "observation_timestamp": ["2022-06-30T00:00:00Z", "2023-08-25T00:00:00Z", "2024-07-10T00:00:00Z"],
        }
    )
    ts = make_chronological_event_split(df_ok, ("e1",), ("e2",), ("e3",))
    assert ts.train_idx.tolist() == [0]

    # Swap e2 and e3 -> leakage!
    with pytest.raises(ValueError, match="Temporal leakage"):
        make_chronological_event_split(df_ok, ("e1",), ("e3",), ("e2",))
