"""Evaluation metrics for binary flood susceptibility classification.

Computes classification, ranking, spatial overlap, and probability calibration
metrics strictly on valid observed cells (never on masked/excluded pixels).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability-diagram bins."""
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins: list[dict[str, float]] = []
    n = len(y_t)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            in_bin = (y_p >= lo) & (y_p <= hi)
        else:
            in_bin = (y_p >= lo) & (y_p < hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        conf = float(y_p[in_bin].mean())
        acc = float(y_t[in_bin].mean())
        ece += (count / n) * abs(acc - conf)
        bins.append(
            {
                "bin_low": round(float(lo), 3),
                "bin_high": round(float(hi), 3),
                "count": count,
                "mean_predicted_prob": round(conf, 5),
                "observed_frequency": round(acc, 5),
            }
        )
    return float(ece), bins


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_ece_bins: int = 10,
) -> dict[str, Any]:
    """Compute the full FloodLens AI metric suite on valid labeled samples."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=np.float64)

    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_prob {y_p.shape}")
    if y_t.size == 0:
        raise ValueError("Cannot evaluate empty prediction arrays.")
    if not set(np.unique(y_t).tolist()).issubset({0, 1}):
        raise ValueError(f"y_true must contain only 0 and 1, got {np.unique(y_t).tolist()}")
    if not np.isfinite(y_p).all() or y_p.min() < -1e-6 or y_p.max() > 1.0 + 1e-6:
        raise ValueError("y_prob must be finite and within [0, 1].")

    y_p = np.clip(y_p, 0.0, 1.0)
    y_pred = (y_p >= threshold).astype(int)
    both_classes = len(np.unique(y_t)) == 2

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    ece, reliability_bins = compute_ece(y_t, y_p, n_bins=n_ece_bins)

    return {
        "n_samples": int(y_t.size),
        "positive_count": int(y_t.sum()),
        "positive_rate": round(float(y_t.mean()), 5),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_t, y_pred, zero_division=0)), 5),
        "iou": round(float(jaccard_score(y_t, y_pred, zero_division=0)), 5),
        "pr_auc": round(float(average_precision_score(y_t, y_p)), 5) if both_classes else None,
        "roc_auc": round(float(roc_auc_score(y_t, y_p)), 5) if both_classes else None,
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 5),
        "ece": round(float(ece), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "reliability_bins": reliability_bins,
    }


def select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold maximizing F1 on a validation set (never test!)."""
    candidates = np.linspace(0.05, 0.95, 91)
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 4)
