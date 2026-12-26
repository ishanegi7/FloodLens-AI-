"""Classical ML baseline models for FloodLens AI (Phase 3).

Supports:
- ``logistic_regression`` (StandardScaler + class-balanced LogisticRegression)
- ``random_forest`` (class-balanced RandomForestClassifier)
- ``xgboost`` (XGBClassifier with dynamic ``scale_pos_weight`` from train split)

Each model saves both its serialized artifact (``model.joblib``) and a JSON
metadata sidecar (``metadata.json``) recording exact feature order, schema,
hyperparameters, random seed, dataset version, split IDs, and metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SUPPORTED_BASELINES = ("logistic_regression", "random_forest", "xgboost")


def build_baseline_model(
    model_name: str,
    params: dict[str, Any],
    y_train: np.ndarray | None = None,
    seed: int = 42,
) -> Any:
    """Instantiate a configured scikit-learn / XGBoost baseline estimator."""
    cfg = dict(params)
    if model_name == "logistic_regression":
        cfg.setdefault("random_state", seed)
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**cfg)),
            ]
        )

    if model_name == "random_forest":
        cfg.setdefault("random_state", seed)
        return RandomForestClassifier(**cfg)

    if model_name == "xgboost":
        cfg.setdefault("random_state", seed)
        cfg.setdefault("n_jobs", 1)  # Deterministic & laptop-safe
        if y_train is not None and "scale_pos_weight" not in cfg:
            n_pos = float((y_train == 1).sum())
            n_neg = float((y_train == 0).sum())
            if n_pos > 0:
                cfg["scale_pos_weight"] = round(n_neg / n_pos, 4)
        return XGBClassifier(**cfg)

    raise ValueError(f"Unsupported baseline '{model_name}'. Choose one of {SUPPORTED_BASELINES}")


def extract_feature_importance(model: Any, feature_names: list[str]) -> dict[str, float]:
    """Extract normalized importance magnitudes (abs coefficients or gain/Gini)."""
    raw: np.ndarray | None = None
    if isinstance(model, Pipeline) and hasattr(model.named_steps.get("clf"), "coef_"):
        raw = np.abs(model.named_steps["clf"].coef_.ravel())
    elif hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=np.float64)

    if raw is None or len(raw) != len(feature_names):
        return {}
    total = float(raw.sum())
    if total > 0:
        norm = raw / total
    else:
        norm = raw
    pairs = sorted(zip(feature_names, norm), key=lambda kv: kv[1], reverse=True)
    return {name: round(float(val), 5) for name, val in pairs}


def save_baseline_artifact(
    model: Any,
    output_dir: str | Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Persist fitted baseline model and metadata sidecar independently."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.joblib"
    meta_path = out / "metadata.json"
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_baseline_artifact(artifact_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load a saved baseline model and its metadata sidecar."""
    folder = Path(artifact_dir)
    model_path = folder / "model.joblib"
    meta_path = folder / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Incomplete model artifact in {folder}")
    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, metadata


def predict_probabilities_checked(
    model: Any,
    features_df,
    expected_features: list[str],
) -> np.ndarray:
    """Validate input feature schema and return finite probabilities in ``[0, 1]``."""
    missing = [c for c in expected_features if c not in features_df.columns]
    if missing:
        raise ValueError(f"Missing required input features: {missing}")
    x = features_df[expected_features].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Input features contain NaN or infinite values.")
    probs = model.predict_proba(x)[:, 1].astype(np.float64)
    if not np.isfinite(probs).all() or probs.min() < 0.0 or probs.max() > 1.0:
        raise ValueError("Model returned invalid probabilities outside [0, 1].")
    return probs
