"""Independent Phase 3 training entry point for classical ML baselines.

Trains Logistic Regression, Random Forest, and XGBoost on the Phase 2 processed
dataset using a strict East-West spatial-block holdout (zero pixel leakage),
plus spatial GroupKFold CV on train+val blocks and a feature-group ablation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing.reprojection import ReferenceGrid
from src.data.preprocessing.raster_alignment import save_aligned_geotiff
from src.evaluation.ablation import run_feature_ablation
from src.evaluation.metrics import evaluate_predictions, select_best_f1_threshold
from src.evaluation.spatial_validation import (
    iter_spatial_group_kfold,
    make_default_assam_east_west_split,
)
from src.models.baseline import (
    SUPPORTED_BASELINES,
    build_baseline_model,
    extract_feature_importance,
    save_baseline_artifact,
)
from src.utils.config import load_all_configs, resolve_project_path
from src.utils.logging import get_logger, setup_logging
from src.utils.reproducibility import set_global_seed


def _maybe_log_mlflow(
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    artifact_dir: Path,
) -> bool:
    """Log run to MLflow when installed; otherwise skip cleanly."""
    try:
        import mlflow
    except ImportError:
        return False

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        for k, v in params.items():
            mlflow.log_param(k, v)
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                mlflow.log_metric(k, float(v))
        mlflow.log_artifacts(str(artifact_dir))
    return True


def _plot_pr_roc_curves(
    y_test: np.ndarray,
    test_probs_by_model: dict[str, np.ndarray],
    test_metrics_by_model: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)

    # PR curve
    baseline_rate = float(y_test.mean())
    for name, probs in test_probs_by_model.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = test_metrics_by_model[name]["pr_auc"]
        axes[0].plot(rec, prec, lw=2, label=f"{name} (PR-AUC={ap:.3f})")
    axes[0].axhline(baseline_rate, ls="--", color="#888888", lw=1, label=f"No-skill ({baseline_rate:.3f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve (Held-out Eastern Spatial Blocks)")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.25)

    # ROC curve
    for name, probs in test_probs_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = test_metrics_by_model[name]["roc_auc"]
        axes[1].plot(fpr, tpr, lw=2, label=f"{name} (ROC-AUC={auc:.3f})")
    axes[1].plot([0, 1], [0, 1], ls="--", color="#888888", lw=1, label="Random")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve (Held-out Eastern Spatial Blocks)")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.suptitle("FloodLens AI — Phase 3 Classical Baselines on Unseen Spatial Holdout", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(
    test_metrics_by_model: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(test_metrics_by_model), figsize=(4.2 * len(test_metrics_by_model), 3.8), constrained_layout=True)
    if len(test_metrics_by_model) == 1:
        axes = [axes]
    for ax, (name, m) in zip(axes, test_metrics_by_model.items()):
        cm = m["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{mat[r, c]:,}", ha="center", va="center", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(f"{name}\n(thr={m['threshold']:.2f}, F1={m['f1']:.3f})")
    fig.suptitle("Confusion Matrices — Held-out Spatial Test Blocks (Val-tuned Thresholds)", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(
    importances_by_model: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(importances_by_model), figsize=(5.0 * len(importances_by_model), 4.8), constrained_layout=True)
    if len(importances_by_model) == 1:
        axes = [axes]
    for ax, (name, imp) in zip(axes, importances_by_model.items()):
        top = list(imp.items())[:10][::-1]
        labels = [k for k, _ in top]
        vals = [v for _, v in top]
        ax.barh(labels, vals, color="#0066cc")
        ax.set_xlabel("Normalized Importance")
        ax.set_title(name)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("FloodLens AI — Normalized Feature Importance (Phase 3 Baselines)", fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_spatial_comparison(
    grid: ReferenceGrid,
    clean_label: np.ndarray,
    valid_mask: np.ndarray,
    pred_prob_grid: np.ndarray,
    test_block_mask: np.ndarray,
    best_model_name: str,
    obs_timestamp: str,
    out_path: Path,
) -> None:
    extent = [grid.bounds[0], grid.bounds[2], grid.bounds[1], grid.bounds[3]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    disp = np.full(clean_label.shape, 2, dtype=np.uint8)
    disp[valid_mask & (clean_label == 0)] = 0
    disp[valid_mask & (clean_label == 1)] = 1
    cmap_flood = matplotlib.colors.ListedColormap(["#d9d9d9", "#0066cc", "#8c564b"])
    im0 = axes[0].imshow(disp, extent=extent, origin="upper", cmap=cmap_flood, vmin=0, vmax=2, interpolation="nearest")
    axes[0].set_title(f"Observed Flood Extent (GFM, {obs_timestamp[:10]})")
    cbar0 = fig.colorbar(im0, ax=axes[0], ticks=[0.33, 1.0, 1.67], fraction=0.046)
    cbar0.ax.set_yticklabels(["Non-flooded", "Flooded", "Masked"])

    im1 = axes[1].imshow(pred_prob_grid, extent=extent, origin="upper", cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].contour(
        test_block_mask.astype(float), levels=[0.5], extent=extent, origin="upper", colors="red", linewidths=1.5, linestyles="--"
    )
    axes[1].set_title(f"Predicted Flood Susceptibility — {best_model_name} (red dashed = Test Holdout)")
    fig.colorbar(im1, ax=axes[1], label="Raw P(Y=1 | X)", fraction=0.046)

    for ax in axes:
        ax.set_xlabel(f"Easting ({grid.crs}, m)")
        ax.set_ylabel(f"Northing ({grid.crs}, m)")
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.tick_params(axis="x", labelrotation=15, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    fig.suptitle(
        "FloodLens AI — Observed Flood vs Uncalibrated Baseline Susceptibility (NOT official flood depth or warning)\n"
        "Sources: EU Copernicus CEMS GFM & DEM | ESA WorldCover 2021 (CC-BY-4.0) | © OpenStreetMap contributors (ODbL 1.0)",
        fontsize=9.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_phase3(region_id: str, event_id: str) -> dict[str, Any]:
    logger = get_logger("train_baseline")
    configs = load_all_configs()
    app_cfg = configs["app"]
    train_cfg = configs["training"]["training"]
    models_cfg = configs["models"]["models"]

    seed = int(train_cfg.get("seed", 42))
    set_global_seed(seed)

    processed_dir = resolve_project_path(app_cfg["paths"]["data_processed"]) / region_id / event_id
    artifacts_root = resolve_project_path(app_cfg["paths"]["artifacts_models"])
    reports_dir = resolve_project_path(app_cfg["paths"]["reports"])
    exp_dir = reports_dir / "experiments"
    fig_dir = reports_dir / "figures"
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_full = pd.read_parquet(processed_dir / "dataset.parquet")
    ds_meta = json.loads((processed_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    feature_names: list[str] = json.loads((processed_dir / "feature_names.json").read_text(encoding="utf-8"))

    # Use strictly valid labeled rows for supervised training & evaluation
    df_valid = df_full[df_full["label_valid"]].reset_index(drop=True)
    split = make_default_assam_east_west_split(df_valid)
    logger.info(
        "Spatial East-West split | train=%d (pos=%d), val/cal=%d (pos=%d), test=%d (pos=%d)",
        len(split.train_idx),
        int(df_valid.iloc[split.train_idx]["flood_label"].sum()),
        len(split.val_idx),
        int(df_valid.iloc[split.val_idx]["flood_label"].sum()),
        len(split.test_idx),
        int(df_valid.iloc[split.test_idx]["flood_label"].sum()),
    )

    x_tr = df_valid.iloc[split.train_idx][feature_names].to_numpy(dtype=np.float32)
    y_tr = df_valid.iloc[split.train_idx]["flood_label"].to_numpy(dtype=int)
    x_va = df_valid.iloc[split.val_idx][feature_names].to_numpy(dtype=np.float32)
    y_va = df_valid.iloc[split.val_idx]["flood_label"].to_numpy(dtype=int)
    x_te = df_valid.iloc[split.test_idx][feature_names].to_numpy(dtype=np.float32)
    y_te = df_valid.iloc[split.test_idx]["flood_label"].to_numpy(dtype=int)

    # Spatial GroupKFold CV on train+val blocks ONLY (test untouched!)
    cv_pool_idx = np.concatenate([split.train_idx, split.val_idx])
    df_cv_pool = df_valid.iloc[cv_pool_idx].reset_index(drop=True)

    # Grid spec for full-map prediction GeoTIFFs
    g = ds_meta["grid"]
    grid = ReferenceGrid(
        crs=g["crs"],
        resolution_m=float(g["resolution_m"]),
        width=int(g["width"]),
        height=int(g["height"]),
        transform=rasterio.Affine(*g["transform"]),
        bounds=tuple(g["bounds"]),
    )
    finite_full_mask = np.isfinite(df_full[feature_names].to_numpy(dtype=np.float32)).all(axis=1)
    x_full_safe = np.nan_to_num(df_full[feature_names].to_numpy(dtype=np.float32), nan=0.0)

    results: dict[str, Any] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    test_metrics_by_model: dict[str, dict[str, Any]] = {}
    importances_by_model: dict[str, dict[str, float]] = {}
    mlflow_logged = False

    for model_name in SUPPORTED_BASELINES:
        m_cfg = models_cfg.get(model_name, {})
        if not m_cfg.get("enabled", True):
            continue
        params = dict(m_cfg.get("params", {}))

        # 1. Cross-validation (spatial blocks in train+val pool only)
        cv_pr_aucs: list[float] = []
        cv_roc_aucs: list[float] = []
        cv_briers: list[float] = []
        for f_tr, f_va in iter_spatial_group_kfold(df_cv_pool, n_splits=3):
            y_f_tr = df_cv_pool.iloc[f_tr]["flood_label"].to_numpy(dtype=int)
            y_f_va = df_cv_pool.iloc[f_va]["flood_label"].to_numpy(dtype=int)
            if len(np.unique(y_f_tr)) < 2 or len(np.unique(y_f_va)) < 2:
                continue
            cv_model = build_baseline_model(model_name, params, y_train=y_f_tr, seed=seed)
            cv_model.fit(df_cv_pool.iloc[f_tr][feature_names].to_numpy(dtype=np.float32), y_f_tr)
            p_va = cv_model.predict_proba(df_cv_pool.iloc[f_va][feature_names].to_numpy(dtype=np.float32))[:, 1]
            fm = evaluate_predictions(y_f_va, p_va)
            if fm["pr_auc"] is not None:
                cv_pr_aucs.append(fm["pr_auc"])
            if fm["roc_auc"] is not None:
                cv_roc_aucs.append(fm["roc_auc"])
            cv_briers.append(fm["brier_score"])

        # 2. Final fit on train blocks, threshold selected on val block ONLY
        t0 = time.perf_counter()
        model = build_baseline_model(model_name, params, y_train=y_tr, seed=seed)
        model.fit(x_tr, y_tr)
        train_sec = round(time.perf_counter() - t0, 3)

        val_probs = model.predict_proba(x_va)[:, 1]
        best_thr = select_best_f1_threshold(y_va, val_probs)
        val_metrics = evaluate_predictions(y_va, val_probs, threshold=best_thr)

        test_probs = model.predict_proba(x_te)[:, 1]
        test_metrics = evaluate_predictions(y_te, test_probs, threshold=best_thr)
        test_metrics_default_thr = evaluate_predictions(y_te, test_probs, threshold=0.5)
        importances = extract_feature_importance(model, feature_names)

        # 3. Full-grid susceptibility raster (NaN where any input feature is missing)
        full_probs = np.full(len(df_full), np.nan, dtype=np.float32)
        if finite_full_mask.any():
            full_probs[finite_full_mask] = model.predict_proba(x_full_safe[finite_full_mask])[:, 1].astype(np.float32)
        prob_grid = full_probs.reshape(grid.height, grid.width)

        artifact_dir = artifacts_root / f"{model_name}_v1"
        pred_tif = artifact_dir / f"prediction_{event_id}.tif"
        meta = {
            "model_name": model_name,
            "version": f"{model_name}_v1",
            "family": "classical_baseline",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_version": ds_meta["dataset_version"],
            "region_id": region_id,
            "event_id": event_id,
            "observation_timestamp": ds_meta["observation_timestamp"],
            "seed": seed,
            "features": feature_names,
            "hyperparameters": params,
            "training_duration_sec": train_sec,
            "val_selected_threshold": best_thr,
            "splits": {
                "strategy": "east_west_spatial_block_holdout",
                "train_blocks": list(split.train_blocks),
                "val_blocks": list(split.val_blocks),
                "test_blocks": list(split.test_blocks),
                "note": "Single-event spatial holdout only; chronological multi-event validation pending additional ingested events.",
            },
            "cv_summary_train_val": {
                "folds": len(cv_pr_aucs),
                "pr_auc_mean": round(float(np.mean(cv_pr_aucs)), 5) if cv_pr_aucs else None,
                "pr_auc_std": round(float(np.std(cv_pr_aucs)), 5) if cv_pr_aucs else None,
                "roc_auc_mean": round(float(np.mean(cv_roc_aucs)), 5) if cv_roc_aucs else None,
                "brier_mean": round(float(np.mean(cv_briers)), 5) if cv_briers else None,
            },
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "test_metrics_thr_0_5": test_metrics_default_thr,
            "feature_importance": importances,
            "prediction_raster": str(pred_tif),
            "calibrated": False,
        }
        save_baseline_artifact(model, artifact_dir, meta)
        save_aligned_geotiff(prob_grid, grid, pred_tif, nodata=np.nan, description=f"{model_name}_raw_prob")

        mlflow_ok = _maybe_log_mlflow(
            experiment_name=configs["training"]["mlflow"]["experiment_name"],
            run_name=f"{model_name}_v1",
            params={"model": model_name, "seed": seed, "n_features": len(feature_names), **params},
            metrics={
                "val_pr_auc": val_metrics["pr_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_f1": test_metrics["f1"],
                "test_iou": test_metrics["iou"],
                "test_brier": test_metrics["brier_score"],
                "test_ece": test_metrics["ece"],
            },
            artifact_dir=artifact_dir,
        )
        mlflow_logged = mlflow_logged or mlflow_ok

        results[model_name] = meta
        test_probs_by_model[model_name] = test_probs
        test_metrics_by_model[model_name] = test_metrics
        importances_by_model[model_name] = importances
        logger.info(
            "%s | test PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | IoU=%.4f | Brier=%.4f | ECE=%.4f (%.2fs)",
            model_name,
            test_metrics["pr_auc"],
            test_metrics["roc_auc"],
            test_metrics["f1"],
            test_metrics["iou"],
            test_metrics["brier_score"],
            test_metrics["ece"],
            train_sec,
        )

    # Pick best baseline by held-out PR-AUC (primary imbalanced metric)
    best_model_name = max(results.keys(), key=lambda k: results[k]["test_metrics"]["pr_auc"] or -1.0)

    # 4. Feature-group ablation using the strongest baseline family
    best_params = dict(models_cfg[best_model_name]["params"])
    ablation_rows = run_feature_ablation(
        df_valid=df_valid,
        split=split,
        build_model_fn=lambda y_train_fold: build_baseline_model(
            best_model_name, best_params, y_train=y_train_fold, seed=seed
        ),
    )

    # 5. Figures
    _plot_pr_roc_curves(y_te, test_probs_by_model, test_metrics_by_model, fig_dir / "phase3_pr_roc_curves.png")
    _plot_confusion_matrices(test_metrics_by_model, fig_dir / "phase3_confusion_matrices.png")
    _plot_feature_importance(importances_by_model, fig_dir / "phase3_feature_importance.png")

    npz = np.load(processed_dir / "stack.npz")
    best_pred_path = Path(results[best_model_name]["prediction_raster"])
    with rasterio.open(best_pred_path) as src:
        best_prob_grid = src.read(1)
    test_block_mask = df_full["spatial_block_id"].isin(split.test_blocks).to_numpy().reshape(grid.height, grid.width)
    _plot_spatial_comparison(
        grid=grid,
        clean_label=npz["labels"],
        valid_mask=npz["valid_mask"],
        pred_prob_grid=best_prob_grid,
        test_block_mask=test_block_mask,
        best_model_name=best_model_name,
        obs_timestamp=ds_meta["observation_timestamp"],
        out_path=fig_dir / "phase3_spatial_predictions.png",
    )

    # 6. Save experiment summary JSON + Markdown report
    experiment_record = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": ds_meta["dataset_version"],
        "split_summary": {
            "train_blocks": list(split.train_blocks),
            "val_blocks": list(split.val_blocks),
            "test_blocks": list(split.test_blocks),
            "train_samples": int(len(split.train_idx)),
            "val_samples": int(len(split.val_idx)),
            "test_samples": int(len(split.test_idx)),
            "test_positive_rate": round(float(y_te.mean()), 4),
        },
        "mlflow_logged": mlflow_logged,
        "best_baseline": best_model_name,
        "models": results,
        "ablation": {"model_used": best_model_name, "rows": ablation_rows},
    }
    (exp_dir / "phase3_baselines.json").write_text(json.dumps(experiment_record, indent=2), encoding="utf-8")

    lines = [
        "# FloodLens AI — Phase 3 Classical ML Baseline Comparison",
        "",
        f"- **Generated (UTC):** {experiment_record['generated_at']}",
        f"- **Dataset Version:** `{ds_meta['dataset_version']}` ({len(feature_names)} available features; rainfall excluded because GPM creds not configured)",
        f"- **Validation Strategy:** Strict East-West **spatial-block holdout** (zero random pixel splits):",
        f"  - Train (`{len(split.train_idx):,}` valid cells, `{int(y_tr.sum()):,}` flooded): `{', '.join(split.train_blocks)}`",
        f"  - Val/Calibration (`{len(split.val_idx):,}` valid cells, `{int(y_va.sum()):,}` flooded): `{', '.join(split.val_blocks)}` *(used ONLY for threshold selection)*",
        f"  - Test (`{len(split.test_idx):,}` valid cells, `{int(y_te.sum()):,}` flooded, pos rate `{y_te.mean()*100:.1f}%`): `{', '.join(split.test_blocks)}` *(strictly unseen)*",
        f"- **Best Baseline (by Test PR-AUC):** **`{best_model_name}`**",
        f"- **Experiment Tracking:** Local JSON (`reports/experiments/phase3_baselines.json`); MLflow active: `{mlflow_logged}`",
        "",
        "## Held-Out Spatial Test Metrics (Uncalibrated Probabilities)",
        "",
        "| Model | Thr (val) | PR-AUC | ROC-AUC | F1 | Precision | Recall | IoU | Brier | ECE | Train (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in results:
        r = results[name]
        tm = r["test_metrics"]
        lines.append(
            f"| `{name}` | {tm['threshold']:.2f} | **{tm['pr_auc']:.4f}** | {tm['roc_auc']:.4f} | {tm['f1']:.4f} "
            f"| {tm['precision']:.4f} | {tm['recall']:.4f} | {tm['iou']:.4f} | {tm['brier_score']:.4f} | {tm['ece']:.4f} | {r['training_duration_sec']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Spatial GroupKFold CV Summary (Train + Val Blocks Only)",
            "",
            "| Model | Folds | PR-AUC Mean ± Std | ROC-AUC Mean | Brier Mean |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, r in results.items():
        cv = r["cv_summary_train_val"]
        lines.append(
            f"| `{name}` | {cv['folds']} | {cv['pr_auc_mean']:.4f} ± {cv['pr_auc_std']:.4f} | {cv['roc_auc_mean']:.4f} | {cv['brier_mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Feature-Group Ablation (`{best_model_name}`, Test Threshold = 0.50)",
            "",
            "| Feature Group | # Features | PR-AUC | ROC-AUC | F1 | IoU | Brier | ECE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in ablation_rows:
        lines.append(
            f"| `{row['feature_group']}` | {row['num_features']} | {row['test_pr_auc']:.4f} | {row['test_roc_auc']:.4f} "
            f"| {row['test_f1']:.4f} | {row['test_iou']:.4f} | {row['test_brier']:.4f} | {row['test_ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Honest Scientific Limitations",
            "",
            "- **Single flood event:** Evaluates **spatial** generalization across unseen eastern Brahmaputra blocks for `assam_2022_06` only. Multi-year **chronological** validation (`2022` → `2023` → `2024`) requires ingesting additional events.",
            "- **No precipitation inputs yet:** GPM IMERG V07 requires free NASA Earthdata credentials; probabilities reflect static terrain, land cover, and optional OSM proximity.",
            "- **Uncalibrated probabilities:** Class-weighted models shift base rates; Phase 6 will apply temperature scaling / isotonic regression on the dedicated calibration block (`b1_2`).",
            "",
            "## Figures Generated",
            "",
            "- `reports/figures/phase3_pr_roc_curves.png`",
            "- `reports/figures/phase3_confusion_matrices.png`",
            "- `reports/figures/phase3_feature_importance.png`",
            "- `reports/figures/phase3_spatial_predictions.png`",
            "",
        ]
    )
    (reports_dir / "baseline_comparison_phase3.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Phase 3 complete! Best baseline: %s. Report saved.", best_model_name)
    return experiment_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Train FloodLens AI Phase 3 classical baselines.")
    parser.add_argument("--region", default="assam_guwahati_pilot")
    parser.add_argument("--event", default="assam_2022_06")
    args = parser.parse_args()
    setup_logging(level="INFO", log_format="text")
    run_phase3(args.region, args.event)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
