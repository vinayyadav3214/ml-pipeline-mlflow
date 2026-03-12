"""
Model training with full MLflow experiment tracking.

Each call to `train_model` logs:
  - Parameters   : model hyperparameters + feature pipeline config
  - Metrics      : RMSE, MAE, R², MAPE on train/val/test
  - Artifacts    : feature importance plot, residuals plot, model signature
  - Tags         : model family, dataset, git commit (if available)
"""

import logging
import os
import subprocess
import time
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    # Mean absolute percentage error
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100)
    p = f"{prefix}_" if prefix else ""
    return {f"{p}rmse": rmse, f"{p}mae": mae, f"{p}r2": r2, f"{p}mape": mape}


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_residuals(y_true, y_pred, title: str, path: str) -> None:
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].scatter(y_pred, residuals, alpha=0.3, s=10, color="steelblue")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Residual Distribution")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(model, feature_names: list, path: str) -> None:
    """Plot feature importances for tree-based models."""
    try:
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]
        top_names = [feature_names[i] if i < len(feature_names) else f"f{i}" for i in indices]
        top_vals  = importances[indices]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(len(top_names)), top_vals[::-1], color="steelblue", edgecolor="white")
        ax.set_yticks(range(len(top_names)))
        ax.set_yticklabels(top_names[::-1], fontsize=9)
        ax.set_xlabel("Importance")
        ax.set_title("Top Feature Importances")
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    except AttributeError:
        pass  # Linear models don't have feature_importances_


def _plot_predicted_vs_actual(y_true, y_pred, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Git helper
# ---------------------------------------------------------------------------

def _get_git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------

def train_model(
    model,
    model_name: str,
    feature_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    extra_params: Optional[Dict[str, Any]] = None,
    feature_names: Optional[list] = None,
) -> Tuple[str, Dict[str, float]]:
    """
    Train a model inside an MLflow run.

    Returns:
        run_id  : MLflow run ID
        metrics : dict with all computed metrics
    """
    with mlflow.start_run(run_name=model_name) as run:
        run_id = run.info.run_id
        t0 = time.time()

        # ---- Tags --------------------------------------------------------
        mlflow.set_tags({
            "model_family": type(model).__name__,
            "dataset": "california_housing",
            "git_commit": _get_git_commit() or "unknown",
        })

        # ---- Parameters --------------------------------------------------
        mlflow.log_params(model.get_params())
        if extra_params:
            mlflow.log_params(extra_params)
        mlflow.log_params({
            "feature_pipeline_steps": str([s[0] for s in feature_pipeline.steps]),
        })

        # ---- Feature transformation --------------------------------------
        logger.info(f"[{model_name}] Fitting feature pipeline...")
        X_train_t = feature_pipeline.fit_transform(X_train, y_train)
        X_val_t   = feature_pipeline.transform(X_val)
        X_test_t  = feature_pipeline.transform(X_test)

        mlflow.log_param("n_features_after_engineering", X_train_t.shape[1])

        # ---- Model training ----------------------------------------------
        logger.info(f"[{model_name}] Training model ({X_train_t.shape[0]} samples, {X_train_t.shape[1]} features)...")
        model.fit(X_train_t, y_train)
        train_time = time.time() - t0
        mlflow.log_metric("train_time_seconds", round(train_time, 2))

        # ---- Metrics -----------------------------------------------------
        y_train_pred = model.predict(X_train_t)
        y_val_pred   = model.predict(X_val_t)
        y_test_pred  = model.predict(X_test_t)

        all_metrics = {}
        all_metrics.update(compute_metrics(y_train.values, y_train_pred, "train"))
        all_metrics.update(compute_metrics(y_val.values,   y_val_pred,   "val"))
        all_metrics.update(compute_metrics(y_test.values,  y_test_pred,  "test"))

        mlflow.log_metrics(all_metrics)
        logger.info(
            f"[{model_name}] test_rmse={all_metrics['test_rmse']:.4f} "
            f"test_r2={all_metrics['test_r2']:.4f} ({train_time:.1f}s)"
        )

        # ---- Artifacts ---------------------------------------------------
        artifact_dir = f"/tmp/mlflow_{run_id}"
        os.makedirs(artifact_dir, exist_ok=True)

        # Residual plots
        _plot_residuals(
            y_test.values, y_test_pred,
            title=f"{model_name} — Test Residuals",
            path=f"{artifact_dir}/residuals_test.png",
        )
        _plot_predicted_vs_actual(
            y_test.values, y_test_pred,
            path=f"{artifact_dir}/predicted_vs_actual.png",
        )

        # Feature importance (tree models)
        if feature_names:
            _plot_feature_importance(model, feature_names, f"{artifact_dir}/feature_importance.png")
            if os.path.exists(f"{artifact_dir}/feature_importance.png"):
                mlflow.log_artifact(f"{artifact_dir}/feature_importance.png")

        mlflow.log_artifact(f"{artifact_dir}/residuals_test.png")
        mlflow.log_artifact(f"{artifact_dir}/predicted_vs_actual.png")

        # ---- Log full sklearn pipeline as model --------------------------
        full_pipeline = Pipeline([
            ("feature_engineering", feature_pipeline),
            ("model", model),
        ])

        signature = infer_signature(X_train, y_train_pred)
        mlflow.sklearn.log_model(
            sk_model=full_pipeline,
            artifact_path="model",
            signature=signature,
            registered_model_name=None,  # registration handled separately
            input_example=X_train.iloc[:3],
        )

        logger.info(f"[{model_name}] Run {run_id} complete.")
        return run_id, all_metrics


# ---------------------------------------------------------------------------
# Convenience: run multiple model configurations
# ---------------------------------------------------------------------------

def run_experiments(
    X_train, y_train, X_val, y_val, X_test, y_test,
    feature_pipeline_factory,
    cfg: dict,
) -> pd.DataFrame:
    """
    Train all configured model families with their hyperparameter grids.
    Returns a summary DataFrame sorted by test_rmse.
    """
    results = []
    fe_cfg = cfg.get("feature_engineering", {})

    # ---- ElasticNet ------------------------------------------------------
    for alpha in cfg["models"]["elasticnet"]["alpha"]:
        for l1 in cfg["models"]["elasticnet"]["l1_ratio"]:
            model = ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=2000, random_state=42)
            name  = f"ElasticNet_a{alpha}_l1{l1}"
            fp    = feature_pipeline_factory()
            run_id, metrics = train_model(
                model, name, fp,
                X_train, y_train, X_val, y_val, X_test, y_test,
                extra_params={"alpha": alpha, "l1_ratio": l1},
            )
            results.append({"run_id": run_id, "model": name, **metrics})

    # ---- Random Forest ---------------------------------------------------
    for n_est in cfg["models"]["random_forest"]["n_estimators"]:
        for depth in cfg["models"]["random_forest"]["max_depth"]:
            model = RandomForestRegressor(
                n_estimators=n_est, max_depth=depth,
                n_jobs=-1, random_state=42,
            )
            name = f"RF_n{n_est}_d{depth}"
            fp   = feature_pipeline_factory()
            run_id, metrics = train_model(
                model, name, fp,
                X_train, y_train, X_val, y_val, X_test, y_test,
                extra_params={"n_estimators": n_est, "max_depth": depth},
            )
            results.append({"run_id": run_id, "model": name, **metrics})

    # ---- Gradient Boosting -----------------------------------------------
    for n_est in cfg["models"]["gradient_boosting"]["n_estimators"]:
        for lr in cfg["models"]["gradient_boosting"]["learning_rate"]:
            for depth in cfg["models"]["gradient_boosting"]["max_depth"]:
                model = GradientBoostingRegressor(
                    n_estimators=n_est, learning_rate=lr, max_depth=depth,
                    random_state=42,
                )
                name = f"GB_n{n_est}_lr{lr}_d{depth}"
                fp   = feature_pipeline_factory()
                run_id, metrics = train_model(
                    model, name, fp,
                    X_train, y_train, X_val, y_val, X_test, y_test,
                    extra_params={"n_estimators": n_est, "learning_rate": lr, "max_depth": depth},
                )
                results.append({"run_id": run_id, "model": name, **metrics})

    df = pd.DataFrame(results).sort_values("test_rmse").reset_index(drop=True)
    logger.info(f"\nExperiment summary (top 5 by test_rmse):\n{df[['model','test_rmse','test_r2']].head()}")
    return df
