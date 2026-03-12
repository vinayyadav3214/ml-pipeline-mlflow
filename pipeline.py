"""
End-to-end ML Pipeline Orchestrator
====================================

Usage:
    python pipeline.py                  # Run full pipeline
    python pipeline.py --skip-train     # Re-promote without retraining
    python pipeline.py --fast           # Quick run (fewer hyperparameters)

Steps:
    1. Load California Housing dataset
    2. Feature engineering (domain features + scaling + poly + selection)
    3. Train multiple model families with MLflow experiment tracking
    4. Register best model in MLflow Model Registry
    5. Promote to Staging → Production
    6. Print REST API instructions
"""

import argparse
import logging
import os
import sys

import mlflow
import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("pipeline")

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from src.data_loader import load_dataset, split_data, get_data_stats
from src.feature_engineering import build_feature_pipeline
from src.train import run_experiments, train_model
from src.registry import promote_best_model, list_model_versions, get_production_model_uri

# ---------------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------------
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "config.yaml")
with open(CONFIG_PATH) as f:
    cfg = yaml.safe_load(f)


def feature_pipeline_factory():
    fe = cfg.get("feature_engineering", {})
    return build_feature_pipeline(
        scale=fe.get("scale_features", True),
        add_polynomial=fe.get("add_polynomial", True),
        poly_degree=fe.get("polynomial_degree", 2),
        poly_interaction_only=fe.get("polynomial_interaction_only", True),
        feature_selection=fe.get("feature_selection", True),
        k_best=fe.get("k_best_features", 15),
    )


def fast_config(c: dict) -> dict:
    """Trim hyperparameter grid for a quick smoke-test run."""
    import copy
    c = copy.deepcopy(c)
    c["models"]["elasticnet"]["alpha"]   = [0.1]
    c["models"]["elasticnet"]["l1_ratio"] = [0.5]
    c["models"]["random_forest"]["n_estimators"] = [50]
    c["models"]["random_forest"]["max_depth"]    = [5]
    c["models"]["gradient_boosting"]["n_estimators"]  = [50]
    c["models"]["gradient_boosting"]["learning_rate"] = [0.1]
    c["models"]["gradient_boosting"]["max_depth"]     = [3]
    return c


def run_pipeline(skip_train: bool = False, fast: bool = False) -> None:
    experiment_cfg = cfg["experiment"]
    data_cfg       = cfg["data"]
    registry_cfg   = cfg["registry"]

    # ---- MLflow setup ----------------------------------------------------
    mlflow.set_tracking_uri(experiment_cfg["tracking_uri"])
    experiment = mlflow.set_experiment(experiment_cfg["name"])
    logger.info(f"MLflow experiment: '{experiment_cfg['name']}' (ID={experiment.experiment_id})")
    logger.info(f"Tracking URI: {experiment_cfg['tracking_uri']}")

    # ---- Step 1: Load data -----------------------------------------------
    logger.info("\n" + "="*60)
    logger.info("STEP 1 — Data Loading")
    logger.info("="*60)
    df = load_dataset()
    stats = get_data_stats(df)
    for k, v in stats.items():
        logger.info(f"  {k}: {v}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df,
        target_col=data_cfg["target_column"],
        test_size=data_cfg["test_size"],
        val_size=data_cfg["val_size"],
        random_state=data_cfg["random_state"],
    )

    # ---- Step 2 & 3: Feature engineering + Training ----------------------
    if not skip_train:
        logger.info("\n" + "="*60)
        logger.info("STEP 2 & 3 — Feature Engineering + Model Training")
        logger.info("="*60)

        run_cfg = fast_config(cfg) if fast else cfg
        if fast:
            logger.info("FAST mode: using reduced hyperparameter grid")

        results_df = run_experiments(
            X_train, y_train, X_val, y_val, X_test, y_test,
            feature_pipeline_factory=feature_pipeline_factory,
            cfg=run_cfg,
        )

        # Save summary CSV as MLflow artifact
        summary_path = "experiment_summary.csv"
        results_df.to_csv(summary_path, index=False)
        logger.info(f"\nExperiment summary saved to {summary_path}")
        logger.info(results_df[["model", "test_rmse", "test_r2", "test_mae"]].to_string(index=False))

    else:
        # Load existing results from the last experiment run
        logger.info("Skipping training (--skip-train). Loading existing runs...")
        client = mlflow.tracking.MlflowClient()
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.test_rmse ASC"],
            max_results=50,
        )
        if not runs:
            logger.error("No runs found. Please run without --skip-train first.")
            sys.exit(1)

        results_df = pd.DataFrame([{
            "run_id": r.info.run_id,
            "model": r.data.tags.get("mlflow.runName", r.info.run_id[:8]),
            "test_rmse": r.data.metrics.get("test_rmse", float("inf")),
            "test_r2":   r.data.metrics.get("test_r2", 0),
            "test_mae":  r.data.metrics.get("test_mae", float("inf")),
        } for r in runs])

    # ---- Step 4 & 5: Model Registry + Promotion --------------------------
    logger.info("\n" + "="*60)
    logger.info("STEP 4 & 5 — Model Registry & Promotion")
    logger.info("="*60)

    promoted_version = promote_best_model(
        experiment_results=results_df,
        model_name=registry_cfg["model_name"],
        promotion_metric=registry_cfg["promotion_metric"],
        staging_alias=registry_cfg["staging_alias"],
        production_alias=registry_cfg["production_alias"],
        lower_is_better=True,
    )

    list_model_versions(registry_cfg["model_name"])

    # ---- Step 6: Summary -------------------------------------------------
    prod_uri = get_production_model_uri(
        registry_cfg["model_name"], registry_cfg["production_alias"]
    )
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*60)
    logger.info(f"Production model URI : {prod_uri}")
    logger.info(f"Production version   : v{promoted_version}")
    logger.info("\nMLflow UI (run in a separate terminal):")
    logger.info("  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")
    logger.info("\nStart REST API:")
    logger.info("  uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload")
    logger.info("\nTest prediction:")
    logger.info("""  curl -X POST http://localhost:8000/predict \\
    -H 'Content-Type: application/json' \\
    -d '{
      "MedInc": 3.87, "HouseAge": 29.0, "AveRooms": 5.4,
      "AveBedrms": 1.05, "Population": 1463.0, "AveOccup": 2.99,
      "Latitude": 34.2, "Longitude": -118.3
    }'""")
    logger.info("="*60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End ML Pipeline with MLflow")
    parser.add_argument("--skip-train", action="store_true", help="Skip training, use existing runs")
    parser.add_argument("--fast",       action="store_true", help="Quick run with reduced grid")
    args = parser.parse_args()
    run_pipeline(skip_train=args.skip_train, fast=args.fast)
