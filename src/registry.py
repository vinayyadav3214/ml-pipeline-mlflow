"""
MLflow Model Registry utilities.

Handles:
  - Registering runs as versioned models
  - Promoting versions through Staging → Production aliases
  - Querying the current Production model URI
  - Comparing challenger vs champion
"""

import logging
from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def register_model(run_id: str, model_name: str, artifact_path: str = "model") -> str:
    """
    Register a run's model artifact in the MLflow Model Registry.

    Returns:
        model_version : the newly registered version string
    """
    model_uri = f"runs:/{run_id}/{artifact_path}"
    logger.info(f"Registering model from run {run_id} as '{model_name}'...")

    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    logger.info(f"Registered '{model_name}' version {mv.version}")
    return mv.version


def set_alias(model_name: str, version: str, alias: str) -> None:
    """Assign an alias (e.g. 'Staging', 'Production') to a model version."""
    client = MlflowClient()
    client.set_registered_model_alias(name=model_name, alias=alias, version=version)
    logger.info(f"Set alias '{alias}' → '{model_name}' v{version}")


def get_production_model_uri(model_name: str, alias: str = "Production") -> str:
    """Return the model URI for the aliased (production) model version."""
    return f"models:/{model_name}@{alias}"


def get_production_version(model_name: str, alias: str = "Production") -> Optional[str]:
    """Return the version number of the current production model (or None)."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias=alias)
        return mv.version
    except Exception:
        return None


def promote_best_model(
    experiment_results,          # pd.DataFrame with columns: run_id, test_rmse, ...
    model_name: str,
    promotion_metric: str = "test_rmse",
    staging_alias: str = "Staging",
    production_alias: str = "Production",
    lower_is_better: bool = True,
) -> str:
    """
    Select the best run, register it, promote to Staging then Production.

    Strategy:
        1. Pick the run with the best promotion_metric.
        2. Register as a new model version.
        3. Assign 'Staging' alias.
        4. Compare against current 'Production' (if exists).
        5. If better (or no production), assign 'Production' alias.

    Returns:
        The version number promoted to Production.
    """
    client = MlflowClient()

    # ---- Pick best run ---------------------------------------------------
    sorted_df = experiment_results.sort_values(
        promotion_metric, ascending=lower_is_better
    ).reset_index(drop=True)
    best = sorted_df.iloc[0]
    best_run_id = best["run_id"]
    best_metric = best[promotion_metric]

    logger.info(f"Best run: {best_run_id} | {promotion_metric}={best_metric:.4f} | model={best['model']}")

    # ---- Register --------------------------------------------------------
    version = register_model(best_run_id, model_name)

    # ---- Staging ---------------------------------------------------------
    set_alias(model_name, version, staging_alias)

    # ---- Compare with existing Production --------------------------------
    prod_version = get_production_version(model_name, production_alias)
    should_promote = True

    if prod_version is not None and prod_version != version:
        prod_mv = client.get_model_version(model_name, prod_version)
        prod_run = client.get_run(prod_mv.run_id)
        prod_metric = prod_run.data.metrics.get(promotion_metric)

        if prod_metric is not None:
            challenger_wins = (
                best_metric < prod_metric if lower_is_better else best_metric > prod_metric
            )
            delta = abs(best_metric - prod_metric)
            logger.info(
                f"Challenger ({promotion_metric}={best_metric:.4f}) vs "
                f"Champion ({promotion_metric}={prod_metric:.4f}) | "
                f"Challenger wins: {challenger_wins} (Δ={delta:.4f})"
            )
            should_promote = challenger_wins
        else:
            logger.warning("Could not read champion metric — promoting challenger by default.")

    if should_promote:
        set_alias(model_name, version, production_alias)
        logger.info(f"Promoted v{version} to Production.")
    else:
        logger.info(f"Champion retained at v{prod_version}. Challenger v{version} stays in Staging.")

    return version


def list_model_versions(model_name: str) -> None:
    """Print a summary of all registered versions for a model."""
    client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            logger.info(f"No versions found for '{model_name}'.")
            return
        logger.info(f"\n{'='*60}")
        logger.info(f"Model: {model_name}  ({len(versions)} version(s))")
        logger.info(f"{'='*60}")
        for v in sorted(versions, key=lambda x: int(x.version)):
            aliases = ", ".join(v.aliases) if v.aliases else "—"
            logger.info(f"  v{v.version:<4} | run={v.run_id[:8]}... | aliases=[{aliases}]")
        logger.info(f"{'='*60}\n")
    except Exception as e:
        logger.warning(f"Could not list model versions: {e}")
