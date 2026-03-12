"""Feature engineering pipeline: scaling, interaction features, selection."""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Adds domain-specific engineered features for the California Housing dataset.

    New features:
        - rooms_per_household     : AveRooms  * AveOccup  (density proxy)
        - bedrooms_per_room       : AveBedrms / AveRooms  (bedroom ratio)
        - population_per_household: Population / AveOccup
        - income_x_rooms          : MedInc * AveRooms
        - log_population          : log1p(Population)
        - geo_cluster             : Latitude - Longitude   (crude geo feature)
    """

    ORIGINAL_COLS = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                     "Population", "AveOccup", "Latitude", "Longitude"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.ORIGINAL_COLS) if not isinstance(X, pd.DataFrame) else X.copy()
        eps = 1e-6

        X["rooms_per_household"] = X["AveRooms"] * X["AveOccup"]
        X["bedrooms_per_room"] = X["AveBedrms"] / (X["AveRooms"] + eps)
        X["population_per_household"] = X["Population"] / (X["AveOccup"] + eps)
        X["income_x_rooms"] = X["MedInc"] * X["AveRooms"]
        X["log_population"] = np.log1p(X["Population"])
        X["geo_cluster"] = X["Latitude"] - X["Longitude"]

        logger.debug(f"Feature engineering produced {X.shape[1]} features")
        return X.values

    def get_feature_names_out(self, input_features=None):
        return self.ORIGINAL_COLS + [
            "rooms_per_household", "bedrooms_per_room",
            "population_per_household", "income_x_rooms",
            "log_population", "geo_cluster",
        ]


def build_feature_pipeline(
    scale: bool = True,
    add_polynomial: bool = True,
    poly_degree: int = 2,
    poly_interaction_only: bool = True,
    feature_selection: bool = True,
    k_best: int = 15,
) -> Pipeline:
    """
    Build a scikit-learn feature engineering pipeline.

    Steps:
        1. DomainFeatureEngineer  — hand-crafted features
        2. StandardScaler         — zero-mean, unit-variance (optional)
        3. PolynomialFeatures     — interaction terms (optional)
        4. SelectKBest            — univariate feature selection (optional)
    """
    steps = [("domain_features", DomainFeatureEngineer())]

    if scale:
        steps.append(("scaler", StandardScaler()))

    if add_polynomial:
        steps.append((
            "poly",
            PolynomialFeatures(degree=poly_degree,
                               interaction_only=poly_interaction_only,
                               include_bias=False),
        ))

    if feature_selection:
        steps.append(("select_k_best", SelectKBest(score_func=f_regression, k=k_best)))

    pipeline = Pipeline(steps)
    logger.info(f"Feature pipeline built: {[s[0] for s in steps]}")
    return pipeline


def get_feature_names(pipeline: Pipeline, input_columns: list) -> list:
    """Extract feature names after transformation (best-effort)."""
    try:
        names = input_columns
        for name, step in pipeline.steps:
            if hasattr(step, "get_feature_names_out"):
                names = list(step.get_feature_names_out(names))
        return names
    except Exception:
        return [f"feature_{i}" for i in range(100)]
