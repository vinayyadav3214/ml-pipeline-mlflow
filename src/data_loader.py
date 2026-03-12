"""Data loading and splitting for the California Housing dataset."""

import logging
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from typing import Tuple

logger = logging.getLogger(__name__)


def load_dataset() -> pd.DataFrame:
    """Load California Housing dataset and return as a DataFrame."""
    logger.info("Loading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Features: {list(housing.feature_names)}")
    logger.info(f"Target: MedHouseVal (median house value in $100,000s)")
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = "MedHouseVal",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Split data into train, validation, and test sets.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # First split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Then split remaining into train and val
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction, random_state=random_state
    )

    logger.info(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_data_stats(df: pd.DataFrame) -> dict:
    """Compute basic descriptive statistics for logging."""
    stats = {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "target_mean": float(df["MedHouseVal"].mean()),
        "target_std": float(df["MedHouseVal"].std()),
        "target_min": float(df["MedHouseVal"].min()),
        "target_max": float(df["MedHouseVal"].max()),
    }
    return stats
