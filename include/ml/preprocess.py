"""
PropVal Analytics — Data Validation & Preprocessing Module
========================================================
Provides schema validation, null checks, domain-range assertions, and the
shared scikit-learn preprocessing transformer so preprocessing always travels
inside the serialized model Pipeline.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate column schema, non-empty shape, null values, numeric dtypes, and domain bounds."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    # Domain-range assertions for California Housing features
    violations: list[str] = []
    if (df["MedInc"] <= 0).any():
        violations.append("MedInc <= 0")
    if (df["HouseAge"] < 0).any():
        violations.append("HouseAge < 0")
    if (df["AveRooms"] <= 0).any():
        violations.append("AveRooms <= 0")
    if (df["AveBedrms"] <= 0).any():
        violations.append("AveBedrms <= 0")
    if (df["Population"] <= 0).any():
        violations.append("Population <= 0")
    if (df["AveOccup"] <= 0).any():
        violations.append("AveOccup <= 0")
    if ((df["Latitude"] < 32.0) | (df["Latitude"] > 42.5)).any():
        violations.append("Latitude outside [32.0, 42.5]")
    if ((df["Longitude"] < -125.0) | (df["Longitude"] > -114.0)).any():
        violations.append("Longitude outside [-125.0, -114.0]")
    if require_target and (df[TARGET_COLUMN] <= 0).any():
        violations.append("MedHouseVal <= 0")

    if violations:
        raise ValueError(f"Domain-range validation failed: {', '.join(violations)}")


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled DataFrame and return ordered (X, y)."""
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return a reusable scikit-learn preprocessing pipeline for numeric features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
