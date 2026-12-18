
"""
Shared dataset loader for Wildfire Risk Prediction.

Responsibilities:
- Load model-ready Parquet datasets.
- Load physical and virtual feature sets.
- Validate dataset integrity.
- Separate features, target and metadata.
- Preserve original feature order and class distribution.

No model training, sampling, scaling or PCA is performed.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from model_config import (
    HORIZONS,
    SPLITS,
    SPLIT_DATES,
    TARGET_COLUMN,
    METADATA_COLUMNS,
    FORBIDDEN_FEATURES,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_TOTAL_COLUMNS,
    EXPECTED_CELL_COUNT,
    EXPECTED_SPLIT_ROWS,
    EXPECTED_POSITIVE_COUNTS,
    DEFAULT_FEATURE_SET,
    FEATURE_SETS,
    FIXED_FEATURE_COUNTS,
    VIRTUAL_FEATURE_SETS,
    DATA_DEPENDENT_FEATURE_SETS,
    CALENDAR_FEATURES,
    STATIC_FEATURES,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    PILOT_HORIZON,
    get_dataset_path,
    get_feature_set_path,
    validate_horizon,
)


# =========================================================
# 1. DATASET STRUCTURE
# =========================================================

@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    feature_names: list[str]
    horizon: int
    split: str
    feature_set: str


# =========================================================
# 2. FEATURE SET VALIDATION
# =========================================================

def _validate_feature_names(
    features: list[str],
    feature_set: str,
) -> None:

    if not isinstance(features, list) or not features:
        raise ValueError("Feature list must be a non-empty list.")

    if not all(
        isinstance(feature, str) and feature.strip()
        for feature in features
    ):
        raise ValueError("Feature names must be non-empty strings.")

    if len(features) != len(set(features)):
        raise ValueError(
            f"Duplicate features in feature set: {feature_set}"
        )

    forbidden = set(features).intersection(FORBIDDEN_FEATURES)

    if forbidden:
        raise ValueError(
            f"Forbidden features detected: {sorted(forbidden)}"
        )

    if len(features) > EXPECTED_FEATURE_COUNT:
        raise ValueError("Feature count exceeds expected maximum.")

    expected_count = FIXED_FEATURE_COUNTS.get(feature_set)

    if expected_count is not None:
        if len(features) != expected_count:
            raise ValueError(
                f"{feature_set}: expected {expected_count} features, "
                f"found {len(features)}."
            )


# =========================================================
# 3. FEATURE SET LOADER
# =========================================================

def load_feature_set(
    horizon: int,
    feature_set: str = DEFAULT_FEATURE_SET,
) -> list[str]:

    validate_horizon(horizon)

    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set: {feature_set}"
        )

    # Virtual feature sets do not have physical JSON files.
    if feature_set in VIRTUAL_FEATURE_SETS:

        if feature_set == "calendar_elevation":
            features = [
                *CALENDAR_FEATURES,
                *STATIC_FEATURES,
            ]

        else:
            raise ValueError(
                f"Unsupported virtual feature set: {feature_set}"
            )

        _validate_feature_names(features, feature_set)

        return features

    # Physical feature sets.
    path = get_feature_set_path(horizon, feature_set)

    if not path.is_file():
        raise FileNotFoundError(
            f"Feature set file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    required_keys = {
        "horizon",
        "feature_set",
        "feature_count",
        "features",
    }

    missing_keys = required_keys.difference(payload)

    if missing_keys:
        raise ValueError(
            f"Missing JSON fields: {sorted(missing_keys)}"
        )

    if payload["horizon"] != horizon:
        raise ValueError(
            f"Feature set horizon mismatch: {path}"
        )

    if payload["feature_set"] != feature_set:
        raise ValueError(
            f"Feature set name mismatch: {path}"
        )

    features = payload["features"]

    _validate_feature_names(features, feature_set)

    if payload["feature_count"] != len(features):
        raise ValueError(
            f"JSON feature count mismatch: {path}"
        )

    return features


# =========================================================
# 4. PARQUET SCHEMA VALIDATION
# =========================================================

def _validate_parquet_schema(
    path,
    horizon: int,
    features: list[str],
) -> None:

    schema = pq.read_schema(path)
    columns = schema.names

    if len(columns) != len(set(columns)):
        raise ValueError(
            f"Duplicate Parquet columns: {path}"
        )

    if len(columns) != EXPECTED_TOTAL_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_COLUMNS} columns, "
            f"found {len(columns)}."
        )

    full_features = load_feature_set(horizon, "full")

    expected_columns = {
        *METADATA_COLUMNS,
        *full_features,
        TARGET_COLUMN,
    }

    missing = expected_columns.difference(columns)
    unexpected = set(columns).difference(expected_columns)

    if missing:
        raise ValueError(
            f"Missing Parquet columns: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unexpected Parquet columns: {sorted(unexpected)}"
        )

    invalid_features = set(features).difference(full_features)

    if invalid_features:
        raise ValueError(
            f"Unknown model features: {sorted(invalid_features)}"
        )


# =========================================================
# 5. METADATA VALIDATION
# =========================================================

def _validate_metadata(
    metadata: pd.DataFrame,
    split: str,
    horizon: int,
) -> None:

    if metadata.isna().any().any():
        raise ValueError("Missing values detected in metadata.")

    if metadata.duplicated(
        subset=["cell_id", "date"]
    ).any():
        raise ValueError(
            "Duplicate cell_id + date combinations detected."
        )

    dates = metadata["date"]

    if not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Non-daily timestamps detected.")

    expected_start = pd.Timestamp(
        SPLIT_DATES[split]["start"]
    )

    expected_end = pd.Timestamp(
        SPLIT_DATES[split]["end"]
    )

    if dates.min() != expected_start:
        raise ValueError(
            f"Invalid start date: {dates.min()}"
        )

    if dates.max() != expected_end:
        raise ValueError(
            f"Invalid end date: {dates.max()}"
        )

    expected_dates = pd.date_range(
        start=expected_start,
        end=expected_end,
        freq="D",
    )

    actual_dates = pd.DatetimeIndex(
        dates.unique()
    ).sort_values()

    # Normalize datetime resolution before comparison.
    actual_dates = actual_dates.as_unit("ns")
    expected_dates = expected_dates.as_unit("ns")

    missing_dates = expected_dates.difference(actual_dates)
    unexpected_dates = actual_dates.difference(expected_dates)

    if len(missing_dates) > 0 or len(unexpected_dates) > 0:
        raise ValueError(
            f"Missing or unexpected dates in {split}.\n"
            f"Expected date count: {len(expected_dates)}\n"
            f"Actual date count: {len(actual_dates)}\n"
            f"Missing dates: {missing_dates.tolist()}\n"
            f"Unexpected dates: {unexpected_dates.tolist()}"
        )

    unique_cells = metadata["cell_id"].nunique()

    if unique_cells != EXPECTED_CELL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CELL_COUNT} cells, "
            f"found {unique_cells}."
        )

    daily_cell_counts = (
        metadata.groupby("date")["cell_id"]
        .nunique()
    )

    if not daily_cell_counts.eq(EXPECTED_CELL_COUNT).all():
        raise ValueError(
            "Invalid daily cell counts detected."
        )

    coordinates = metadata[
        ["latitude", "longitude"]
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(coordinates).all():
        raise ValueError("Invalid geographical coordinates.")

    expected_origin = (
        dates - pd.Timedelta(days=horizon)
    )

    if not metadata["forecast_origin"].equals(expected_origin):
        raise ValueError("Invalid forecast origin values.")

    if not metadata["forecast_origin"].lt(dates).all():
        raise ValueError(
            "Forecast origin must precede target date."
        )


# =========================================================
# 6. TARGET VALIDATION
# =========================================================

def _validate_target(
    y: pd.Series,
    split: str,
) -> None:

    if y.isna().any():
        raise ValueError("Missing target values detected.")

    actual_classes = set(y.unique())

    expected_classes = {
        NEGATIVE_CLASS,
        POSITIVE_CLASS,
    }

    if actual_classes != expected_classes:
        raise ValueError(
            f"Invalid target classes: {actual_classes}"
        )

    positive_count = int(
        y.eq(POSITIVE_CLASS).sum()
    )

    expected_positive_count = EXPECTED_POSITIVE_COUNTS[split]

    if positive_count != expected_positive_count:
        raise ValueError(
            f"{split}: expected {expected_positive_count} "
            f"positive samples, found {positive_count}."
        )


# =========================================================
# 7. MODEL FEATURE VALIDATION
# =========================================================

def _validate_features(
    X: pd.DataFrame,
    feature_names: list[str],
) -> None:

    if X.columns.tolist() != feature_names:
        raise ValueError("Feature order mismatch.")

    forbidden = set(X.columns).intersection(
        FORBIDDEN_FEATURES
    )

    if forbidden:
        raise ValueError(
            f"Forbidden model inputs: {sorted(forbidden)}"
        )

    non_numeric = [
        column
        for column in X.columns
        if not pd.api.types.is_numeric_dtype(X[column])
    ]

    if non_numeric:
        raise ValueError(
            f"Non-numeric features: {non_numeric}"
        )

    missing_columns = X.columns[
        X.isna().any()
    ].tolist()

    if missing_columns:
        raise ValueError(
            f"Missing feature values: {missing_columns}"
        )

    # Validate column by column to reduce memory usage.
    infinite_columns = [
        column
        for column in X.columns
        if not np.isfinite(
            X[column].to_numpy()
        ).all()
    ]

    if infinite_columns:
        raise ValueError(
            f"Infinite feature values: {infinite_columns}"
        )


# =========================================================
# 8. MAIN DATASET LOADER
# =========================================================

def load_dataset(
    horizon: int,
    split: str,
    feature_set: str = DEFAULT_FEATURE_SET,
    *,
    for_cv: bool = False,
) -> Dataset:

    validate_horizon(horizon)

    if split not in SPLITS:
        raise ValueError(
            f"Invalid split: {split}. Allowed: {SPLITS}"
        )

    # CV must use the original training period only.
    if for_cv:

        if split != "train":
            raise ValueError(
                "Temporal CV can only use the training dataset."
            )

        if feature_set in DATA_DEPENDENT_FEATURE_SETS:
            raise ValueError(
                f"{feature_set} must be recomputed inside each "
                "training fold. Load full or a structural "
                "feature set instead."
            )

    feature_names = load_feature_set(
        horizon,
        feature_set,
    )

    path = get_dataset_path(horizon, split)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    _validate_parquet_schema(
        path,
        horizon,
        feature_names,
    )

    required_columns = [
        *METADATA_COLUMNS,
        *feature_names,
        TARGET_COLUMN,
    ]

    # Read only required columns to reduce memory usage.
    df = pd.read_parquet(
        path,
        columns=required_columns,
        engine="pyarrow",
    )

    df.reset_index(drop=True, inplace=True)

    expected_rows = EXPECTED_SPLIT_ROWS[split]

    if len(df) != expected_rows:
        raise ValueError(
            f"{split}: expected {expected_rows} rows, "
            f"found {len(df)}."
        )

    # Separate metadata.
    metadata = df.loc[
        :, list(METADATA_COLUMNS)
    ].copy()

    metadata["date"] = pd.to_datetime(
        metadata["date"],
        errors="raise",
    )

    metadata["forecast_origin"] = (
        metadata["date"]
        - pd.Timedelta(days=horizon)
    )

    # Separate target.
    y = df[TARGET_COLUMN].copy()

    # Preserve the exact feature order from JSON.
    X = df.loc[:, feature_names].copy()

    del df

    # Validate all components.
    _validate_metadata(
        metadata,
        split,
        horizon,
    )

    _validate_target(y, split)

    _validate_features(X, feature_names)

    if not (
        X.index.equals(y.index)
        and X.index.equals(metadata.index)
    ):
        raise ValueError(
            "X, y and metadata indices do not match."
        )

    return Dataset(
        X=X,
        y=y,
        metadata=metadata,
        feature_names=feature_names,
        horizon=horizon,
        split=split,
        feature_set=feature_set,
    )


# =========================================================
# 9. DATASET SUMMARY
# =========================================================

def print_dataset_summary(dataset: Dataset) -> None:

    positive_count = int(
        dataset.y.eq(POSITIVE_CLASS).sum()
    )

    negative_count = int(
        dataset.y.eq(NEGATIVE_CLASS).sum()
    )

    print("=" * 65)
    print("DATASET LOADER SUMMARY")
    print("=" * 65)

    print(f"Horizon          : {dataset.horizon}d")
    print(f"Split            : {dataset.split}")
    print(f"Feature set      : {dataset.feature_set}")
    print(f"Rows             : {len(dataset.X):,}")
    print(f"Features         : {len(dataset.feature_names)}")
    print(f"X shape          : {dataset.X.shape}")
    print(f"y shape          : {dataset.y.shape}")
    print(f"Metadata shape   : {dataset.metadata.shape}")

    print(
        f"Unique cells     : "
        f"{dataset.metadata['cell_id'].nunique()}"
    )

    print(
        f"Start date       : "
        f"{dataset.metadata['date'].min().date()}"
    )

    print(
        f"End date         : "
        f"{dataset.metadata['date'].max().date()}"
    )

    print(
        f"First origin     : "
        f"{dataset.metadata['forecast_origin'].min().date()}"
    )

    print(
        f"Last origin      : "
        f"{dataset.metadata['forecast_origin'].max().date()}"
    )

    print(f"Negative samples : {negative_count:,}")
    print(f"Positive samples : {positive_count:,}")

    print(
        f"Positive ratio   : "
        f"{positive_count / len(dataset.y):.4%}"
    )

    print("-" * 65)
    print("All dataset validation checks passed.")
    print("Models trained: 0")
    print("Sampling applied: 0")
    print("Datasets modified: 0")
    print("=" * 65)


# =========================================================
# 10. PILOT TEST
# =========================================================

if __name__ == "__main__":

    dataset = load_dataset(
        horizon=PILOT_HORIZON,
        split="train",
        feature_set="full",
        for_cv=True,
    )

    print_dataset_summary(dataset)
