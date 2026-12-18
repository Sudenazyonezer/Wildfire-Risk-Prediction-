
"""
Temporal cross-validation for Wildfire Risk Prediction.

- Expanding-window cross-validation.
- Date-based splitting.
- Positional indices for pandas iloc.
- Strict forecast origin protection.
- Complete daily grid preservation.

No model training, sampling or preprocessing is performed.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from model_config import (
    CV_FOLDS,
    SPLIT_DATES,
    EXPECTED_CELL_COUNT,
    EXPECTED_SPLIT_ROWS,
    STRICT_FORECAST_ORIGIN,
    POSITIVE_CLASS,
    NEGATIVE_CLASS,
    PILOT_HORIZON,
    validate_horizon,
)


# =========================================================
# 1. FOLD STRUCTURE
# =========================================================

@dataclass
class TemporalFold:
    fold_id: int
    horizon: int

    train_indices: np.ndarray
    validation_indices: np.ndarray

    train_start: pd.Timestamp
    train_end: pd.Timestamp

    validation_start: pd.Timestamp
    validation_end: pd.Timestamp

    first_validation_origin: pd.Timestamp


# =========================================================
# 2. METADATA VALIDATION
# =========================================================

def _validate_cv_metadata(
    metadata: pd.DataFrame,
    horizon: int,
) -> pd.Series:

    validate_horizon(horizon)

    required_columns = {
        "cell_id",
        "date",
        "forecast_origin",
    }

    missing = required_columns.difference(
        metadata.columns
    )

    if missing:
        raise ValueError(
            f"Missing CV metadata columns: {sorted(missing)}"
        )

    if metadata.empty:
        raise ValueError("CV metadata is empty.")

    if metadata[list(required_columns)].isna().any().any():
        raise ValueError("Missing CV metadata values.")

    dates = pd.to_datetime(
        metadata["date"],
        errors="raise",
    ).dt.as_unit("ns")

    origins = pd.to_datetime(
        metadata["forecast_origin"],
        errors="raise",
    ).dt.as_unit("ns")

    if not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Non-daily target dates detected.")

    if not origins.eq(
        dates - pd.Timedelta(days=horizon)
    ).all():
        raise ValueError("Incorrect forecast origins.")

    train_start = pd.Timestamp(
        SPLIT_DATES["train"]["start"]
    )

    train_end = pd.Timestamp(
        SPLIT_DATES["train"]["end"]
    )

    if not dates.between(train_start, train_end).all():
        raise ValueError(
            "Temporal CV must only contain training-period data."
        )

    if len(metadata) != EXPECTED_SPLIT_ROWS["train"]:
        raise ValueError(
            "Temporal CV requires the complete training dataset."
        )

    keys = pd.DataFrame({
        "cell_id": metadata["cell_id"].to_numpy(),
        "date": dates.to_numpy(),
    })

    if keys.duplicated().any():
        raise ValueError(
            "Duplicate cell-date combinations detected."
        )

    expected_dates = pd.date_range(
        train_start,
        train_end,
        freq="D",
    ).as_unit("ns")

    actual_dates = pd.DatetimeIndex(
        dates.unique()
    ).sort_values().as_unit("ns")

    if not actual_dates.equals(expected_dates):
        raise ValueError(
            "Missing or unexpected training dates."
        )

    if metadata["cell_id"].nunique() != EXPECTED_CELL_COUNT:
        raise ValueError("Unexpected grid cell count.")

    daily_counts = (
        keys.groupby("date")["cell_id"]
        .nunique()
    )

    if not daily_counts.eq(EXPECTED_CELL_COUNT).all():
        raise ValueError(
            "Incomplete daily grid detected."
        )

    return dates


# =========================================================
# 3. CREATE TEMPORAL FOLDS
# =========================================================

def create_temporal_folds(
    metadata: pd.DataFrame,
    horizon: int,
) -> list[TemporalFold]:

    dates = _validate_cv_metadata(
        metadata,
        horizon,
    )

    if not CV_FOLDS:
        raise ValueError("CV_FOLDS is not configured.")

    folds = []

    for config in CV_FOLDS:

        train_start = pd.Timestamp(
            config["train_start"]
        )

        train_end = pd.Timestamp(
            config["train_end"]
        )

        validation_start = pd.Timestamp(
            config["validation_start"]
        )

        validation_end = pd.Timestamp(
            config["validation_end"]
        )

        train_mask = dates.between(
            train_start,
            train_end,
        )

        validation_mask = dates.between(
            validation_start,
            validation_end,
        )

        # Positional indices, not DataFrame index labels.
        train_indices = np.flatnonzero(
            train_mask.to_numpy()
        )

        validation_indices = np.flatnonzero(
            validation_mask.to_numpy()
        )

        if len(train_indices) == 0:
            raise ValueError(
                f"Fold {config['fold_id']}: empty training set."
            )

        if len(validation_indices) == 0:
            raise ValueError(
                f"Fold {config['fold_id']}: empty validation set."
            )

        first_validation_origin = (
            validation_start
            - pd.Timedelta(days=horizon)
        )

        fold = TemporalFold(
            fold_id=config["fold_id"],
            horizon=horizon,
            train_indices=train_indices,
            validation_indices=validation_indices,
            train_start=train_start,
            train_end=train_end,
            validation_start=validation_start,
            validation_end=validation_end,
            first_validation_origin=first_validation_origin,
        )

        folds.append(fold)

    validate_temporal_folds(
        folds,
        metadata,
        horizon,
    )

    return folds


# =========================================================
# 4. FOLD VALIDATION
# =========================================================

def validate_temporal_folds(
    folds: list[TemporalFold],
    metadata: pd.DataFrame,
    horizon: int,
) -> None:

    dates = _validate_cv_metadata(
        metadata,
        horizon,
    )

    origins = pd.to_datetime(
        metadata["forecast_origin"],
        errors="raise",
    ).dt.as_unit("ns")

    if len(folds) != len(CV_FOLDS):
        raise ValueError("Incorrect number of CV folds.")

    previous_train_indices = None
    previous_validation_indices = None

    used_validation_indices = set()

    for fold, config in zip(folds, CV_FOLDS):

        prefix = f"Fold {fold.fold_id}"

        if fold.fold_id != config["fold_id"]:
            raise ValueError(
                f"{prefix}: incorrect fold ID."
            )

        if fold.horizon != horizon:
            raise ValueError(
                f"{prefix}: horizon mismatch."
            )

        train_idx = fold.train_indices
        val_idx = fold.validation_indices

        # Validate positional index arrays.
        for name, indices in (
            ("train", train_idx),
            ("validation", val_idx),
        ):

            if not isinstance(indices, np.ndarray):
                raise ValueError(
                    f"{prefix}: invalid {name} indices."
                )

            if indices.ndim != 1:
                raise ValueError(
                    f"{prefix}: indices must be one-dimensional."
                )

            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(
                    f"{prefix}: indices must be integers."
                )

            if len(indices) == 0:
                raise ValueError(
                    f"{prefix}: empty {name} indices."
                )

            if indices.min() < 0 or indices.max() >= len(metadata):
                raise ValueError(
                    f"{prefix}: index out of bounds."
                )

            if len(np.unique(indices)) != len(indices):
                raise ValueError(
                    f"{prefix}: duplicate indices."
                )

        # Train and validation rows cannot overlap.
        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError(
                f"{prefix}: train-validation overlap."
            )

        train_dates = dates.iloc[train_idx]
        validation_dates = dates.iloc[val_idx]

        validation_origins = origins.iloc[val_idx]

        # Verify stored dates against the shared config.
        for field in (
            "train_start",
            "train_end",
            "validation_start",
            "validation_end",
        ):

            expected = pd.Timestamp(config[field])

            if getattr(fold, field) != expected:
                raise ValueError(
                    f"{prefix}: incorrect {field}."
                )

        # Reconstruct the exact expected positional indices.
        expected_train = np.flatnonzero(
            dates.between(
                fold.train_start,
                fold.train_end,
            ).to_numpy()
        )

        expected_validation = np.flatnonzero(
            dates.between(
                fold.validation_start,
                fold.validation_end,
            ).to_numpy()
        )

        if not np.array_equal(
            np.sort(train_idx),
            expected_train,
        ):
            raise ValueError(
                f"{prefix}: incomplete or incorrect training rows."
            )

        if not np.array_equal(
            np.sort(val_idx),
            expected_validation,
        ):
            raise ValueError(
                f"{prefix}: incomplete or incorrect validation rows."
            )

        # All training labels must precede validation dates.
        if train_dates.max() >= validation_dates.min():
            raise ValueError(
                f"{prefix}: temporal overlap."
            )

        # Strict label availability protection.
        first_origin = validation_origins.min()

        if fold.first_validation_origin != first_origin:
            raise ValueError(
                f"{prefix}: incorrect first validation origin."
            )

        if STRICT_FORECAST_ORIGIN:

            if train_dates.max() >= first_origin:
                raise ValueError(
                    f"{prefix}: forecast origin leakage."
                )

        else:

            if train_dates.max() > first_origin:
                raise ValueError(
                    f"{prefix}: forecast origin leakage."
                )

        # Validation folds must not overlap each other.
        current_validation = set(val_idx.tolist())

        if used_validation_indices.intersection(
            current_validation
        ):
            raise ValueError(
                f"{prefix}: overlapping validation folds."
            )

        used_validation_indices.update(
            current_validation
        )

        # Expanding-window validation.
        if previous_train_indices is not None:

            if len(train_idx) <= len(previous_train_indices):
                raise ValueError(
                    f"{prefix}: training window did not expand."
                )

            if not np.isin(
                previous_train_indices,
                train_idx,
            ).all():
                raise ValueError(
                    f"{prefix}: previous training rows missing."
                )

            if not np.isin(
                previous_validation_indices,
                train_idx,
            ).all():
                raise ValueError(
                    f"{prefix}: previous validation rows missing "
                    "from the expanded training window."
                )

        previous_train_indices = train_idx
        previous_validation_indices = val_idx


# =========================================================
# 5. CLASS DISTRIBUTION VALIDATION
# =========================================================

def validate_fold_targets(
    folds: list[TemporalFold],
    y: pd.Series,
    metadata: pd.DataFrame,
) -> None:

    if not y.index.equals(metadata.index):
        raise ValueError(
            "Target and metadata indices do not match."
        )

    if y.isna().any():
        raise ValueError("Missing target values.")

    expected_classes = {
        NEGATIVE_CLASS,
        POSITIVE_CLASS,
    }

    if set(y.unique()) != expected_classes:
        raise ValueError("Invalid target classes.")

    for fold in folds:

        train_y = y.iloc[fold.train_indices]
        validation_y = y.iloc[fold.validation_indices]

        if set(train_y.unique()) != expected_classes:
            raise ValueError(
                f"Fold {fold.fold_id}: "
                "training set does not contain both classes."
            )

        if set(validation_y.unique()) != expected_classes:
            raise ValueError(
                f"Fold {fold.fold_id}: "
                "validation set does not contain both classes."
            )


# =========================================================
# 6. FOLD SUMMARY TABLE
# =========================================================

def build_fold_summary(
    folds: list[TemporalFold],
    metadata: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:

    if not folds:
        raise ValueError("No temporal folds provided.")

    validate_temporal_folds(
        folds,
        metadata,
        folds[0].horizon,
    )

    validate_fold_targets(
        folds,
        y,
        metadata,
    )

    records = []

    for fold in folds:

        train_y = y.iloc[fold.train_indices]
        validation_y = y.iloc[fold.validation_indices]

        train_positive = int(
            train_y.eq(POSITIVE_CLASS).sum()
        )

        validation_positive = int(
            validation_y.eq(POSITIVE_CLASS).sum()
        )

        train_negative = int(
            train_y.eq(NEGATIVE_CLASS).sum()
        )

        validation_negative = int(
            validation_y.eq(NEGATIVE_CLASS).sum()
        )

        records.append({
            "horizon": fold.horizon,
            "fold_id": fold.fold_id,

            "train_start": fold.train_start.date().isoformat(),
            "train_end": fold.train_end.date().isoformat(),

            "validation_start": (
                fold.validation_start.date().isoformat()
            ),

            "validation_end": (
                fold.validation_end.date().isoformat()
            ),

            "first_validation_origin": (
                fold.first_validation_origin.date().isoformat()
            ),

            "gap_days": (
                fold.validation_start - fold.train_end
            ).days - 1,

            "origin_margin_days": (
                fold.first_validation_origin - fold.train_end
            ).days,

            "train_rows": len(train_y),
            "validation_rows": len(validation_y),

            "train_negative": train_negative,
            "train_positive": train_positive,

            "validation_negative": validation_negative,
            "validation_positive": validation_positive,

            "train_positive_ratio": (
                train_positive / len(train_y)
            ),

            "validation_positive_ratio": (
                validation_positive / len(validation_y)
            ),
        })

    return pd.DataFrame(records)


# =========================================================
# 7. SCIKIT-LEARN COMPATIBLE SPLITS
# =========================================================

def get_cv_splits(
    folds: list[TemporalFold],
) -> list[tuple[np.ndarray, np.ndarray]]:

    return [
        (
            fold.train_indices.copy(),
            fold.validation_indices.copy(),
        )
        for fold in folds
    ]


# =========================================================
# 8. PILOT TEST
# =========================================================

def main():

    from data_loader import load_dataset

    print("=" * 75)
    print("TEMPORAL CROSS-VALIDATION")
    print("=" * 75)

    # Only metadata and target are needed for this test.
    # Load one feature to minimize memory consumption.
    dataset = load_dataset(
        horizon=PILOT_HORIZON,
        split="train",
        feature_set="elevation_only",
        for_cv=True,
    )

    folds = create_temporal_folds(
        metadata=dataset.metadata,
        horizon=dataset.horizon,
    )

    summary = build_fold_summary(
        folds=folds,
        metadata=dataset.metadata,
        y=dataset.y,
    )

    print(f"\nHorizon: {dataset.horizon}d")
    print(f"Number of folds: {len(folds)}")
    print(f"Total training rows: {len(dataset.y):,}")

    for record in summary.to_dict("records"):

        print("\n" + "-" * 75)
        print(f"FOLD {record['fold_id']}")
        print("-" * 75)

        print(
            f"Train dates: "
            f"{record['train_start']} -> "
            f"{record['train_end']}"
        )

        print(
            f"Validation dates: "
            f"{record['validation_start']} -> "
            f"{record['validation_end']}"
        )

        print(
            f"First validation origin: "
            f"{record['first_validation_origin']}"
        )

        print(f"Gap days: {record['gap_days']}")

        print(
            f"Forecast origin margin: "
            f"{record['origin_margin_days']} days"
        )

        print(f"Train rows: {record['train_rows']:,}")

        print(
            f"Validation rows: "
            f"{record['validation_rows']:,}"
        )

        print(
            f"Train class distribution: "
            f"0={record['train_negative']:,}, "
            f"1={record['train_positive']:,}"
        )

        print(
            f"Validation class distribution: "
            f"0={record['validation_negative']:,}, "
            f"1={record['validation_positive']:,}"
        )

        print(
            f"Train positive ratio: "
            f"{record['train_positive_ratio']:.4%}"
        )

        print(
            f"Validation positive ratio: "
            f"{record['validation_positive_ratio']:.4%}"
        )

        print("Fold validation: PASS")

    print("\n" + "=" * 75)
    print("All temporal folds validated successfully.")
    print("Models trained: 0")
    print("Sampling applied: 0")
    print("Datasets modified: 0")
    print("=" * 75)


if __name__ == "__main__":
    main()
