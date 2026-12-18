
"""
Validation suite for temporal cross-validation.

Validates all horizons, expanding-window folds,
forecast origin protection, positional indices,
class distributions and invalid input rejection.

No model training, sampling or dataset modification.
"""

import gc
from dataclasses import replace

import numpy as np
import pandas as pd

from data_loader import load_dataset

from temporal_cv import (
    create_temporal_folds,
    validate_temporal_folds,
    validate_fold_targets,
    build_fold_summary,
    get_cv_splits,
)

from model_config import (
    HORIZONS,
    CV_FOLDS,
    EXPECTED_CELL_COUNT,
    PILOT_HORIZON,
    MODELING_DIR,
    POSITIVE_CLASS,
    NEGATIVE_CLASS,
)


# =========================================================
# 1. TEST TRACKING
# =========================================================

RESULTS = []


def check(name, condition):

    passed = bool(condition)

    RESULTS.append((name, passed))

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")


def expect_error(
    name,
    function,
    *args,
    expected_exception=ValueError,
    **kwargs,
):

    try:
        function(*args, **kwargs)

    except expected_exception:
        check(name, True)

    except Exception as error:
        check(name, False)
        print(f"  Unexpected error: {error}")

    else:
        check(name, False)
        print("  Expected exception was not raised.")


# =========================================================
# 2. VALIDATE ALL HORIZONS
# =========================================================

def validate_all_horizons():

    summaries = []

    for horizon in HORIZONS:

        print("\n" + "=" * 70)
        print(f"HORIZON {horizon}d")
        print("=" * 70)

        dataset = load_dataset(
            horizon=horizon,
            split="train",
            feature_set="elevation_only",
            for_cv=True,
        )

        metadata = dataset.metadata
        y = dataset.y

        folds = create_temporal_folds(
            metadata,
            horizon,
        )

        validate_fold_targets(
            folds,
            y,
            metadata,
        )

        check(
            f"H{horizon:02d}: correct fold count",
            len(folds) == len(CV_FOLDS),
        )

        previous_train = None
        previous_validation = None

        all_validation_indices = []

        for fold, config in zip(folds, CV_FOLDS):

            prefix = (
                f"H{horizon:02d} | Fold {fold.fold_id}"
            )

            train_idx = fold.train_indices
            val_idx = fold.validation_indices

            train_metadata = metadata.iloc[train_idx]
            val_metadata = metadata.iloc[val_idx]

            train_y = y.iloc[train_idx]
            val_y = y.iloc[val_idx]

            train_dates = train_metadata["date"]
            val_dates = val_metadata["date"]

            expected_train_days = (
                pd.Timestamp(config["train_end"])
                - pd.Timestamp(config["train_start"])
            ).days + 1

            expected_val_days = (
                pd.Timestamp(config["validation_end"])
                - pd.Timestamp(config["validation_start"])
            ).days + 1

            check(
                f"{prefix}: expected train rows",
                len(train_idx)
                == expected_train_days * EXPECTED_CELL_COUNT,
            )

            check(
                f"{prefix}: expected validation rows",
                len(val_idx)
                == expected_val_days * EXPECTED_CELL_COUNT,
            )

            check(
                f"{prefix}: train start",
                train_dates.min()
                == pd.Timestamp(config["train_start"]),
            )

            check(
                f"{prefix}: train end",
                train_dates.max()
                == pd.Timestamp(config["train_end"]),
            )

            check(
                f"{prefix}: validation start",
                val_dates.min()
                == pd.Timestamp(config["validation_start"]),
            )

            check(
                f"{prefix}: validation end",
                val_dates.max()
                == pd.Timestamp(config["validation_end"]),
            )

            check(
                f"{prefix}: no row overlap",
                np.intersect1d(
                    train_idx,
                    val_idx,
                ).size == 0,
            )

            check(
                f"{prefix}: no date overlap",
                train_dates.max() < val_dates.min(),
            )

            check(
                f"{prefix}: strict forecast origin",
                train_dates.max()
                < val_metadata["forecast_origin"].min(),
            )

            check(
                f"{prefix}: correct forecast origin",
                val_metadata["forecast_origin"].eq(
                    val_dates - pd.Timedelta(days=horizon)
                ).all(),
            )

            check(
                f"{prefix}: 30-day gap",
                (
                    val_dates.min() - train_dates.max()
                ).days - 1 == 30,
            )

            check(
                f"{prefix}: correct origin margin",
                (
                    val_metadata["forecast_origin"].min()
                    - train_dates.max()
                ).days == 31 - horizon,
            )

            check(
                f"{prefix}: complete training grids",
                train_metadata.groupby("date")["cell_id"]
                .nunique()
                .eq(EXPECTED_CELL_COUNT)
                .all(),
            )

            check(
                f"{prefix}: complete validation grids",
                val_metadata.groupby("date")["cell_id"]
                .nunique()
                .eq(EXPECTED_CELL_COUNT)
                .all(),
            )

            check(
                f"{prefix}: both training classes",
                set(train_y.unique())
                == {NEGATIVE_CLASS, POSITIVE_CLASS},
            )

            check(
                f"{prefix}: both validation classes",
                set(val_y.unique())
                == {NEGATIVE_CLASS, POSITIVE_CLASS},
            )

            check(
                f"{prefix}: excludes 2024 and 2025",
                train_dates.max().year <= 2023
                and val_dates.max().year <= 2023,
            )

            check(
                f"{prefix}: unique training indices",
                len(np.unique(train_idx)) == len(train_idx),
            )

            check(
                f"{prefix}: unique validation indices",
                len(np.unique(val_idx)) == len(val_idx),
            )

            if previous_train is not None:

                check(
                    f"{prefix}: expanding training size",
                    len(train_idx) > len(previous_train),
                )

                check(
                    f"{prefix}: previous train preserved",
                    np.isin(
                        previous_train,
                        train_idx,
                    ).all(),
                )

                check(
                    f"{prefix}: previous validation included",
                    np.isin(
                        previous_validation,
                        train_idx,
                    ).all(),
                )

            previous_train = train_idx
            previous_validation = val_idx

            all_validation_indices.append(val_idx)

        combined_validation = np.concatenate(
            all_validation_indices
        )

        check(
            f"H{horizon:02d}: disjoint validation folds",
            len(np.unique(combined_validation))
            == len(combined_validation),
        )

        summary = build_fold_summary(
            folds,
            metadata,
            y,
        )

        summaries.append(summary)

        # Scikit-learn compatible splits.
        cv_splits = get_cv_splits(folds)

        check(
            f"H{horizon:02d}: sklearn split count",
            len(cv_splits) == len(folds),
        )

        for fold, (train_idx, val_idx) in zip(
            folds,
            cv_splits,
        ):

            check(
                f"H{horizon:02d} | Fold {fold.fold_id}: "
                "sklearn train indices",
                np.array_equal(
                    train_idx,
                    fold.train_indices,
                ),
            )

            check(
                f"H{horizon:02d} | Fold {fold.fold_id}: "
                "sklearn validation indices",
                np.array_equal(
                    val_idx,
                    fold.validation_indices,
                ),
            )

        del dataset
        del metadata
        del y
        del folds
        del cv_splits
        del train_metadata
        del val_metadata
        del train_dates
        del val_dates
        del train_y
        del val_y

        gc.collect()

    return pd.concat(
        summaries,
        ignore_index=True,
    )


# =========================================================
# 3. CROSS-HORIZON CONSISTENCY
# =========================================================

def validate_cross_horizon_consistency(summary):

    print("\nCROSS-HORIZON CONSISTENCY")
    print("-" * 70)

    common_columns = [
        "train_start",
        "train_end",
        "validation_start",
        "validation_end",
        "gap_days",
        "train_rows",
        "validation_rows",
        "train_negative",
        "train_positive",
        "validation_negative",
        "validation_positive",
    ]

    for fold_id in summary["fold_id"].unique():

        fold_rows = summary.loc[
            summary["fold_id"] == fold_id
        ]

        check(
            f"Fold {fold_id}: all horizons present",
            set(fold_rows["horizon"]) == set(HORIZONS)
            and len(fold_rows) == len(HORIZONS),
        )

        for column in common_columns:

            check(
                f"Fold {fold_id}: common {column}",
                fold_rows[column].nunique() == 1,
            )


# =========================================================
# 4. INVALID METADATA TESTS
# =========================================================

def validate_invalid_metadata(metadata, horizon):

    print("\nINVALID METADATA VALIDATION")
    print("-" * 70)

    expect_error(
        "Invalid horizon rejected",
        create_temporal_folds,
        metadata,
        99,
    )

    expect_error(
        "Empty metadata rejected",
        create_temporal_folds,
        metadata.iloc[:0],
        horizon,
    )

    expect_error(
        "Missing date column rejected",
        create_temporal_folds,
        metadata.drop(columns=["date"]),
        horizon,
    )

    expect_error(
        "Missing forecast origin rejected",
        create_temporal_folds,
        metadata.drop(columns=["forecast_origin"]),
        horizon,
    )

    expect_error(
        "Incomplete training dataset rejected",
        create_temporal_folds,
        metadata.iloc[1:],
        horizon,
    )

    corrupted = metadata.copy()

    corrupted.iloc[0] = corrupted.iloc[1]

    expect_error(
        "Duplicate cell-date pair rejected",
        create_temporal_folds,
        corrupted,
        horizon,
    )

    del corrupted

    corrupted = metadata.copy()

    corrupted["forecast_origin"] += (
        pd.Timedelta(days=1)
    )

    expect_error(
        "Incorrect forecast origin rejected",
        create_temporal_folds,
        corrupted,
        horizon,
    )

    del corrupted

    corrupted = metadata.copy()

    corrupted["date"] = (
        corrupted["date"] + pd.DateOffset(years=5)
    )

    corrupted["forecast_origin"] = (
        corrupted["date"]
        - pd.Timedelta(days=horizon)
    )

    expect_error(
        "Out-of-training-period data rejected",
        create_temporal_folds,
        corrupted,
        horizon,
    )

    del corrupted

    corrupted = metadata.copy()

    corrupted.loc[
        corrupted.index[0],
        "cell_id",
    ] = None

    expect_error(
        "Missing cell ID rejected",
        create_temporal_folds,
        corrupted,
        horizon,
    )

    del corrupted

    gc.collect()


# =========================================================
# 5. INVALID FOLD TESTS
# =========================================================

def validate_invalid_folds(folds, metadata, horizon):

    print("\nINVALID FOLD VALIDATION")
    print("-" * 70)

    first = folds[0]

    expect_error(
        "Incorrect fold count rejected",
        validate_temporal_folds,
        folds[:-1],
        metadata,
        horizon,
    )

    def test_modified_fold(name, **changes):

        modified = replace(first, **changes)

        corrupted_folds = [
            modified,
            *folds[1:],
        ]

        expect_error(
            name,
            validate_temporal_folds,
            corrupted_folds,
            metadata,
            horizon,
        )

    test_modified_fold(
        "Incorrect fold ID rejected",
        fold_id=999,
    )

    test_modified_fold(
        "Incorrect fold horizon rejected",
        horizon=99,
    )

    test_modified_fold(
        "Empty training indices rejected",
        train_indices=np.array([], dtype=int),
    )

    test_modified_fold(
        "Empty validation indices rejected",
        validation_indices=np.array([], dtype=int),
    )

    test_modified_fold(
        "Negative index rejected",
        train_indices=np.array([-1], dtype=int),
    )

    test_modified_fold(
        "Out-of-bounds index rejected",
        train_indices=np.array(
            [len(metadata)],
            dtype=int,
        ),
    )

    test_modified_fold(
        "Non-integer indices rejected",
        train_indices=np.array([0.5]),
    )

    test_modified_fold(
        "Duplicate indices rejected",
        train_indices=np.append(
            first.train_indices,
            first.train_indices[0],
        ),
    )

    test_modified_fold(
        "Train-validation overlap rejected",
        train_indices=np.append(
            first.train_indices,
            first.validation_indices[0],
        ),
    )

    test_modified_fold(
        "Incomplete training rows rejected",
        train_indices=first.train_indices[1:],
    )

    test_modified_fold(
        "Incomplete validation rows rejected",
        validation_indices=first.validation_indices[1:],
    )

    test_modified_fold(
        "Incorrect train end rejected",
        train_end=(
            first.train_end
            + pd.Timedelta(days=1)
        ),
    )

    test_modified_fold(
        "Incorrect validation start rejected",
        validation_start=(
            first.validation_start
            + pd.Timedelta(days=1)
        ),
    )

    test_modified_fold(
        "Incorrect stored forecast origin rejected",
        first_validation_origin=(
            first.first_validation_origin
            + pd.Timedelta(days=1)
        ),
    )


# =========================================================
# 6. INVALID TARGET TESTS
# =========================================================

def validate_invalid_targets(folds, metadata, y):

    print("\nINVALID TARGET VALIDATION")
    print("-" * 70)

    expect_error(
        "Target index mismatch rejected",
        validate_fold_targets,
        folds,
        y.iloc[1:],
        metadata,
    )

    corrupted = y.astype(float).copy()
    corrupted.iloc[0] = np.nan

    expect_error(
        "Missing target rejected",
        validate_fold_targets,
        folds,
        corrupted,
        metadata,
    )

    corrupted = y.copy()
    corrupted.iloc[0] = 2

    expect_error(
        "Invalid target class rejected",
        validate_fold_targets,
        folds,
        corrupted,
        metadata,
    )

    corrupted = y.copy()
    corrupted.iloc[:] = NEGATIVE_CLASS

    expect_error(
        "Single global class rejected",
        validate_fold_targets,
        folds,
        corrupted,
        metadata,
    )

    corrupted = y.copy()

    corrupted.iloc[
        folds[0].train_indices
    ] = NEGATIVE_CLASS

    expect_error(
        "Single training-fold class rejected",
        validate_fold_targets,
        folds,
        corrupted,
        metadata,
    )

    corrupted = y.copy()

    corrupted.iloc[
        folds[0].validation_indices
    ] = NEGATIVE_CLASS

    expect_error(
        "Single validation-fold class rejected",
        validate_fold_targets,
        folds,
        corrupted,
        metadata,
    )


# =========================================================
# 7. POSITIONAL INDEX VALIDATION
# =========================================================

def validate_positional_indices(metadata, y, horizon):

    print("\nPOSITIONAL INDEX VALIDATION")
    print("-" * 70)

    # Shuffle metadata and target together.
    rng = np.random.default_rng(42)

    order = rng.permutation(len(metadata))

    shuffled_metadata = metadata.iloc[order].copy()
    shuffled_y = y.iloc[order].copy()

    # Non-consecutive index labels.
    new_index = pd.Index(
        np.arange(len(metadata)) * 2 + 100
    )

    shuffled_metadata.index = new_index
    shuffled_y.index = new_index

    folds = create_temporal_folds(
        shuffled_metadata,
        horizon,
    )

    validate_fold_targets(
        folds,
        shuffled_y,
        shuffled_metadata,
    )

    for fold in folds:

        train_dates = shuffled_metadata.iloc[
            fold.train_indices
        ]["date"]

        val_dates = shuffled_metadata.iloc[
            fold.validation_indices
        ]["date"]

        check(
            f"Fold {fold.fold_id}: shuffled train positions",
            train_dates.min() == fold.train_start
            and train_dates.max() == fold.train_end,
        )

        check(
            f"Fold {fold.fold_id}: shuffled validation positions",
            val_dates.min() == fold.validation_start
            and val_dates.max() == fold.validation_end,
        )

    # The original dataset remains unchanged.


# =========================================================
# 8. SAVE VALIDATION REPORTS
# =========================================================

def save_reports(summary):

    output_dir = (
        MODELING_DIR
        / "Pipeline_Validation"
        / "Temporal_CV_Validation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output_dir
        / "temporal_cv_fold_summary.csv"
    )

    checks_path = (
        output_dir
        / "temporal_cv_validation_checks.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    checks = pd.DataFrame(
        RESULTS,
        columns=["check", "passed"],
    )

    checks.to_csv(
        checks_path,
        index=False,
    )

    print("\nReports saved:")

    print(f"- {summary_path}")
    print(f"- {checks_path}")


# =========================================================
# 9. FINAL SUMMARY
# =========================================================

def print_summary():

    passed = sum(
        result for _, result in RESULTS
    )

    failed = len(RESULTS) - passed

    print("\n" + "=" * 70)
    print("TEMPORAL CV VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Horizons tested : {len(HORIZONS)}")

    print(
        f"Folds tested    : "
        f"{len(HORIZONS) * len(CV_FOLDS)}"
    )

    print(f"Total checks    : {len(RESULTS)}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {failed}")

    print("\nModels trained: 0")
    print("Sampling applied: 0")
    print("Datasets modified: 0")

    if failed:

        print("\nFAILED CHECKS")

        for name, result in RESULTS:

            if not result:
                print(f"- {name}")

        raise SystemExit(1)

    print(
        "\nTEMPORAL CV VALIDATION "
        "COMPLETED SUCCESSFULLY"
    )


# =========================================================
# 10. MAIN
# =========================================================

def main():

    RESULTS.clear()

    print("=" * 70)
    print("SHARED TEMPORAL CV VALIDATION")
    print("=" * 70)

    summary = validate_all_horizons()

    validate_cross_horizon_consistency(summary)

    dataset = load_dataset(
        horizon=PILOT_HORIZON,
        split="train",
        feature_set="elevation_only",
        for_cv=True,
    )

    metadata = dataset.metadata
    y = dataset.y

    folds = create_temporal_folds(
        metadata,
        PILOT_HORIZON,
    )

    validate_invalid_metadata(
        metadata,
        PILOT_HORIZON,
    )

    validate_invalid_folds(
        folds,
        metadata,
        PILOT_HORIZON,
    )

    validate_invalid_targets(
        folds,
        metadata,
        y,
    )

    validate_positional_indices(
        metadata,
        y,
        PILOT_HORIZON,
    )

    save_reports(summary)

    print_summary()


if __name__ == "__main__":
    main()
