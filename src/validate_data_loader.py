
"""
Validation suite for the shared dataset loader.

Validates:
- All horizons and feature sets.
- Dataset integrity.
- Feature order consistency across splits.
- Virtual feature sets.
- Temporal CV leakage protection.
- Invalid input rejection.

No model training or dataset modification is performed.
"""

import gc

import numpy as np
import pandas as pd

from data_loader import (
    load_dataset,
    load_feature_set,
    _validate_feature_names,
    _validate_features,
    _validate_metadata,
    _validate_target,
)

from model_config import (
    HORIZONS,
    SPLITS,
    FEATURE_SETS,
    FIXED_FEATURE_COUNTS,
    FORBIDDEN_FEATURES,
    METADATA_COLUMNS,
    DATA_DEPENDENT_FEATURE_SETS,
    CALENDAR_FEATURES,
    STATIC_FEATURES,
    EXPECTED_SPLIT_ROWS,
    EXPECTED_POSITIVE_COUNTS,
    EXPECTED_CELL_COUNT,
    POSITIVE_CLASS,
    PILOT_HORIZON,
    MODELING_DIR,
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
# 2. FEATURE SET VALIDATION
# =========================================================

def validate_feature_sets():

    print("\nFEATURE SET VALIDATION")
    print("-" * 65)

    for horizon in HORIZONS:

        full_features = load_feature_set(
            horizon,
            "full",
        )

        for feature_set in FEATURE_SETS:

            prefix = f"H{horizon:02d} | {feature_set}"

            features = load_feature_set(
                horizon,
                feature_set,
            )

            check(
                f"{prefix}: non-empty",
                len(features) > 0,
            )

            check(
                f"{prefix}: unique feature names",
                len(features) == len(set(features)),
            )

            check(
                f"{prefix}: no forbidden features",
                not set(features).intersection(
                    FORBIDDEN_FEATURES
                ),
            )

            check(
                f"{prefix}: subset of full features",
                set(features).issubset(full_features),
            )

            expected_count = FIXED_FEATURE_COUNTS.get(
                feature_set
            )

            if expected_count is not None:

                check(
                    f"{prefix}: expected feature count",
                    len(features) == expected_count,
                )

        calendar_elevation = load_feature_set(
            horizon,
            "calendar_elevation",
        )

        check(
            f"H{horizon:02d}: virtual feature set order",
            calendar_elevation == [
                *CALENDAR_FEATURES,
                *STATIC_FEATURES,
            ],
        )


# =========================================================
# 3. DATASET VALIDATION
# =========================================================

def validate_datasets():

    print("\nDATASET VALIDATION")
    print("-" * 65)

    for horizon in HORIZONS:

        expected_features = load_feature_set(
            horizon,
            "full",
        )

        for split in SPLITS:

            prefix = f"H{horizon:02d} | {split}"

            dataset = load_dataset(
                horizon=horizon,
                split=split,
                feature_set="full",
            )

            check(
                f"{prefix}: row count",
                len(dataset.X) == EXPECTED_SPLIT_ROWS[split],
            )

            check(
                f"{prefix}: positive count",
                int(dataset.y.eq(POSITIVE_CLASS).sum())
                == EXPECTED_POSITIVE_COUNTS[split],
            )

            check(
                f"{prefix}: feature order",
                dataset.X.columns.tolist()
                == expected_features,
            )

            check(
                f"{prefix}: metadata columns",
                dataset.metadata.columns.tolist()
                == [
                    *METADATA_COLUMNS,
                    "forecast_origin",
                ],
            )

            check(
                f"{prefix}: index alignment",
                dataset.X.index.equals(dataset.y.index)
                and dataset.X.index.equals(
                    dataset.metadata.index
                ),
            )

            check(
                f"{prefix}: unique cell count",
                dataset.metadata["cell_id"].nunique()
                == EXPECTED_CELL_COUNT,
            )

            check(
                f"{prefix}: forecast origin",
                (
                    dataset.metadata["date"]
                    - pd.Timedelta(days=horizon)
                ).equals(
                    dataset.metadata["forecast_origin"]
                ),
            )

            check(
                f"{prefix}: unique cell-date pairs",
                not dataset.metadata.duplicated(
                    subset=["cell_id", "date"]
                ).any(),
            )

            check(
                f"{prefix}: no missing features",
                not dataset.X.isna().any().any(),
            )

            check(
                f"{prefix}: finite feature values",
                all(
                    np.isfinite(
                        dataset.X[column].to_numpy()
                    ).all()
                    for column in dataset.X.columns
                ),
            )

            # Release memory before loading the next split.
            del dataset
            gc.collect()


# =========================================================
# 4. ALTERNATIVE FEATURE SET LOADING
# =========================================================

def validate_alternative_datasets():

    print("\nALTERNATIVE FEATURE SET VALIDATION")
    print("-" * 65)

    horizon = PILOT_HORIZON

    reference = load_dataset(
        horizon=horizon,
        split="train",
        feature_set="full",
    )

    reference_metadata = reference.metadata.copy()
    reference_target = reference.y.copy()

    del reference
    gc.collect()

    for feature_set in FEATURE_SETS:

        dataset = load_dataset(
            horizon=horizon,
            split="train",
            feature_set=feature_set,
        )

        expected_features = load_feature_set(
            horizon,
            feature_set,
        )

        prefix = f"H{horizon:02d} | {feature_set}"

        check(
            f"{prefix}: selected columns",
            dataset.X.columns.tolist()
            == expected_features,
        )

        check(
            f"{prefix}: feature count",
            dataset.X.shape[1] == len(expected_features),
        )

        check(
            f"{prefix}: metadata preserved",
            dataset.metadata.equals(reference_metadata),
        )

        check(
            f"{prefix}: target preserved",
            dataset.y.equals(reference_target),
        )

        check(
            f"{prefix}: feature names preserved",
            dataset.feature_names == expected_features,
        )

        del dataset
        gc.collect()


# =========================================================
# 5. TEMPORAL CV PROTECTION
# =========================================================

def validate_cv_protection():

    print("\nTEMPORAL CV PROTECTION")
    print("-" * 65)

    for horizon in HORIZONS:

        for feature_set in DATA_DEPENDENT_FEATURE_SETS:

            expect_error(
                f"H{horizon:02d}: CV rejects {feature_set}",
                load_dataset,
                horizon=horizon,
                split="train",
                feature_set=feature_set,
                for_cv=True,
            )

        for split in ("validation", "test"):

            expect_error(
                f"H{horizon:02d}: CV rejects {split}",
                load_dataset,
                horizon=horizon,
                split=split,
                feature_set="full",
                for_cv=True,
            )

    dataset = load_dataset(
        horizon=PILOT_HORIZON,
        split="train",
        feature_set="full",
        for_cv=True,
    )

    check(
        "CV accepts full training dataset",
        dataset.split == "train"
        and dataset.feature_set == "full",
    )

    del dataset
    gc.collect()


# =========================================================
# 6. INVALID INPUT TESTS
# =========================================================

def validate_invalid_inputs():

    print("\nINVALID INPUT VALIDATION")
    print("-" * 65)

    expect_error(
        "Invalid horizon rejected",
        load_dataset,
        horizon=99,
        split="train",
    )

    expect_error(
        "Invalid split rejected",
        load_dataset,
        horizon=PILOT_HORIZON,
        split="invalid",
    )

    expect_error(
        "Unknown feature set rejected",
        load_feature_set,
        PILOT_HORIZON,
        "unknown_feature_set",
    )

    expect_error(
        "Empty feature list rejected",
        _validate_feature_names,
        [],
        "test_feature_set",
    )

    expect_error(
        "Duplicate feature names rejected",
        _validate_feature_names,
        ["elevation", "elevation"],
        "test_feature_set",
    )

    for feature in FORBIDDEN_FEATURES:

        expect_error(
            f"Forbidden feature rejected: {feature}",
            _validate_feature_names,
            [feature],
            "test_feature_set",
        )

    expect_error(
        "Incorrect fixed feature count rejected",
        _validate_feature_names,
        ["elevation"],
        "full",
    )


# =========================================================
# 7. CORRUPTED DATA TESTS
# =========================================================

def validate_corrupted_data():

    print("\nCORRUPTED DATA VALIDATION")
    print("-" * 65)

    # Synthetic feature data.
    # Original Parquet files are not modified.

    expect_error(
        "Missing feature value rejected",
        _validate_features,
        pd.DataFrame({"elevation": [1.0, np.nan]}),
        ["elevation"],
    )

    expect_error(
        "Positive infinity rejected",
        _validate_features,
        pd.DataFrame({"elevation": [1.0, np.inf]}),
        ["elevation"],
    )

    expect_error(
        "Negative infinity rejected",
        _validate_features,
        pd.DataFrame({"elevation": [1.0, -np.inf]}),
        ["elevation"],
    )

    expect_error(
        "Non-numeric feature rejected",
        _validate_features,
        pd.DataFrame({"elevation": ["invalid"]}),
        ["elevation"],
    )

    expect_error(
        "Incorrect feature order rejected",
        _validate_features,
        pd.DataFrame({
            "month": [1],
            "elevation": [100],
        }),
        ["elevation", "month"],
    )

    expect_error(
        "Missing target rejected",
        _validate_target,
        pd.Series([0, 1, np.nan]),
        "train",
    )

    expect_error(
        "Invalid target class rejected",
        _validate_target,
        pd.Series([0, 1, 2]),
        "train",
    )

    expect_error(
        "Single target class rejected",
        _validate_target,
        pd.Series([0, 0, 0]),
        "train",
    )

    expect_error(
        "Incorrect positive count rejected",
        _validate_target,
        pd.Series([0, 1]),
        "train",
    )

    # Load a small feature set to obtain real metadata.
    dataset = load_dataset(
        horizon=PILOT_HORIZON,
        split="train",
        feature_set="elevation_only",
    )

    metadata = dataset.metadata

    duplicate_metadata = pd.concat(
        [metadata, metadata.iloc[[0]]],
        ignore_index=True,
    )

    expect_error(
        "Duplicate cell-date pair rejected",
        _validate_metadata,
        duplicate_metadata,
        "train",
        PILOT_HORIZON,
    )

    del duplicate_metadata

    missing_metadata = metadata.copy()
    missing_metadata.loc[0, "cell_id"] = None

    expect_error(
        "Missing metadata rejected",
        _validate_metadata,
        missing_metadata,
        "train",
        PILOT_HORIZON,
    )

    del missing_metadata

    missing_cell = metadata.iloc[1:].copy()

    expect_error(
        "Missing daily grid cell rejected",
        _validate_metadata,
        missing_cell,
        "train",
        PILOT_HORIZON,
    )

    del missing_cell

    incorrect_origin = metadata.copy()

    incorrect_origin["forecast_origin"] += (
        pd.Timedelta(days=1)
    )

    expect_error(
        "Incorrect forecast origin rejected",
        _validate_metadata,
        incorrect_origin,
        "train",
        PILOT_HORIZON,
    )

    del incorrect_origin
    del metadata
    del dataset

    gc.collect()


# =========================================================
# 8. FINAL SUMMARY
# =========================================================

def save_report():
    """Persist the actual checks, including failures."""
    output_dir = MODELING_DIR / "Pipeline_Validation" / "Data_Loader_Validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "data_loader_validation_checks.csv"
    pd.DataFrame(RESULTS, columns=["check", "passed"]).to_csv(path, index=False)
    print(f"\nValidation report saved: {path}")


def print_summary():

    passed = sum(
        result for _, result in RESULTS
    )

    failed = len(RESULTS) - passed

    print("\n" + "=" * 65)
    print("DATA LOADER VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Total checks : {len(RESULTS)}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")

    print("\nModels trained: 0")
    print("Sampling applied: 0")
    print("Datasets modified: 0")

    if failed:

        print("\nFAILED CHECKS")

        for name, result in RESULTS:

            if not result:
                print(f"- {name}")

        print("\nDATA LOADER VALIDATION FAILED")

        raise SystemExit(1)

    print("\nDATA LOADER VALIDATION COMPLETED SUCCESSFULLY")


# =========================================================
# 9. MAIN
# =========================================================

def main():

    RESULTS.clear()

    print("=" * 65)
    print("SHARED DATA LOADER VALIDATION")
    print("=" * 65)

    try:
        validate_feature_sets()
        validate_datasets()
        validate_alternative_datasets()
        validate_cv_protection()
        validate_invalid_inputs()
        validate_corrupted_data()
    except Exception as error:
        check(f"Unexpected validation error: {type(error).__name__}: {error}", False)
        raise
    finally:
        save_report()

    print_summary()


if __name__ == "__main__":
    main()
