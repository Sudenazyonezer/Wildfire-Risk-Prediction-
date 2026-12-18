
"""
Comprehensive validation suite for experiment_logger.py.

All tests use synthetic data and temporary directories.

No model training, sampling or dataset modification.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment_logger as logger

from model_config import (
    HORIZONS,
    RANDOM_STATE,
    MODELING_DIR,
    CALENDAR_FEATURES,
    STATIC_FEATURES,
    CV_FOLDS,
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


def section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# =========================================================
# 2. SYNTHETIC TEST DATA
# =========================================================

def create_metadata(horizon=7):

    metadata = pd.DataFrame({
        "cell_id": [
            "test_cell_1",
            "test_cell_2",
            "test_cell_3",
            "test_cell_4",
        ],
        "date": pd.to_datetime([
            "2024-02-01",
            "2024-02-01",
            "2024-02-02",
            "2024-02-02",
        ]),
    })

    metadata["forecast_origin"] = (
        metadata["date"]
        - pd.Timedelta(days=horizon)
    )

    return metadata


def create_result(**changes):

    result = {
        "experiment_group": "Pipeline_Validation",
        "model_name": "synthetic_test",
        "horizon": 7,
        "feature_set": "elevation_only",
        "feature_count": 1,
        "selected_features": ["elevation"],
        "imbalance_strategy": "none",
        "sampling_method": "none",
        "requested_ratio": None,
        "actual_ratio": 1.0,
        "class_counts_before": {0: 2, 1: 2},
        "class_counts_after": {0: 2, 1: 2},
        "class_weights": None,
        "scaler": "none",
        "pca_variance": None,
        "pca_n_components": None,
        "hyperparameters": {
            "max_iter": 1000,
        },
        "random_state": RANDOM_STATE,
        "fold_id": None,
        "train_date_range": [
            "2019-03-01",
            "2023-12-31",
        ],
        "validation_date_range": [
            "2024-01-31",
            "2024-12-31",
        ],
        "threshold": 0.5,
        "threshold_selection_metric": "f2",
        "threshold_selection_split": "validation",
        "fit_time_seconds": 0.1,
        "inference_time_seconds": 0.01,
        "metrics": {
            "validation": {
                "average_precision": 1.0,
                "f2": 1.0,
                "roc_auc": 1.0,
            },
        },
        "status": "completed",
        "error_message": None,
    }

    result.update(changes)

    return result


def create_prediction_arguments(**changes):

    arguments = {
        "experiment_id": logger.create_experiment_id(
            create_result()
        ),
        "experiment_group": "Pipeline_Validation",
        "split": "validation",
        "metadata": create_metadata(),
        "y_true": pd.Series([0, 1, 0, 1]),
        "y_probability": np.array([
            0.10,
            0.80,
            0.40,
            0.90,
        ]),
        "horizon": 7,
        "threshold": 0.5,
        "fold_id": None,
        "probability_type": "raw",
    }

    # Register a matching valid record before testing predictions.
    # Invalid override values stay in arguments so the guard is exercised.
    if "experiment_id" not in changes:
        horizon = changes.get("horizon", 7)
        if horizon not in HORIZONS:
            horizon = 7
        threshold = changes.get("threshold", 0.5)
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            threshold = 0.5
        fold_id = changes.get("fold_id")
        split = changes.get("split", "validation")
        config = next((f for f in CV_FOLDS if f["fold_id"] == fold_id), None)
        record = create_result(horizon=horizon, threshold=threshold)
        if config is not None and split.startswith("cv_"):
            record.update(
                fold_id=fold_id,
                train_date_range=[config["train_start"], config["train_end"]],
                validation_date_range=[config["validation_start"], config["validation_end"]],
                threshold_selection_split="cv_validation",
                metrics={"cv_validation": {"average_precision": 1.0, "f2": 1.0}},
            )
        arguments["experiment_id"] = logger.log_experiment(record)["experiment_id"]

    arguments.update(changes)
    return arguments


# =========================================================
# 3. EXPERIMENT ID TESTS
# =========================================================

def validate_experiment_ids():

    section("EXPERIMENT ID VALIDATION")

    config = create_result()

    ids = [
        logger.create_experiment_id(config)
        for _ in range(100)
    ]

    check(
        "100 generated experiment IDs are unique",
        len(set(ids)) == 100,
    )

    check(
        "Experiment ID contains model name",
        "synthetic_test" in ids[0],
    )

    check(
        "Experiment ID contains horizon",
        "__h07__" in ids[0],
    )

    check(
        "Experiment ID contains feature set",
        "__elevation_only__" in ids[0],
    )

    check(
        "Experiment ID contains sampling method",
        "__none__" in ids[0],
    )

    check(
        "Non-CV experiment ID contains final marker",
        "__final__" in ids[0],
    )

    fold_id = logger.create_experiment_id(
        create_result(fold_id=2)
    )

    check(
        "CV experiment ID contains fold marker",
        "__fold2__" in fold_id,
    )

    for horizon in HORIZONS:

        experiment_id = logger.create_experiment_id(
            create_result(horizon=horizon)
        )

        check(
            f"H{horizon:02d}: correct ID horizon",
            f"__h{horizon:02d}__" in experiment_id,
        )

    expect_error(
        "Invalid ID horizon rejected",
        logger.create_experiment_id,
        create_result(horizon=99),
    )

    expect_error(
        "Missing ID configuration rejected",
        logger.create_experiment_id,
        {},
    )

    expect_error(
        "Empty model name rejected",
        logger.create_experiment_id,
        create_result(model_name=""),
    )


# =========================================================
# 4. JSON SERIALIZATION TESTS
# =========================================================

def validate_json_serialization():

    section("JSON SERIALIZATION")

    values = {
        "integer": np.int64(42),
        "float": np.float32(0.5),
        "boolean": np.bool_(True),
        "array": np.array([1, 2, 3]),
        "timestamp": pd.Timestamp("2024-02-01"),
        "path": Path("outputs/test.json"),
        "nan": np.nan,
        "positive_infinity": np.inf,
        "negative_infinity": -np.inf,
        "missing": pd.NA,
        "missing_date": pd.NaT,
        "nested": {
            np.int64(0): np.int64(100),
            np.int64(1): np.int64(20),
        },
    }

    result = create_result(
        hyperparameters=values
    )

    logged = logger.log_experiment(result)

    with logged["json_path"].open(
        "r",
        encoding="utf-8",
    ) as file:

        saved = json.load(file)

    params = saved["hyperparameters"]

    expected = {
        "integer": 42,
        "float": 0.5,
        "boolean": True,
        "array": [1, 2, 3],
        "timestamp": "2024-02-01T00:00:00",
        "path": str(Path("outputs/test.json")),
        "nan": None,
        "positive_infinity": None,
        "negative_infinity": None,
        "missing": None,
        "missing_date": None,
        "nested": {
            "0": 100,
            "1": 20,
        },
    }

    for key, value in expected.items():

        check(
            f"JSON serialization: {key}",
            params[key] == value,
        )

    expect_error(
        "Unsupported JSON object rejected",
        logger.log_experiment,
        create_result(
            hyperparameters={"object": object()}
        ),
        expected_exception=TypeError,
    )


# =========================================================
# 5. VALID EXPERIMENT RECORDS
# =========================================================

def validate_experiment_records():

    section("VALID EXPERIMENT RECORDS")

    for horizon in HORIZONS:

        for feature_set, features in (
            (
                "calendar_only",
                list(CALENDAR_FEATURES),
            ),
            (
                "elevation_only",
                list(STATIC_FEATURES),
            ),
            (
                "calendar_elevation",
                [
                    *CALENDAR_FEATURES,
                    *STATIC_FEATURES,
                ],
            ),
        ):

            result = create_result(
                horizon=horizon,
                feature_set=feature_set,
                feature_count=len(features),
                selected_features=features,
            )

            logged = logger.log_experiment(result)

            check(
                f"H{horizon:02d}: {feature_set} JSON saved",
                logged["json_path"].exists(),
            )

            with logged["json_path"].open(
                "r",
                encoding="utf-8",
            ) as file:

                saved = json.load(file)

            check(
                f"H{horizon:02d}: {feature_set} feature order",
                saved["selected_features"] == features,
            )

            check(
                f"H{horizon:02d}: {feature_set} feature count",
                saved["feature_count"] == len(features),
            )

    logged = logger.log_experiment(
        create_result(
            status="failed",
            metrics=None,
            error_message="Synthetic training failure",
        )
    )

    with logged["json_path"].open(
        "r",
        encoding="utf-8",
    ) as file:

        failed = json.load(file)

    check(
        "Failed experiment can be recorded",
        failed["status"] == "failed",
    )

    check(
        "Failure message preserved",
        failed["error_message"]
        == "Synthetic training failure",
    )

    logged = logger.log_experiment(
        create_result(
            status="skipped",
            metrics=None,
        )
    )

    check(
        "Skipped experiment can be recorded",
        logged["json_path"].exists(),
    )

    logged = logger.log_experiment(
        create_result(
            random_state=None,
            threshold=None,
            status=None,
        )
    )

    with logged["json_path"].open(
        "r",
        encoding="utf-8",
    ) as file:

        saved = json.load(file)

    check(
        "Default random state applied",
        saved["random_state"] == RANDOM_STATE,
    )

    check(
        "Default threshold applied",
        saved["threshold"] == 0.5,
    )

    check(
        "Default status applied",
        saved["status"] == "completed",
    )


# =========================================================
# 6. INVALID EXPERIMENT RECORDS
# =========================================================

def validate_invalid_experiments():

    section("INVALID EXPERIMENT RECORDS")

    cases = [
        (
            "Unknown experiment field",
            {"unknown_field": 123},
        ),
        (
            "Unknown experiment group",
            {"experiment_group": "unknown"},
        ),
        (
            "Invalid horizon",
            {"horizon": 99},
        ),
        (
            "Unknown feature set",
            {"feature_set": "unknown"},
        ),
        (
            "Empty model name",
            {"model_name": ""},
        ),
        (
            "Incorrect feature count",
            {"feature_count": 2},
        ),
        (
            "Duplicate features",
            {
                "feature_count": 2,
                "selected_features": [
                    "elevation",
                    "elevation",
                ],
            },
        ),
        (
            "Forbidden target feature",
            {"selected_features": ["fire_detected"]},
        ),
        (
            "Forbidden date feature",
            {"selected_features": ["date"]},
        ),
        (
            "Forbidden forecast origin feature",
            {"selected_features": ["forecast_origin"]},
        ),
        (
            "Forbidden cell ID feature",
            {"selected_features": ["cell_id"]},
        ),
        (
            "Forbidden raw fire count feature",
            {"selected_features": ["fire_count"]},
        ),
        (
            "Forbidden FRP feature",
            {"selected_features": ["frp_max"]},
        ),
        (
            "Invalid feature name",
            {"selected_features": [123]},
        ),
        (
            "Negative threshold",
            {"threshold": -0.1},
        ),
        (
            "Threshold above one",
            {"threshold": 1.1},
        ),
        (
            "NaN threshold",
            {"threshold": np.nan},
        ),
        (
            "Infinite threshold",
            {"threshold": np.inf},
        ),
        (
            "Boolean threshold",
            {"threshold": True},
        ),
        (
            "Test threshold optimization",
            {"threshold_selection_split": "test"},
        ),
        (
            "Train threshold optimization",
            {"threshold_selection_split": "train"},
        ),
        (
            "Negative fit time",
            {"fit_time_seconds": -1},
        ),
        (
            "Infinite inference time",
            {"inference_time_seconds": np.inf},
        ),
        (
            "Unknown status",
            {"status": "unknown"},
        ),
        (
            "Completed experiment without metrics",
            {"metrics": None},
        ),
        (
            "Completed experiment with empty metrics",
            {"metrics": {}},
        ),
        (
            "Failed experiment without error message",
            {
                "status": "failed",
                "error_message": None,
            },
        ),
        (
            "Unknown metric split",
            {
                "metrics": {
                    "unknown": {"f2": 0.5},
                },
            },
        ),
        (
            "Invalid metric structure",
            {
                "metrics": {
                    "validation": 0.5,
                },
            },
        ),
        (
            "CV experiment with test metrics",
            {
                "fold_id": 1,
                "metrics": {
                    "test": {"f2": 0.5},
                },
            },
        ),
        (
            "Unsafe experiment ID",
            {"experiment_id": "../unsafe"},
        ),
    ]

    for name, changes in cases:

        expect_error(
            f"{name} rejected",
            logger.log_experiment,
            create_result(**changes),
        )


# =========================================================
# 7. PREDICTION ROUND-TRIP TESTS
# =========================================================

def validate_predictions():

    section("PREDICTION ROUND-TRIP VALIDATION")

    for horizon in HORIZONS:

        arguments = create_prediction_arguments(
            horizon=horizon,
            metadata=create_metadata(horizon),
        )

        path = logger.save_predictions(**arguments)

        frame = pd.read_parquet(path)

        prefix = f"H{horizon:02d}"

        check(
            f"{prefix}: prediction file exists",
            path.exists(),
        )

        check(
            f"{prefix}: correct prediction row count",
            len(frame) == 4,
        )

        check(
            f"{prefix}: exact prediction schema and order",
            list(frame.columns)
            == list(logger.PREDICTION_COLUMNS),
        )

        check(
            f"{prefix}: experiment ID preserved",
            frame["experiment_id"]
            .eq(arguments["experiment_id"])
            .all(),
        )

        check(
            f"{prefix}: horizon preserved",
            frame["horizon"].eq(horizon).all(),
        )

        check(
            f"{prefix}: cell IDs preserved",
            frame["cell_id"].tolist()
            == arguments["metadata"]["cell_id"].tolist(),
        )

        check(
            f"{prefix}: target dates preserved",
            np.array_equal(
                frame["date"].to_numpy(
                    dtype="datetime64[ns]"
                ),
                arguments["metadata"]["date"].to_numpy(
                    dtype="datetime64[ns]"
                ),
            ),
        )

        check(
            f"{prefix}: forecast origin preserved",
            frame["forecast_origin"].eq(
                frame["date"]
                - pd.Timedelta(days=horizon)
            ).all(),
        )

        check(
            f"{prefix}: targets preserved",
            frame["y_true"].tolist()
            == [0, 1, 0, 1],
        )

        check(
            f"{prefix}: probabilities preserved",
            np.allclose(
                frame["y_probability"],
                arguments["y_probability"],
            ),
        )

        check(
            f"{prefix}: correct predicted classes",
            frame["y_pred"].tolist()
            == [0, 1, 0, 1],
        )

        check(
            f"{prefix}: threshold preserved",
            frame["threshold"].eq(0.5).all(),
        )

        check(
            f"{prefix}: raw probability marker",
            frame["probability_type"].eq("raw").all(),
        )

        check(
            f"{prefix}: non-CV fold IDs are null",
            frame["fold_id"].isna().all(),
        )

    # Exact threshold boundary.
    arguments = create_prediction_arguments(
        y_probability=np.array([
            0.0,
            0.5,
            0.4999,
            1.0,
        ])
    )

    frame = pd.read_parquet(
        logger.save_predictions(**arguments)
    )

    check(
        "Probability equal to threshold is positive",
        frame["y_pred"].tolist()
        == [0, 1, 0, 1],
    )

    # Threshold boundary values.
    for threshold, expected in (
        (0.0, [1, 1, 1, 1]),
        (1.0, [0, 0, 0, 0]),
    ):

        arguments = create_prediction_arguments(
            threshold=threshold
        )

        frame = pd.read_parquet(
            logger.save_predictions(**arguments)
        )

        check(
            f"Threshold boundary {threshold}",
            frame["y_pred"].tolist() == expected,
        )

    # Raw and calibrated predictions must coexist.
    arguments = create_prediction_arguments()

    raw_path = logger.save_predictions(**arguments)

    calibrated_path = logger.save_predictions(
        **{
            **arguments,
            "probability_type": "calibrated",
        }
    )

    check(
        "Raw and calibrated paths are different",
        raw_path != calibrated_path,
    )

    check(
        "Raw and calibrated files coexist",
        raw_path.exists()
        and calibrated_path.exists(),
    )

    calibrated = pd.read_parquet(calibrated_path)

    check(
        "Calibrated probability marker preserved",
        calibrated["probability_type"]
        .eq("calibrated")
        .all(),
    )

    # CV predictions.
    arguments = create_prediction_arguments(
        split="cv_validation",
        fold_id=1,
    )

    metadata = arguments["metadata"].copy()

    metadata["date"] -= pd.DateOffset(years=4)

    metadata["forecast_origin"] = (
        metadata["date"]
        - pd.Timedelta(days=7)
    )

    arguments["metadata"] = metadata

    path = logger.save_predictions(**arguments)

    frame = pd.read_parquet(path)

    check(
        "CV fold ID preserved",
        frame["fold_id"].eq(1).all(),
    )

    check(
        "CV split preserved",
        frame["split"].eq("cv_validation").all(),
    )


# =========================================================
# 8. INVALID PREDICTIONS
# =========================================================

def validate_invalid_predictions():

    section("INVALID PREDICTION VALIDATION")

    cases = [
        (
            "Invalid experiment ID",
            {"experiment_id": "../unsafe"},
        ),
        (
            "Unknown prediction split",
            {"split": "unknown"},
        ),
        (
            "Unknown probability type",
            {"probability_type": "unknown"},
        ),
        (
            "Invalid prediction horizon",
            {"horizon": 99},
        ),
        (
            "CV without fold ID",
            {"split": "cv_validation"},
        ),
        (
            "Invalid CV fold ID",
            {
                "split": "cv_validation",
                "fold_id": 99,
            },
        ),
        (
            "CV test predictions",
            {
                "split": "test",
                "fold_id": 1,
            },
        ),
        (
            "Incorrect target length",
            {"y_true": np.array([0, 1])},
        ),
        (
            "Incorrect probability length",
            {"y_probability": np.array([0.1])},
        ),
        (
            "Two-dimensional targets",
            {
                "y_true": np.array([
                    [0], [1], [0], [1],
                ]),
            },
        ),
        (
            "Two-dimensional probabilities",
            {
                "y_probability": np.array([
                    [0.1], [0.8], [0.4], [0.9],
                ]),
            },
        ),
        (
            "Invalid target class",
            {"y_true": np.array([0, 1, 2, 1])},
        ),
        (
            "Missing target",
            {"y_true": np.array([0, 1, np.nan, 1])},
        ),
        (
            "Negative probability",
            {
                "y_probability": np.array([
                    -0.1, 0.8, 0.4, 0.9,
                ]),
            },
        ),
        (
            "Probability above one",
            {
                "y_probability": np.array([
                    1.1, 0.8, 0.4, 0.9,
                ]),
            },
        ),
        (
            "NaN probability",
            {
                "y_probability": np.array([
                    np.nan, 0.8, 0.4, 0.9,
                ]),
            },
        ),
        (
            "Infinite probability",
            {
                "y_probability": np.array([
                    np.inf, 0.8, 0.4, 0.9,
                ]),
            },
        ),
        (
            "Target index mismatch",
            {
                "y_true": pd.Series(
                    [0, 1, 0, 1],
                    index=[10, 11, 12, 13],
                ),
            },
        ),
        (
            "Probability index mismatch",
            {
                "y_probability": pd.Series(
                    [0.1, 0.8, 0.4, 0.9],
                    index=[10, 11, 12, 13],
                ),
            },
        ),
        (
            "Invalid prediction threshold",
            {"threshold": 1.5},
        ),
        (
            "Missing date column",
            {
                "metadata": create_metadata()
                .drop(columns=["date"]),
            },
        ),
        (
            "Missing forecast origin column",
            {
                "metadata": create_metadata()
                .drop(columns=["forecast_origin"]),
            },
        ),
        (
            "Empty metadata",
            {"metadata": create_metadata().iloc[:0]},
        ),
    ]

    for name, changes in cases:

        expect_error(
            f"{name} rejected",
            logger.save_predictions,
            **create_prediction_arguments(**changes),
        )

    metadata = create_metadata()

    metadata.iloc[0] = metadata.iloc[1]

    expect_error(
        "Duplicate cell-date pair rejected",
        logger.save_predictions,
        **create_prediction_arguments(
            metadata=metadata
        ),
    )

    metadata = create_metadata()

    metadata.loc[0, "cell_id"] = None

    expect_error(
        "Missing cell ID rejected",
        logger.save_predictions,
        **create_prediction_arguments(
            metadata=metadata
        ),
    )

    metadata = create_metadata()

    metadata["forecast_origin"] += (
        pd.Timedelta(days=1)
    )

    expect_error(
        "Incorrect forecast origin rejected",
        logger.save_predictions,
        **create_prediction_arguments(
            metadata=metadata
        ),
    )

    metadata = create_metadata()

    metadata["date"] += pd.Timedelta(hours=1)

    metadata["forecast_origin"] = (
        metadata["date"]
        - pd.Timedelta(days=7)
    )

    expect_error(
        "Non-daily target dates rejected",
        logger.save_predictions,
        **create_prediction_arguments(
            metadata=metadata
        ),
    )


# =========================================================
# 9. DUPLICATE AND OVERWRITE PROTECTION
# =========================================================

def validate_overwrite_protection():

    section("DUPLICATE AND OVERWRITE PROTECTION")

    result = create_result()

    logged = logger.log_experiment(result)

    original_json = logged["json_path"].read_bytes()

    duplicate = {
        **result,
        "experiment_id": logged["experiment_id"],
        "threshold": 0.9,
    }

    expect_error(
        "Duplicate experiment ID rejected",
        logger.log_experiment,
        duplicate,
        expected_exception=FileExistsError,
    )

    check(
        "Original experiment JSON unchanged",
        logged["json_path"].read_bytes()
        == original_json,
    )

    arguments = create_prediction_arguments(
        experiment_id=logged["experiment_id"]
    )

    path = logger.save_predictions(**arguments)

    original_predictions = path.read_bytes()

    expect_error(
        "Duplicate prediction file rejected",
        logger.save_predictions,
        expected_exception=FileExistsError,
        **arguments,
    )

    check(
        "Original prediction file unchanged",
        path.read_bytes() == original_predictions,
    )


# =========================================================
# 10. CSV SUMMARY RECONSTRUCTION
# =========================================================

def validate_summary_reconstruction(root):

    section("SUMMARY CSV RECONSTRUCTION")

    group = "Pipeline_Validation"

    summary_path = logger.rebuild_experiment_summary(
        group
    )

    original = pd.read_csv(summary_path)

    parameter_dir = (
        root / group / "parameters"
    )

    parameter_files = list(
        parameter_dir.glob("*.json")
    )

    check(
        "One CSV row per experiment JSON",
        len(original) == len(parameter_files),
    )

    check(
        "Summary experiment IDs are unique",
        original["experiment_id"].is_unique,
    )

    check(
        "Validation AP metric flattened",
        "validation_average_precision"
        in original.columns,
    )

    check(
        "Validation F2 metric flattened",
        "validation_f2" in original.columns,
    )

    check(
        "Validation ROC-AUC metric flattened",
        "validation_roc_auc" in original.columns,
    )

    check(
        "Failed experiments included in summary",
        original["status"].eq("failed").any(),
    )

    check(
        "Skipped experiments included in summary",
        original["status"].eq("skipped").any(),
    )

    summary_path.unlink()

    check(
        "Summary CSV removed for recovery test",
        not summary_path.exists(),
    )

    rebuilt_path = logger.rebuild_experiment_summary(
        group
    )

    rebuilt = pd.read_csv(rebuilt_path)

    check(
        "Summary CSV reconstructed successfully",
        rebuilt_path.exists(),
    )

    check(
        "Reconstructed summary matches original",
        original.equals(rebuilt),
    )

    check(
        "No temporary output files remain",
        not list(root.rglob("*.tmp")),
    )


# =========================================================
# 11. SAVE VALIDATION REPORT
# =========================================================

def validate_record_links():
    section("EXPERIMENT AND PREDICTION INTEGRITY")

    for name, changes in (
        ("Invalid experiment fold ID", {"fold_id": 99}),
        ("Boolean experiment fold ID", {"fold_id": True}),
        ("Float experiment fold ID", {"fold_id": 1.0}),
        ("Global record with CV metrics", {"metrics": {"cv_validation": {"f2": 0.5}}}),
        ("Global record with CV threshold", {"threshold_selection_split": "cv_validation"}),
        ("Invalid sampling method", {"sampling_method": "unknown"}),
        ("Invalid requested ratio", {"requested_ratio": 0.2}),
        ("Invalid actual ratio", {"actual_ratio": -0.5}),
        ("Invalid scaler", {"scaler": "unknown"}),
        ("Train range outside training period", {"train_date_range": ["2024-01-31", "2024-12-31"]}),
    ):
        expect_error(name + " rejected", logger.log_experiment, create_result(**changes))

    config = CV_FOLDS[0]
    cv_result = create_result(
        fold_id=1,
        train_date_range=[config["train_start"], config["train_end"]],
        validation_date_range=[config["validation_start"], config["validation_end"]],
        threshold_selection_split="cv_validation",
        metrics={"cv_validation": {"average_precision": 1.0, "f2": 1.0}},
    )
    for name, changes in (
        ("CV record with global validation metrics", {"metrics": {"validation": {"f2": 0.5}}}),
        ("CV record with global threshold selection", {"threshold_selection_split": "validation"}),
    ):
        expect_error(name + " rejected", logger.log_experiment, {**cv_result, **changes})

    arguments = create_prediction_arguments()
    dates = arguments["metadata"].copy()
    dates["date"] = dates["date"] + pd.DateOffset(years=1)
    dates["forecast_origin"] = dates["date"] - pd.Timedelta(days=7)

    for name, changes in (
        ("Unregistered experiment", {"experiment_id": logger.create_experiment_id(create_result())}),
        ("Wrong experiment group", {"experiment_group": "Baselines"}),
        ("Threshold mismatch", {"threshold": 0.9}),
        ("Horizon mismatch", {"horizon": 3, "metadata": create_metadata(3)}),
        ("Global split with fold ID", {"fold_id": 1}),
        ("Validation dates in test year", {"metadata": dates}),
    ):
        expect_error(name + " rejected", logger.save_predictions, **{**arguments, **changes})

    cv_args = create_prediction_arguments(
        split="cv_validation", fold_id=1
    )
    expect_error("CV dates outside fold rejected", logger.save_predictions, **cv_args)
    cv_meta = create_metadata()
    cv_meta["date"] -= pd.DateOffset(years=4)
    cv_meta["forecast_origin"] = cv_meta["date"] - pd.Timedelta(days=7)
    expect_error("Prediction fold differs from JSON", logger.save_predictions,
                 **{**cv_args, "metadata": cv_meta.assign(
                     date=cv_meta["date"] + pd.DateOffset(years=1),
                     forecast_origin=cv_meta["forecast_origin"] + pd.DateOffset(years=1)),
                     "fold_id": 2})
    expect_error("Boolean prediction fold ID rejected", logger.save_predictions,
                 **{**cv_args, "metadata": cv_meta, "fold_id": True})

    failed = logger.log_experiment(create_result(
        status="failed", metrics=None, error_message="synthetic failure"
    ))
    expect_error("Failed experiment predictions rejected", logger.save_predictions,
                 **{**arguments, "experiment_id": failed["experiment_id"]})

    limited = logger.log_experiment(create_result(
        validation_date_range=["2024-03-01", "2024-04-01"]
    ))
    expect_error("Prediction outside recorded date range rejected", logger.save_predictions,
                 **{**arguments, "experiment_id": limited["experiment_id"]})


def validate_concurrent_writes(root):
    section("CONCURRENT SUMMARY WRITES")
    # Separate Python processes (including on Windows), same output directory.
    # No real experiments or model data are used.
    script = """
import sys
from pathlib import Path
import experiment_logger as logger
from validate_experiment_logger import create_result
root = Path(sys.argv[1])
logger.get_experiment_dir = lambda group: root / group
for _ in range(4):
    logger.log_experiment(create_result(model_name="concurrent_test"))
"""
    def worker(_):
        return subprocess.run(
            [sys.executable, "-c", script, str(root)],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=120,
        )
    with ThreadPoolExecutor(max_workers=4) as executor:
        processes = list(executor.map(worker, range(4)))
    for i, result in enumerate(processes):
        check(f"Concurrent writer {i + 1} completed", result.returncode == 0)
        if result.returncode:
            print(result.stderr)
    group = root / "Pipeline_Validation"
    # Inspect before any reconstruction; otherwise a stale CSV could be hidden.
    summary = pd.read_csv(group / "tables" / "experiment_summary.csv")
    identifiers = {path.stem for path in (group / "parameters").glob("*.json")}
    check("Concurrent writes retain all 16 experiments",
          int(summary["model_name"].eq("concurrent_test").sum()) == 16)
    check("Concurrent summary matches JSON IDs", set(summary["experiment_id"]) == identifiers)
    check("Concurrent summary has no duplicate experiment IDs", summary["experiment_id"].is_unique)


def save_report():

    output_dir = (
        MODELING_DIR
        / "Pipeline_Validation"
        / "Experiment_Logger_Validation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        output_dir
        / "experiment_logger_validation_checks.csv"
    )

    report = pd.DataFrame(
        RESULTS,
        columns=["check", "passed"],
    )

    report.to_csv(
        path,
        index=False,
    )

    print(f"\nValidation report saved: {path}")


# =========================================================
# 12. FINAL SUMMARY
# =========================================================

def print_summary():

    passed = sum(
        result for _, result in RESULTS
    )

    failed = len(RESULTS) - passed

    section("EXPERIMENT LOGGER VALIDATION SUMMARY")

    print(f"Total checks    : {len(RESULTS)}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {failed}")

    print("\nModels trained: 0")
    print("Sampling applied: 0")
    print("Datasets modified: 0")
    print("Synthetic test files cleaned: YES")

    if failed:

        print("\nFAILED CHECKS")

        for name, result in RESULTS:

            if not result:
                print(f"- {name}")

        raise SystemExit(1)

    print(
        "\nEXPERIMENT LOGGER VALIDATION "
        "COMPLETED SUCCESSFULLY"
    )


# =========================================================
# 13. MAIN
# =========================================================

def main():

    RESULTS.clear()

    section("SHARED EXPERIMENT LOGGER VALIDATION")

    with TemporaryDirectory() as temporary_dir:

        root = Path(temporary_dir)

        with patch.object(
            logger,
            "get_experiment_dir",
            side_effect=lambda group: root / group,
        ):

            validate_experiment_ids()

            validate_json_serialization()

            validate_experiment_records()

            validate_invalid_experiments()

            validate_predictions()

            validate_invalid_predictions()

            validate_overwrite_protection()

            validate_record_links()

            validate_concurrent_writes(root)

            validate_summary_reconstruction(root)

    check(
        "Temporary test directory cleaned",
        not root.exists(),
    )

    save_report()

    print_summary()


if __name__ == "__main__":
    main()
