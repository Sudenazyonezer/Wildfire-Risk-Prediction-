"""
End-to-end synthetic validation.

Validates:
- Temporal cross-validation
- Final training
- Protocol C calibration
- Threshold optimization
- Model persistence
- Artifact integrity
- Test authorization
- Experiment logging
- Prediction integrity

No real wildfire datasets are loaded.
"""

import copy
import json
import traceback

from pathlib import Path
from datetime import datetime, timezone
from contextlib import ExitStack
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

import model_config as mc
import model_pipeline as mp
import model_persistence as persistence
import experiment_logger as logger
import temporal_cv
import calibration
import data_loader

from evaluation import evaluate_predictions

from validate_model_pipeline import (
    create_synthetic_data,
)


# ============================================================
# SETTINGS
# ============================================================

HORIZON = 7

CELL_COUNT = 8

SEED = 42

OUTPUT_DIR = (
    mc.MODELING_DIR
    / "Pipeline_Validation"
    / "End_To_End_Validation"
)

CHECKS = []

DATA_ACCESS_LOG = []

RNG = np.random.default_rng(SEED)


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def check(name, condition, detail=""):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "passed": passed,
        "detail": str(detail),
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if not passed:

        raise AssertionError(
            f"{name}: {detail}"
        )


def expect_error(name, function, error_type):

    try:

        function()

    except error_type:

        check(name, True)

        return

    except Exception as error:

        check(
            name,
            False,
            f"Unexpected exception: {error}",
        )

    check(
        name,
        False,
        "Expected exception was not raised.",
    )


def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def block_real_data(*args, **kwargs):

    raise RuntimeError(
        "Real dataset access is forbidden."
    )


# ============================================================
# SYNTHETIC DATASETS
# ============================================================

def create_dataset(split):

    period = mc.SPLIT_DATES[split]

    dates = pd.date_range(
        period["start"],
        period["end"],
        freq="D",
    )

    n_rows = len(dates) * CELL_COUNT

    X, y = create_synthetic_data(
        n_rows
    )

    metadata = pd.DataFrame({

        "cell_id": np.tile(
            [
                f"synthetic_{i:03d}"
                for i in range(CELL_COUNT)
            ],
            len(dates),
        ),

        "date": dates.repeat(
            CELL_COUNT
        ),

        "latitude": np.tile(
            np.linspace(
                36,
                41,
                CELL_COUNT,
            ),
            len(dates),
        ),

        "longitude": np.tile(
            np.linspace(
                27,
                40,
                CELL_COUNT,
            ),
            len(dates),
        ),

        "province": "SYNTHETIC",

        "block_id": "synthetic_block",
    })

    metadata["forecast_origin"] = (
        metadata["date"]
        - pd.Timedelta(days=HORIZON)
    )

    month = metadata["date"].dt.month

    day = metadata["date"].dt.dayofyear

    year_length = np.where(
        metadata["date"].dt.is_leap_year,
        366,
        365,
    )

    calendar_values = {

        "month": month,

        "day_of_year": day,

        "season": (month % 12) // 3,

        "month_sin": np.sin(
            2 * np.pi * month / 12
        ),

        "month_cos": np.cos(
            2 * np.pi * month / 12
        ),

        "day_of_year_sin": np.sin(
            2 * np.pi * day / year_length
        ),

        "day_of_year_cos": np.cos(
            2 * np.pi * day / year_length
        ),
    }

    for column, values in (
        calendar_values.items()
    ):

        if column in X.columns:

            X[column] = np.asarray(
                values,
                dtype=np.float32,
            )

    if "elevation" in X.columns:

        X["elevation"] = np.tile(
            np.linspace(
                100,
                1800,
                CELL_COUNT,
                dtype=np.float32,
            ),
            len(dates),
        )

    y = y.astype(np.int8)

    y.name = mc.TARGET_COLUMN

    return data_loader.Dataset(
        X=X,
        y=y,
        metadata=metadata,
        feature_names=list(X.columns),
        horizon=HORIZON,
        split=split,
        feature_set="full",
    )


def create_all_datasets():

    datasets = {}

    for split in (
        "train",
        "validation",
        "test",
    ):

        dataset = create_dataset(
            split
        )

        datasets[split] = dataset

        print(
            f"{split}: "
            f"{len(dataset.y):,} rows | "
            f"{int(dataset.y.sum()):,} positives"
        )

        check(
            f"{split}: 180 features",
            dataset.X.shape[1] == 180,
        )

        check(
            f"{split}: unique cell-date keys",
            not dataset.metadata[
                ["cell_id", "date"]
            ].duplicated().any(),
        )

        check(
            f"{split}: complete synthetic grid",
            dataset.metadata.groupby(
                "date"
            )["cell_id"].nunique().eq(
                CELL_COUNT
            ).all(),
        )

    return datasets


# ============================================================
# TEMPORARY SYNTHETIC CONFIGURATION
# ============================================================

def build_synthetic_config(datasets):

    expected_rows = {

        split: len(dataset.y)

        for split, dataset
        in datasets.items()
    }

    expected_positives = {

        split: int(dataset.y.sum())

        for split, dataset
        in datasets.items()
    }

    calibration_config = copy.deepcopy(
        mc.CALIBRATION_CONFIG
    )

    validation = datasets[
        "validation"
    ]

    for split in (
        "calibration",
        "gap",
        "threshold_validation",
    ):

        period = calibration_config[
            split
        ]

        mask = validation.metadata[
            "date"
        ].between(
            pd.Timestamp(
                period["start"]
            ),
            pd.Timestamp(
                period["end"]
            ),
        )

        y = validation.y.loc[mask]

        period["expected_rows"] = len(y)

        period["expected_positive"] = (
            int(y.sum())
        )

        period["expected_negative"] = (
            len(y) - int(y.sum())
        )

        period["expected_days"] = (
            validation.metadata
            .loc[mask, "date"]
            .nunique()
        )

    return (
        expected_rows,
        expected_positives,
        calibration_config,
    )


# ============================================================
# SYNTHETIC DATA LOADER
# ============================================================

def make_synthetic_loader(
    datasets,
    access_state,
):

    def synthetic_loader(
        horizon,
        split,
        feature_set="full",
        *,
        for_cv=False,
    ):

        if horizon != HORIZON:

            raise ValueError(
                "Unexpected synthetic horizon."
            )

        if feature_set != "full":

            raise ValueError(
                "Expected full input features."
            )

        if split not in datasets:

            raise ValueError(
                "Unknown synthetic split."
            )

        if (
            split == "test"
            and not access_state[
                "test_authorized"
            ]
        ):

            raise PermissionError(
                "Synthetic test access "
                "is not authorized."
            )

        if for_cv and split != "train":

            raise ValueError(
                "CV must use training data."
            )

        DATA_ACCESS_LOG.append({
            "split": split,
            "horizon": horizon,
            "for_cv": for_cv,
            "synthetic_only": True,
        })

        dataset = datasets[split]

        return data_loader.Dataset(
            X=dataset.X.copy(deep=True),
            y=dataset.y.copy(deep=True),
            metadata=dataset.metadata.copy(
                deep=True
            ),
            feature_names=list(
                dataset.feature_names
            ),
            horizon=dataset.horizon,
            split=dataset.split,
            feature_set=dataset.feature_set,
        )

    return synthetic_loader


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

def make_config():

    return mp.ExperimentConfig(
        model_name="Synthetic_E2E_LR",
        horizon=HORIZON,
        experiment_group="Pipeline_Validation",
        feature_set="dynamic_only",
        sampling_method="ros",
        sampling_ratio=0.5,
        imbalance_strategy="ros",
        scaler="standard",
        pca_variance=0.95,
        class_weight_mode=None,
        random_state=SEED,
    )


def make_estimator():

    return LogisticRegression(
        max_iter=2000,
        random_state=SEED,
    )


# ============================================================
# TEMPORAL CV VALIDATION
# ============================================================

def validate_cv(
    estimator,
    config,
    datasets,
):

    print("\n" + "=" * 70)

    print("TEMPORAL CROSS-VALIDATION")

    print("=" * 70)

    expect_error(
        "Unauthorized CV rejected",
        lambda: mp.run_temporal_cv(
            estimator,
            config,
            allow_training=False,
        ),
        PermissionError,
    )

    dataset = datasets["train"]

    folds = temporal_cv.create_temporal_folds(
        dataset.metadata,
        HORIZON,
    )

    temporal_cv.validate_fold_targets(
        folds,
        dataset.y,
        dataset.metadata,
    )

    check(
        "Four temporal folds created",
        len(folds) == 4,
    )

    for fold in folds:

        train_metadata = (
            dataset.metadata.iloc[
                fold.train_indices
            ]
        )

        val_metadata = (
            dataset.metadata.iloc[
                fold.validation_indices
            ]
        )

        check(
            f"Fold {fold.fold_id}: no overlap",
            np.intersect1d(
                fold.train_indices,
                fold.validation_indices,
            ).size == 0,
        )

        check(
            f"Fold {fold.fold_id}: strict origin",
            val_metadata[
                "forecast_origin"
            ].min()
            > train_metadata[
                "date"
            ].max(),
        )

    result = mp.run_temporal_cv(
        estimator,
        config,
        allow_training=True,
        save_results=True,
    )

    check(
        "Four CV experiments completed",
        len(result.fold_results) == 4,
    )

    check(
        "CV summary fold count",
        result.summary["fold_count"] == 4,
    )

    check(
        "CV average precision aggregation",
        np.isclose(
            result.summary[
                "mean_average_precision"
            ],
            result.fold_results[
                "average_precision"
            ].mean(),
        ),
    )

    persistence.validate_cv_result(
        result
    )

    check(
        "CV persistence validation",
        True,
    )

    check(
        "CV output directory created",
        Path(
            result.output_directory
        ).is_dir(),
    )

    for filename in (
        "cv_results.csv",
        "cv_summary.json",
        "experiment_config.json",
        "estimator_parameters.joblib",
    ):

        check(
            f"CV artifact: {filename}",
            (
                Path(result.output_directory)
                / filename
            ).is_file(),
        )

    check(
        "CV accessed training only",
        all(
            entry["split"] == "train"
            for entry in DATA_ACCESS_LOG
        ),
    )

    selected = mp.select_best_cv_result(
        [result]
    )

    check(
        "CV result selected",
        selected is result,
    )

    return selected


# ============================================================
# FINAL TRAINING AND CALIBRATION
# ============================================================

def validate_final_training(
    estimator,
    config,
    cv_result,
):

    print("\n" + "=" * 70)

    print("FINAL TRAINING AND CALIBRATION")

    print("=" * 70)

    expect_error(
        "Unauthorized final training rejected",
        lambda: mp.fit_final_model(
            estimator,
            config,
            cv_result,
            allow_training=False,
        ),
        PermissionError,
    )

    final_model = mp.fit_final_model(
        estimator,
        config,
        cv_result,
        allow_training=True,
    )

    result = final_model.calibration_result

    summary = result["summary"]

    check(
        "Protocol C selected",
        summary["protocol"] == "C",
    )

    check(
        "Calibration fitted on calibration split",
        summary["calibration_fit_split"]
        == "calibration",
    )

    check(
        "Calibration method selection split",
        summary["method_selection_split"]
        == "threshold_validation",
    )

    check(
        "Threshold selection split",
        summary["threshold_selection_split"]
        == "threshold_validation",
    )

    check(
        "Valid calibration method",
        final_model.selected_method
        in mc.CALIBRATION_METHODS,
    )

    check(
        "Valid selected threshold",
        0 <= final_model.selected_threshold <= 1,
    )

    check(
        "No calibration sampling",
        summary["sampling_applied"] is False,
    )

    check(
        "No test access before authorization",
        not any(
            entry["split"] == "test"
            for entry in DATA_ACCESS_LOG
        ),
    )

    partitions = result["partitions"]

    calibration_partition = partitions[
        "calibration"
    ]

    threshold_partition = partitions[
        "threshold_validation"
    ]

    check(
        "Calibration and threshold rows disjoint",
        np.intersect1d(
            calibration_partition.indices,
            threshold_partition.indices,
        ).size == 0,
    )

    check(
        "Calibration strict temporal separation",
        threshold_partition.metadata[
            "forecast_origin"
        ].min()
        > calibration_partition.metadata[
            "date"
        ].max(),
    )

    check(
        "Final model automatically persisted",
        final_model.artifact_info
        is not None,
    )

    return final_model


# ============================================================
# PERSISTENCE AND RELOAD VALIDATION
# ============================================================

def validate_persistence(
    final_model,
    datasets,
    artifact_root,
):

    print("\n" + "=" * 70)

    print("MODEL PERSISTENCE")

    print("=" * 70)

    artifact_id = final_model.artifact_info[
        "artifact_id"
    ]

    directory = (
        artifact_root / artifact_id
    )

    check(
        "Artifact directory exists",
        directory.is_dir(),
    )

    check(
        "17 required artifact files",
        len(
            persistence.REQUIRED_ARTIFACTS
        ) == 17,
    )

    for filename in (
        persistence.REQUIRED_ARTIFACTS
    ):

        check(
            f"Artifact exists: {filename}",
            (directory / filename).is_file(),
        )

    persistence.validate_model_artifacts(
        artifact_id,
        root=artifact_root,
    )

    check(
        "Artifact manifest validation",
        True,
    )

    expect_error(
        "Untrusted model reload rejected",
        lambda: persistence.load_final_model(
            artifact_id,
            trusted_artifact=False,
            root=artifact_root,
        ),
        PermissionError,
    )

    loaded = persistence.load_final_model(
        artifact_id,
        trusted_artifact=True,
        root=artifact_root,
    )

    check(
        "Model configuration preserved",
        loaded.config == final_model.config,
    )

    check(
        "Selected features preserved",
        loaded.fitted_model.selected_features
        == final_model.fitted_model.selected_features,
    )

    check(
        "Calibration method preserved",
        loaded.selected_method
        == final_model.selected_method,
    )

    check(
        "Threshold preserved",
        loaded.selected_threshold
        == final_model.selected_threshold,
    )

    X = datasets["validation"].X

    original_probability, _ = (
        mp.predict_shared_model(
            final_model.fitted_model,
            X,
        )
    )

    loaded_probability, _ = (
        mp.predict_shared_model(
            loaded.fitted_model,
            X,
        )
    )

    check(
        "Reloaded raw predictions identical",
        np.array_equal(
            original_probability.to_numpy(),
            loaded_probability.to_numpy(),
        ),
    )

    original_calibrated = (
        final_model.selected_calibrator.predict(
            original_probability,
            split="threshold_validation",
        )
    )

    loaded_calibrated = (
        loaded.selected_calibrator.predict(
            loaded_probability,
            split="threshold_validation",
        )
    )

    check(
        "Reloaded calibrated predictions identical",
        np.array_equal(
            original_calibrated,
            loaded_calibrated,
        ),
    )

    # Temporarily corrupt a synthetic artifact,
    # verify rejection, then restore its bytes.

    target = directory / "selected_features.json"

    original_bytes = target.read_bytes()

    try:

        target.write_bytes(
            original_bytes + b"\nCORRUPTED"
        )

        try:

            persistence.validate_model_artifacts(
                artifact_id,
                root=artifact_root,
            )

        except (ValueError, RuntimeError):

            check(
                "Corrupted artifact rejected",
                True,
            )

        else:

            check(
                "Corrupted artifact rejected",
                False,
            )

    finally:

        target.write_bytes(
            original_bytes
        )

    persistence.validate_model_artifacts(
        artifact_id,
        root=artifact_root,
    )

    check(
        "Restored artifact validated",
        True,
    )

    return artifact_id


# ============================================================
# TEST AUTHORIZATION
# ============================================================

def validate_test_authorization(
    artifact_id,
    artifact_root,
    access_state,
):

    print("\n" + "=" * 70)

    print("SYNTHETIC FINAL TEST")

    print("=" * 70)

    status = persistence.get_test_status(
        artifact_id,
        root=artifact_root,
    )

    check(
        "Initial test status not authorized",
        status["status"] == "not_authorized",
    )

    expect_error(
        "Test without explicit permission rejected",
        lambda: persistence.evaluate_saved_model(
            artifact_id,
            allow_test=False,
            trusted_artifact=True,
            root=artifact_root,
        ),
        PermissionError,
    )

    expect_error(
        "Test without persistent authorization rejected",
        lambda: persistence.evaluate_saved_model(
            artifact_id,
            allow_test=True,
            trusted_artifact=True,
            root=artifact_root,
        ),
        PermissionError,
    )

    expect_error(
        "Authorization without frozen decisions rejected",
        lambda: persistence.authorize_final_test(
            artifact_id,
            approved_by="SYNTHETIC_VALIDATOR",
            confirm_all_decisions_frozen=False,
            root=artifact_root,
        ),
        PermissionError,
    )

    persistence.authorize_final_test(
        artifact_id,
        approved_by="SYNTHETIC_VALIDATOR",
        confirm_all_decisions_frozen=True,
        root=artifact_root,
    )

    status = persistence.get_test_status(
        artifact_id,
        root=artifact_root,
    )

    check(
        "Persistent authorization recorded",
        status["status"] == "authorized",
    )

    access_state[
        "test_authorized"
    ] = True

    result = persistence.evaluate_saved_model(
        artifact_id,
        allow_test=True,
        trusted_artifact=True,
        root=artifact_root,
    )

    check(
        "Synthetic test completed",
        result["test_status"]["status"]
        == "completed",
    )

    check(
        "Three final experiment variants",
        len(result["experiments"]) == 3,
    )

    check(
        "No final model refitting",
        result["summary"]["model_refitted"]
        is False,
    )

    check(
        "No calibrator refitting",
        result["summary"]["calibrator_refitted"]
        is False,
    )

    check(
        "No threshold reoptimization",
        result["summary"]["threshold_reoptimized"]
        is False,
    )

    expect_error(
        "Repeated synthetic test rejected",
        lambda: persistence.evaluate_saved_model(
            artifact_id,
            allow_test=True,
            trusted_artifact=True,
            root=artifact_root,
        ),
        PermissionError,
    )

    test_access_count = sum(
        entry["split"] == "test"
        for entry in DATA_ACCESS_LOG
    )

    check(
        "Synthetic test loaded exactly once",
        test_access_count == 1,
    )

    return result


# ============================================================
# EXPERIMENT LOGGING AND INTEGRITY
# ============================================================

def validate_experiment_integrity(
    cv_result,
    test_result,
    experiment_root,
    datasets,
):

    print("\n" + "=" * 70)

    print("EXPERIMENT INTEGRITY")

    print("=" * 70)

    json_files = list(
        (experiment_root / "parameters")
        .glob("*.json")
    )

    prediction_files = list(
        (experiment_root / "predictions")
        .glob("*.parquet")
    )

    check(
        "Seven experiment records",
        len(json_files) == 7,
    )

    check(
        "Seven prediction files",
        len(prediction_files) == 7,
    )

    records = {}

    for path in json_files:

        record = read_json(path)

        records[
            record["experiment_id"]
        ] = record

    check(
        "Unique experiment IDs",
        len(records) == 7,
    )

    cv_ids = set(
        cv_result.fold_results[
            "experiment_id"
        ]
    )

    final_ids = {

        entry["experiment_id"]

        for entry
        in test_result["experiments"]
    }

    check(
        "CV and final experiment IDs disjoint",
        not cv_ids.intersection(
            final_ids
        ),
    )

    check(
        "All expected experiment IDs logged",
        set(records) == cv_ids | final_ids,
    )

    expected_test = datasets["test"]

    expected_test_keys = (
        expected_test.metadata[
            ["cell_id", "date"]
        ]
        .assign(
            y_true=expected_test.y.to_numpy()
        )
    )

    seen_ids = set()

    for path in prediction_files:

        predictions = pd.read_parquet(
            path
        )

        check(
            f"{path.stem}: nonempty predictions",
            len(predictions) > 0,
        )

        ids = predictions[
            "experiment_id"
        ].unique()

        check(
            f"{path.stem}: single experiment ID",
            len(ids) == 1,
        )

        experiment_id = ids[0]

        check(
            f"{path.stem}: matching JSON record",
            experiment_id in records,
        )

        seen_ids.add(experiment_id)

        record = records[
            experiment_id
        ]

        split_values = predictions[
            "split"
        ].unique()

        check(
            f"{path.stem}: single split",
            len(split_values) == 1,
        )

        split = split_values[0]

        threshold = float(
            record["threshold"]
        )

        check(
            f"{path.stem}: threshold consistent",
            np.allclose(
                predictions["threshold"],
                threshold,
            ),
        )

        check(
            f"{path.stem}: unique prediction keys",
            not predictions[
                ["cell_id", "date"]
            ].duplicated().any(),
        )

        check(
            f"{path.stem}: valid probabilities",
            predictions[
                "y_probability"
            ].between(0, 1).all(),
        )

        expected_labels = (
            predictions["y_probability"]
            >= threshold
        ).astype(np.int8)

        check(
            f"{path.stem}: predicted labels correct",
            np.array_equal(
                predictions[
                    "y_pred"
                ].to_numpy(),
                expected_labels.to_numpy(),
            ),
        )

        recalculated = evaluate_predictions(
            predictions["y_true"],
            predictions["y_probability"],
            threshold=threshold,
        )

        recorded = record["metrics"][split]

        for metric in (
            "average_precision",
            "roc_auc",
            "precision",
            "recall",
            "f1",
            "f2",
            "brier_score",
            "tn",
            "fp",
            "fn",
            "tp",
        ):

            check(
                f"{path.stem}: {metric} consistent",
                np.isclose(
                    recalculated[metric],
                    recorded[metric],
                    rtol=1e-9,
                    atol=1e-10,
                ),
            )

        if split == "test":

            merged = predictions.merge(
                expected_test_keys,
                on=["cell_id", "date"],
                how="outer",
                suffixes=(
                    "_prediction",
                    "_expected",
                ),
                indicator=True,
                validate="one_to_one",
            )

            check(
                f"{path.stem}: complete test coverage",
                merged["_merge"].eq(
                    "both"
                ).all(),
            )

            check(
                f"{path.stem}: correct test targets",
                np.array_equal(
                    merged[
                        "y_true_prediction"
                    ],
                    merged[
                        "y_true_expected"
                    ],
                ),
            )

    check(
        "All experiment predictions accounted for",
        seen_ids == set(records),
    )

    for entry in test_result[
        "experiments"
    ]:

        check(
            f"{entry['variant']}: prediction saved",
            entry["prediction_saved"]
            is True,
        )


# ============================================================
# REPORTS
# ============================================================

def save_reports(error=None):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checks = pd.DataFrame(
        CHECKS,
        columns=[
            "check",
            "passed",
            "detail",
        ],
    )

    passed = int(
        checks["passed"].sum()
    )

    failed = len(checks) - passed

    summary = {

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation_scope":
            "synthetic_end_to_end",

        "horizon": HORIZON,

        "synthetic_cells": CELL_COUNT,

        "total_checks": len(checks),

        "passed_checks": passed,

        "failed_checks": failed,

        "synthetic_train_accesses": sum(
            item["split"] == "train"
            for item in DATA_ACCESS_LOG
        ),

        "synthetic_validation_accesses": sum(
            item["split"] == "validation"
            for item in DATA_ACCESS_LOG
        ),

        "synthetic_test_accesses": sum(
            item["split"] == "test"
            for item in DATA_ACCESS_LOG
        ),

        "production_models_trained": 0,

        "real_datasets_loaded": 0,

        "real_test_datasets_loaded": 0,

        "error": error,

        "status": (
            "PASS"
            if failed == 0 and error is None
            else "FAIL"
        ),
    }

    checks.to_csv(
        OUTPUT_DIR
        / "end_to_end_checks.csv",
        index=False,
    )

    checks.loc[
        ~checks["passed"]
    ].to_csv(
        OUTPUT_DIR
        / "failed_checks.csv",
        index=False,
    )

    pd.DataFrame(
        DATA_ACCESS_LOG
    ).to_csv(
        OUTPUT_DIR
        / "synthetic_data_access_log.csv",
        index=False,
    )

    with (
        OUTPUT_DIR
        / "end_to_end_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "SYNTHETIC END-TO-END VALIDATION"
    )

    print("=" * 70)

    print("Real dataset access: BLOCKED")

    print("Production training: DISABLED")

    print("Synthetic grid cells:", CELL_COUNT)

    error = None

    try:

        datasets = create_all_datasets()

        (
            expected_rows,
            expected_positives,
            calibration_config,
        ) = build_synthetic_config(
            datasets
        )

        access_state = {
            "test_authorized": False,
        }

        synthetic_loader = (
            make_synthetic_loader(
                datasets,
                access_state,
            )
        )

        # All generated models and experiment
        # records are isolated in a temporary
        # directory, not production outputs.

        with TemporaryDirectory(
            prefix="wildfire_synthetic_e2e_"
        ) as temporary:

            root = Path(temporary)

            artifact_root = (
                root / "Model_Artifacts"
            )

            experiment_root = (
                root / "Pipeline_Validation"
            )

            original_save_final = (
                persistence.save_final_model
            )

            def isolated_save_final(
                final_model,
                cv_result,
                **kwargs,
            ):

                return original_save_final(
                    final_model,
                    cv_result,
                    root=artifact_root,
                )

            with ExitStack() as stack:

                # Never invoke the real loader.

                stack.enter_context(
                    patch.object(
                        data_loader,
                        "load_dataset",
                        side_effect=block_real_data,
                    )
                )

                stack.enter_context(
                    patch.object(
                        mp,
                        "load_dataset",
                        side_effect=synthetic_loader,
                    )
                )

                # Redirect all persistent outputs.

                stack.enter_context(
                    patch.object(
                        mc,
                        "MODELING_DIR",
                        root,
                    )
                )

                stack.enter_context(
                    patch.object(
                        logger,
                        "get_experiment_dir",
                        return_value=experiment_root,
                    )
                )

                stack.enter_context(
                    patch.object(
                        persistence,
                        "save_final_model",
                        side_effect=isolated_save_final,
                    )
                )

                # Temporarily adapt expected counts
                # to the smaller synthetic grid.

                stack.enter_context(
                    patch.object(
                        temporal_cv,
                        "EXPECTED_CELL_COUNT",
                        CELL_COUNT,
                    )
                )

                stack.enter_context(
                    patch.object(
                        temporal_cv,
                        "EXPECTED_SPLIT_ROWS",
                        expected_rows,
                    )
                )

                stack.enter_context(
                    patch.object(
                        calibration,
                        "EXPECTED_CELL_COUNT",
                        CELL_COUNT,
                    )
                )

                stack.enter_context(
                    patch.object(
                        calibration,
                        "EXPECTED_SPLIT_ROWS",
                        expected_rows,
                    )
                )

                stack.enter_context(
                    patch.object(
                        calibration,
                        "EXPECTED_POSITIVE_COUNTS",
                        expected_positives,
                    )
                )

                stack.enter_context(
                    patch.object(
                        calibration,
                        "CALIBRATION_CONFIG",
                        calibration_config,
                    )
                )

                stack.enter_context(
                    patch.object(
                        calibration,
                        "CALIBRATION_MIN_POSITIVE_SAMPLES",
                        20,
                    )
                )

                stack.enter_context(
                    patch.object(
                        calibration,
                        "CALIBRATION_MIN_NEGATIVE_SAMPLES",
                        20,
                    )
                )

                config = make_config()

                estimator = make_estimator()

                cv_result = validate_cv(
                    estimator,
                    config,
                    datasets,
                )

                final_model = (
                    validate_final_training(
                        estimator,
                        config,
                        cv_result,
                    )
                )

                artifact_id = (
                    validate_persistence(
                        final_model,
                        datasets,
                        artifact_root,
                    )
                )

                test_result = (
                    validate_test_authorization(
                        artifact_id,
                        artifact_root,
                        access_state,
                    )
                )

                validate_experiment_integrity(
                    cv_result,
                    test_result,
                    experiment_root,
                    datasets,
                )

            check(
                "Production modeling directory restored",
                mc.MODELING_DIR != root,
            )

        check(
            "Temporary artifacts cleaned",
            not root.exists(),
        )

    except Exception as exception:

        error = (
            f"{type(exception).__name__}: "
            f"{exception}"
        )

        traceback.print_exc()

    summary = save_reports(
        error=error
    )

    print("\n" + "=" * 70)

    print("END-TO-END VALIDATION SUMMARY")

    print("=" * 70)

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nReports:", OUTPUT_DIR)

    if summary["status"] != "PASS":

        raise SystemExit(1)


if __name__ == "__main__":

    main()