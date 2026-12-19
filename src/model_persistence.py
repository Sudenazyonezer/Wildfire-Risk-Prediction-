"""
Model persistence for Wildfire Risk Prediction.

Responsibilities:
    - Persist temporal CV results.
    - Save and restore fitted model components.
    - Persist calibration reports.
    - Validate artifacts using SHA-256.
    - Maintain persistent final test status.
    - Log final evaluation experiments.

Importing or executing this module directly does not
train models or load project datasets.
"""

from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
import platform
import shutil
import tempfile
import uuid

import joblib
import numpy as np
import pandas as pd
import sklearn

from model_config import (
    MODELING_DIR,
    SPLIT_DATES,
    CALIBRATION_CONFIG,
    DEFAULT_THRESHOLD,
)

from model_pipeline import (
    ExperimentConfig,
    CVResult,
    FinalModel,
    FittedModel,
    validate_experiment_config,
    select_best_cv_result,
    _evaluate_final_test,
    require_test_authorization,
    build_experiment_record,
)

from experiment_logger import (
    log_experiment,
    save_predictions,
)


# ============================================================
# 1. SETTINGS
# ============================================================

ARTIFACT_ROOT = (
    MODELING_DIR / "Model_Artifacts"
)

ARTIFACT_VERSION = 1

MANIFEST_FILENAME = "artifact_manifest.json"

TEST_STATUS_FILENAME = "test_status.json"

REQUIRED_ARTIFACTS = (
    "model.joblib",
    "feature_selector.joblib",
    "calibrator.joblib",
    "fitted_model_info.joblib",
    "experiment_config.json",
    "selected_features.json",
    "cv_results.csv",
    "cv_summary.json",
    "estimator_parameters.joblib",
    "calibration_summary.json",
    "calibration_metrics.csv",
    "calibration_reliability.csv",
    "calibration_partitions.csv",
    "threshold_comparison.csv",
    "threshold_candidates.csv",
    "calibrator_parameters.json",
    "environment.json",
)


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def json_default(value):

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, datetime):
        return value.isoformat()

    raise TypeError(
        f"Unsupported JSON type: {type(value)}"
    )


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                payload,
                file,
                indent=2,
                ensure_ascii=False,
                default=json_default,
                allow_nan=False,
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            path,
        )

    finally:

        if temporary_path.exists():
            temporary_path.unlink()

    return path


def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def calculate_file_hash(path):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(path)

    sha256 = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def create_artifact_id(config):

    validate_experiment_config(config)

    model_name = "".join(
        character
        if character.isascii()
        and (
            character.isalnum()
            or character in "-_"
        )
        else "_"
        for character in config.model_name
    )[:60]

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%dT%H%M%S"
    )

    return (
        f"{model_name}"
        f"_H{config.horizon:02d}"
        f"_{timestamp}"
        f"_{uuid.uuid4().hex[:12]}"
    )


def validate_artifact_id(artifact_id):

    if (
        not isinstance(artifact_id, str)
        or not artifact_id
        or len(artifact_id) > 180
    ):

        raise ValueError(
            "Invalid artifact ID."
        )

    if not all(
        character.isascii()
        and (
            character.isalnum()
            or character in "-_"
        )
        for character in artifact_id
    ):

        raise ValueError(
            "Unsafe artifact ID."
        )

    return artifact_id


def get_artifact_directory(
    artifact_id,
    *,
    root=ARTIFACT_ROOT,
):

    validate_artifact_id(
        artifact_id
    )

    return Path(root) / artifact_id


# ============================================================
# 3. EXCLUSIVE LOCAL LOCK
# ============================================================

@contextmanager
def artifact_lock(directory):

    directory = Path(directory)

    lock_path = (
        directory / ".artifact.lock"
    )

    try:

        descriptor = os.open(
            lock_path,
            os.O_CREAT
            | os.O_EXCL
            | os.O_WRONLY,
        )

    except FileExistsError as error:

        raise RuntimeError(
            "Artifact is locked. Another operation "
            "may be running, or a previous operation "
            "was interrupted."
        ) from error

    try:

        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
        ) as file:

            file.write(
                f"PID: {os.getpid()}\n"
                f"Created: {utc_now()}\n"
            )

        yield

    finally:

        if lock_path.exists():
            lock_path.unlink()


# ============================================================
# 4. ENVIRONMENT INFORMATION
# ============================================================

def optional_package_versions():
    result = {}
    for name in ("imbalanced-learn", "scipy", "pyarrow", "xgboost", "lightgbm", "catboost"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def get_environment_information():

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "optional_packages": optional_package_versions(),
        "created_at": utc_now(),
    }


def validate_environment(
    saved_environment,
):

    current = (
        get_environment_information()
    )

    checked_packages = (
        "python",
        "numpy",
        "pandas",
        "scikit_learn",
        "joblib",
        "optional_packages",
    )

    differences = {}

    for package in checked_packages:

        if (
            saved_environment[package]
            != current[package]
        ):

            differences[package] = {
                "saved":
                    saved_environment[package],

                "current":
                    current[package],
            }

    if differences:

        raise RuntimeError(
            "Artifact environment mismatch: "
            f"{differences}"
        )

    return True


# ============================================================
# 5. CV RESULT VALIDATION
# ============================================================

def validate_cv_result(cv_result):

    if not isinstance(
        cv_result,
        CVResult,
    ):

        raise TypeError(
            "Expected CVResult."
        )

    validate_experiment_config(
        cv_result.config
    )

    select_best_cv_result(
        [cv_result]
    )

    table = cv_result.fold_results

    if len(table) != 4:

        raise ValueError(
            "Exactly four CV folds are required."
        )

    if table["fold_id"].duplicated().any():

        raise ValueError(
            "Duplicate CV fold IDs."
        )

    required_metrics = (
        "average_precision",
        "roc_auc",
        "f2",
        "recall",
        "precision",
    )

    for metric in required_metrics:

        values = table[
            metric
        ].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Invalid CV metric: {metric}"
            )

        if (
            (values < 0).any()
            or (values > 1).any()
        ):

            raise ValueError(
                f"CV metric outside [0, 1]: "
                f"{metric}"
            )

        summary_key = (
            f"mean_{metric}"
        )

        if not np.isclose(
            values.mean(),
            cv_result.summary[summary_key],
            rtol=0,
            atol=1e-12,
        ):

            raise ValueError(
                f"CV summary mismatch: "
                f"{summary_key}"
            )

    expected_std = table[
        "average_precision"
    ].std(ddof=0)

    if not np.isclose(
        expected_std,
        cv_result.summary[
            "std_average_precision"
        ],
        rtol=0,
        atol=1e-12,
    ):

        raise ValueError(
            "CV AP standard deviation mismatch."
        )

    return True


# ============================================================
# 6. SAVE CV RESULTS
# ============================================================

def save_cv_results(
    cv_result,
    output_directory,
):

    validate_cv_result(
        cv_result
    )

    directory = Path(
        output_directory
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filenames = (
        "cv_results.csv",
        "cv_summary.json",
        "experiment_config.json",
        "estimator_parameters.joblib",
    )

    for filename in filenames:

        if (
            directory / filename
        ).exists():

            raise FileExistsError(
                directory / filename
            )

    cv_result.fold_results.to_csv(
        directory / "cv_results.csv",
        index=False,
    )

    write_json(
        directory / "cv_summary.json",
        cv_result.summary,
    )

    write_json(
        directory / "experiment_config.json",
        asdict(cv_result.config),
    )

    joblib.dump(
        cv_result.estimator_parameters,
        directory / "estimator_parameters.joblib",
        compress=3,
    )

    return directory


# ============================================================
# 7. ARTIFACT MANIFEST
# ============================================================

def build_artifact_manifest(
    directory,
    artifact_id,
):

    directory = Path(directory)

    files = {}

    for filename in REQUIRED_ARTIFACTS:

        path = directory / filename

        if not path.is_file():

            raise FileNotFoundError(path)

        files[filename] = {
            "size_bytes":
                path.stat().st_size,

            "sha256":
                calculate_file_hash(path),
        }

    return {
        "artifact_version":
            ARTIFACT_VERSION,

        "artifact_id":
            artifact_id,

        "created_at":
            utc_now(),

        "files":
            files,
    }


def validate_model_artifacts(
    artifact_id,
    *,
    root=ARTIFACT_ROOT,
):

    directory = get_artifact_directory(
        artifact_id,
        root=root,
    )

    manifest = read_json(
        directory / MANIFEST_FILENAME
    )

    if (
        manifest["artifact_version"]
        != ARTIFACT_VERSION
    ):

        raise ValueError(
            "Unsupported artifact version."
        )

    if (
        manifest["artifact_id"]
        != artifact_id
    ):

        raise ValueError(
            "Artifact ID mismatch."
        )

    if set(manifest["files"]) != set(
        REQUIRED_ARTIFACTS
    ):

        raise ValueError(
            "Unexpected artifact file inventory."
        )

    rows = []

    for filename in REQUIRED_ARTIFACTS:

        path = directory / filename

        if (
            not path.is_file()
            or path.is_symlink()
        ):

            raise FileNotFoundError(path)

        expected = manifest[
            "files"
        ][filename]

        actual_size = (
            path.stat().st_size
        )

        actual_hash = (
            calculate_file_hash(path)
        )

        size_match = (
            actual_size
            == expected["size_bytes"]
        )

        hash_match = (
            actual_hash
            == expected["sha256"]
        )

        rows.append({
            "filename": filename,
            "size_match": size_match,
            "hash_match": hash_match,
            "passed": (
                size_match and hash_match
            ),
        })

    report = pd.DataFrame(rows)

    if not report["passed"].all():

        failed = report.loc[
            ~report["passed"],
            "filename",
        ].tolist()

        raise RuntimeError(
            f"Artifact integrity failed: {failed}"
        )

    return report


# ============================================================
# 8. FINAL MODEL VALIDATION
# ============================================================

def validate_final_model(
    final_model,
    cv_result,
):

    if not isinstance(
        final_model,
        FinalModel,
    ):

        raise TypeError(
            "Expected FinalModel."
        )

    validate_cv_result(
        cv_result
    )

    if final_model.test_evaluated:

        raise ValueError(
            "Cannot register an already tested model."
        )

    if final_model.config != cv_result.config:

        raise ValueError(
            "CV and final model config mismatch."
        )

    if (
        final_model.fitted_model.config
        != final_model.config
    ):

        raise ValueError(
            "Fitted model configuration mismatch."
        )

    if (
        final_model.cv_summary
        != cv_result.summary
    ):

        raise ValueError(
            "CV summary mismatch."
        )

    threshold = float(
        final_model.selected_threshold
    )

    if (
        not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):

        raise ValueError(
            "Invalid selected threshold."
        )

    if (
        final_model.selected_method
        not in CALIBRATION_CONFIG["methods"]
    ):

        raise ValueError(
            "Invalid calibration method."
        )

    if (
        final_model.selected_calibrator.method_
        != final_model.selected_method
    ):

        raise ValueError(
            "Calibrator method mismatch."
        )

    result = (
        final_model.calibration_result
    )

    if (
        result["selected_method"]
        != final_model.selected_method
    ):

        raise ValueError(
            "Calibration result method mismatch."
        )

    if (
        float(result["selected_threshold"])
        != threshold
    ):

        raise ValueError(
            "Calibration threshold mismatch."
        )

    features = (
        final_model.fitted_model
        .selected_features
    )

    if not features:

        raise ValueError(
            "No selected features."
        )

    if len(features) != len(set(features)):

        raise ValueError(
            "Duplicate selected features."
        )

    if features != list(
        final_model.fitted_model
        .selector.selected_features_
    ):

        raise ValueError(
            "Feature selector mismatch."
        )

    return True


# ============================================================
# 9. SAVE FINAL MODEL
# ============================================================

def save_final_model(
    final_model,
    cv_result,
    *,
    root=ARTIFACT_ROOT,
):

    validate_final_model(
        final_model,
        cv_result,
    )

    root = Path(root)

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_id = create_artifact_id(
        final_model.config
    )

    destination = get_artifact_directory(
        artifact_id,
        root=root,
    )

    if destination.exists():

        raise FileExistsError(
            destination
        )

    temporary_directory = Path(
        tempfile.mkdtemp(
            prefix=".artifact_",
            dir=root,
        )
    )

    try:

        fitted = (
            final_model.fitted_model
        )

        calibration = (
            final_model.calibration_result
        )

        save_cv_results(
            cv_result,
            temporary_directory,
        )

        joblib.dump(
            fitted.pipeline,
            temporary_directory
            / "model.joblib",
            compress=3,
        )

        joblib.dump(
            fitted.selector,
            temporary_directory
            / "feature_selector.joblib",
            compress=3,
        )

        joblib.dump(
            final_model.selected_calibrator,
            temporary_directory
            / "calibrator.joblib",
            compress=3,
        )

        fitted_info = {
            "class_counts_before":
                fitted.class_counts_before,

            "class_counts_after":
                fitted.class_counts_after,

            "class_weights":
                fitted.class_weights,

            "sampling_report":
                fitted.sampling_report,

            "effective_scaler":
                fitted.effective_scaler,

            "pca_n_components":
                fitted.pca_n_components,

            "fit_time_seconds":
                fitted.fit_time_seconds,
        }

        joblib.dump(
            fitted_info,
            temporary_directory
            / "fitted_model_info.joblib",
            compress=3,
        )

        write_json(
            temporary_directory
            / "selected_features.json",
            {
                "feature_set":
                    final_model.config.feature_set,

                "feature_count":
                    len(fitted.selected_features),

                "features":
                    fitted.selected_features,
            },
        )

        calibration_summary = {
            "protocol": "C",

            "selected_method":
                final_model.selected_method,

            "selected_threshold":
                final_model.selected_threshold,

            "method_selection":
                calibration["method_selection"],

            "threshold_result":
                calibration["threshold_result"],

            "summary":
                calibration["summary"],
        }

        write_json(
            temporary_directory
            / "calibration_summary.json",
            calibration_summary,
        )

        write_json(
            temporary_directory
            / "calibrator_parameters.json",
            final_model.selected_calibrator
            .get_parameters(),
        )

        table_mapping = {
            "calibration_metrics.csv":
                "calibration_metrics",

            "calibration_reliability.csv":
                "reliability_table",

            "calibration_partitions.csv":
                "partition_summary",

            "threshold_comparison.csv":
                "threshold_comparison",

            "threshold_candidates.csv":
                "threshold_table",
        }

        for filename, key in (
            table_mapping.items()
        ):

            calibration[key].to_csv(
                temporary_directory / filename,
                index=False,
            )

        write_json(
            temporary_directory
            / "environment.json",
            get_environment_information(),
        )

        manifest = build_artifact_manifest(
            temporary_directory,
            artifact_id,
        )

        write_json(
            temporary_directory
            / MANIFEST_FILENAME,
            manifest,
        )

        write_json(
            temporary_directory
            / TEST_STATUS_FILENAME,
            {
                "artifact_id": artifact_id,

                "manifest_sha256":
                    calculate_file_hash(
                        temporary_directory
                        / MANIFEST_FILENAME
                    ),

                "status": "not_authorized",

                "authorized_by": None,

                "authorized_at": None,

                "test_started_at": None,

                "test_completed_at": None,

                "experiment_ids": [],

                "error_message": None,
            },
        )

        temporary_directory.rename(
            destination
        )

    except Exception:

        if temporary_directory.exists():

            shutil.rmtree(
                temporary_directory
            )

        raise

    validate_model_artifacts(
        artifact_id,
        root=root,
    )

    return {
        "artifact_id": artifact_id,

        "artifact_directory":
            destination,

        "manifest_path":
            destination / MANIFEST_FILENAME,

        "test_status":
            "not_authorized",
    }


# ============================================================
# 10. PERSISTENT TEST STATUS
# ============================================================

def get_test_status(
    artifact_id,
    *,
    root=ARTIFACT_ROOT,
):

    directory = get_artifact_directory(
        artifact_id,
        root=root,
    )

    status = read_json(
        directory / TEST_STATUS_FILENAME
    )

    if status["artifact_id"] != artifact_id:

        raise ValueError(
            "Test status artifact mismatch."
        )

    actual_manifest_hash = (
        calculate_file_hash(
            directory / MANIFEST_FILENAME
        )
    )

    if (
        status["manifest_sha256"]
        != actual_manifest_hash
    ):

        raise RuntimeError(
            "Manifest changed after registration."
        )

    allowed_statuses = (
        "not_authorized",
        "authorized",
        "in_progress",
        "completed",
        "failed",
    )

    if status["status"] not in allowed_statuses:

        raise ValueError(
            "Invalid test status."
        )

    return status


def authorize_final_test(
    artifact_id,
    *,
    approved_by,
    confirm_all_decisions_frozen=False,
    root=ARTIFACT_ROOT,
):

    if confirm_all_decisions_frozen is not True:

        raise PermissionError(
            "All experiment decisions must "
            "be frozen before final testing."
        )

    if (
        not isinstance(approved_by, str)
        or not approved_by.strip()
    ):

        raise ValueError(
            "Approval information is required."
        )

    directory = get_artifact_directory(
        artifact_id,
        root=root,
    )

    with artifact_lock(directory):

        validate_model_artifacts(
            artifact_id,
            root=root,
        )

        status = get_test_status(
            artifact_id,
            root=root,
        )

        if (
            status["status"]
            != "not_authorized"
        ):

            raise RuntimeError(
                "Artifact cannot be authorized "
                "in its current state."
            )

        status.update({
            "status": "authorized",

            "authorized_by":
                approved_by.strip(),

            "authorized_at":
                utc_now(),
        })

        write_json(
            directory / TEST_STATUS_FILENAME,
            status,
        )

    return status


# ============================================================
# 11. LOAD SAVED FINAL MODEL
# ============================================================

def load_final_model(
    artifact_id,
    *,
    trusted_artifact=False,
    root=ARTIFACT_ROOT,
):

    # Joblib uses pickle-based deserialization.
    # Only load trusted artifacts.

    if trusted_artifact is not True:

        raise PermissionError(
            "Explicit trusted-artifact "
            "confirmation is required."
        )

    directory = get_artifact_directory(
        artifact_id,
        root=root,
    )

    validate_model_artifacts(
        artifact_id,
        root=root,
    )

    validate_environment(
        read_json(
            directory / "environment.json"
        )
    )

    config = ExperimentConfig(
        **read_json(
            directory
            / "experiment_config.json"
        )
    )

    validate_experiment_config(config)

    feature_info = read_json(
        directory / "selected_features.json"
    )

    calibration_summary = read_json(
        directory / "calibration_summary.json"
    )

    cv_summary = read_json(
        directory / "cv_summary.json"
    )

    pipeline = joblib.load(
        directory / "model.joblib"
    )

    selector = joblib.load(
        directory / "feature_selector.joblib"
    )

    calibrator = joblib.load(
        directory / "calibrator.joblib"
    )

    fitted_info = joblib.load(
        directory / "fitted_model_info.joblib"
    )

    features = feature_info["features"]

    if (
        len(features)
        != feature_info["feature_count"]
    ):

        raise ValueError(
            "Saved feature count mismatch."
        )

    if (
        features
        != list(selector.selected_features_)
    ):

        raise ValueError(
            "Saved feature selector mismatch."
        )

    method = calibration_summary[
        "selected_method"
    ]

    if method != calibrator.method_:

        raise ValueError(
            "Saved calibrator method mismatch."
        )

    threshold = float(
        calibration_summary[
            "selected_threshold"
        ]
    )

    if (
        not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):

        raise ValueError(
            "Invalid saved threshold."
        )

    fitted = FittedModel(
        config=config,
        selector=selector,
        pipeline=pipeline,
        selected_features=features,
        **fitted_info,
    )

    status = get_test_status(
        artifact_id,
        root=root,
    )

    return FinalModel(
        config=config,

        fitted_model=fitted,

        calibration_result=
            calibration_summary,

        selected_calibrator=
            calibrator,

        selected_method=method,

        selected_threshold=threshold,

        cv_summary=cv_summary,

        test_evaluated=(
            status["status"]
            in (
                "in_progress",
                "completed",
                "failed",
            )
        ),
    )


# ============================================================
# 12. FINAL EXPERIMENT LOGGING
# ============================================================

def log_final_experiments(
    final_model,
    test_result,
    artifact_id,
    *,
    root=ARTIFACT_ROOT,
):

    directory = get_artifact_directory(
        artifact_id,
        root=root,
    )

    status = get_test_status(
        artifact_id,
        root=root,
    )

    if status["status"] != "in_progress":

        raise PermissionError(
            "Final logging requires an active "
            "authorized test operation."
        )

    config = final_model.config

    train_metadata = pd.DataFrame({
        "date": pd.to_datetime([
            SPLIT_DATES["train"]["start"],
            SPLIT_DATES["train"]["end"],
        ]),
    })

    threshold_period = (
        CALIBRATION_CONFIG[
            "threshold_validation"
        ]
    )

    validation_metadata = pd.DataFrame({
        "date": pd.to_datetime([
            threshold_period["start"],
            threshold_period["end"],
        ]),
    })

    variants = (
        {
            "variant": "raw_default",

            "probability_type": "raw",

            "probability":
                test_result["raw_probability"],

            "threshold":
                DEFAULT_THRESHOLD,

            "metrics":
                test_result["raw_default_metrics"],

            "optimized": False,
        },

        {
            "variant": "calibrated_default",

            "probability_type": "calibrated",

            "probability":
                test_result[
                    "calibrated_probability"
                ],

            "threshold":
                DEFAULT_THRESHOLD,

            "metrics":
                test_result[
                    "calibrated_default_metrics"
                ],

            "optimized": False,
        },

        {
            "variant": "calibrated_optimized",

            "probability_type": "calibrated",

            "probability":
                test_result[
                    "calibrated_probability"
                ],

            "threshold":
                final_model.selected_threshold,

            "metrics":
                test_result[
                    "calibrated_optimized_metrics"
                ],

            "optimized": True,
        },
    )

    logged_experiments = []

    for variant in variants:

        record = build_experiment_record(
            final_model.fitted_model,

            {
                "test": variant["metrics"]
            },

            train_metadata,

            validation_metadata,

            test_result[
                "inference_time_seconds"
            ],

            threshold=variant["threshold"],

            threshold_selection_split=(
                "threshold_validation"
                if variant["optimized"]
                else None
            ),

            threshold_selection_metric=(
                "f2"
                if variant["optimized"]
                else None
            ),
        )

        logged = log_experiment(
            record
        )

        experiment_id = logged[
            "experiment_id"
        ]

        entry = {
            "artifact_id": artifact_id,

            "experiment_id": experiment_id,

            "variant":
                variant["variant"],

            "probability_type":
                variant["probability_type"],

            "calibration_method": (
                "raw"
                if variant["probability_type"]
                == "raw"
                else final_model.selected_method
            ),

            "threshold":
                variant["threshold"],

            "prediction_saved": False,
        }

        logged_experiments.append(entry)

        # Save progress before writing predictions.
        # Interrupted writes remain traceable.

        status["experiment_ids"] = [
            item["experiment_id"]
            for item in logged_experiments
        ]

        write_json(
            directory / TEST_STATUS_FILENAME,
            status,
        )

        write_json(
            directory / "final_experiment_links.json",
            logged_experiments,
        )

        save_predictions(
            experiment_id,
            config.experiment_group,
            "test",
            test_result["metadata"],
            test_result["y_true"],
            variant["probability"],
            config.horizon,
            threshold=variant["threshold"],
            probability_type=(
                variant["probability_type"]
            ),
        )

        entry["prediction_saved"] = True

        write_json(
            directory / "final_experiment_links.json",
            logged_experiments,
        )

    return logged_experiments


# ============================================================
# 13. EVALUATE SAVED MODEL
# ============================================================

def evaluate_saved_model(
    artifact_id,
    *,
    allow_test=False,
    trusted_artifact=False,
    root=ARTIFACT_ROOT,
):

    require_test_authorization(
        allow_test
    )

    if trusted_artifact is not True:

        raise PermissionError(
            "Trusted artifact confirmation "
            "is required."
        )

    directory = get_artifact_directory(
        artifact_id,
        root=root,
    )

    with artifact_lock(directory):

        status = get_test_status(
            artifact_id,
            root=root,
        )

        if status["status"] != "authorized":

            raise PermissionError(
                "Final test is not authorized "
                "or has already been attempted."
            )

        final_model = load_final_model(
            artifact_id,
            trusted_artifact=True,
            root=root,
        )

        status.update({
            "status": "in_progress",

            "test_started_at":
                utc_now(),
        })

        write_json(
            directory / TEST_STATUS_FILENAME,
            status,
        )

        try:

            result = _evaluate_final_test(
                final_model,
                allow_test=True,
            )

            summary = {
                "artifact_id":
                    artifact_id,

                "model_name":
                    result["model_name"],

                "horizon":
                    result["horizon"],

                "selected_method":
                    result["selected_method"],

                "selected_threshold":
                    result["selected_threshold"],

                "raw_default_metrics":
                    result["raw_default_metrics"],

                "calibrated_default_metrics":
                    result[
                        "calibrated_default_metrics"
                    ],

                "calibrated_optimized_metrics":
                    result[
                        "calibrated_optimized_metrics"
                    ],

                "raw_calibration_metrics":
                    result[
                        "raw_calibration_metrics"
                    ],

                "calibrated_metrics":
                    result["calibrated_metrics"],

                "model_refitted": False,

                "calibrator_refitted": False,

                "threshold_reoptimized": False,
            }

            write_json(
                directory / "final_test_summary.json",
                summary,
            )

            experiments = log_final_experiments(
                final_model,
                result,
                artifact_id,
                root=root,
            )

            status = get_test_status(
                artifact_id,
                root=root,
            )

            status.update({
                "status": "completed",

                "test_completed_at":
                    utc_now(),

                "experiment_ids": [
                    entry["experiment_id"]
                    for entry in experiments
                ],

                "error_message": None,
            })

            write_json(
                directory / TEST_STATUS_FILENAME,
                status,
            )

            return {
                "summary": summary,

                "experiments": experiments,

                "test_status": status,
            }

        except Exception as error:

            status = get_test_status(
                artifact_id,
                root=root,
            )

            status.update({
                "status": "failed",

                "error_message": (
                    f"{type(error).__name__}: "
                    f"{error}"
                ),
            })

            write_json(
                directory / TEST_STATUS_FILENAME,
                status,
            )

            raise


# ============================================================
# 14. IMPORT SMOKE CHECK
# ============================================================

def main():

    print("=" * 70)

    print("MODEL PERSISTENCE MODULE")

    print("=" * 70)

    print(
        "Module imported successfully."
    )

    print(
        "Artifact format version:",
        ARTIFACT_VERSION,
    )

    print(
        "Required artifact files:",
        len(REQUIRED_ARTIFACTS),
    )

    print(
        "Artifact root:",
        ARTIFACT_ROOT,
    )

    print("\nAVAILABLE COMPONENTS")

    print("-" * 70)

    print("CV persistence: AVAILABLE")

    print("Model persistence: AVAILABLE")

    print("Feature selector persistence: AVAILABLE")

    print("Calibrator persistence: AVAILABLE")

    print("SHA-256 validation: AVAILABLE")

    print("Environment validation: AVAILABLE")

    print("Persistent test status: AVAILABLE")

    print("Final experiment logging: AVAILABLE")

    print("Local artifact locking: AVAILABLE")

    print("\nSAFETY CHECKS")

    print("-" * 70)

    print(
        "Untrusted artifact loading: "
        "DISABLED BY DEFAULT"
    )

    print(
        "Final test access: "
        "DISABLED BY DEFAULT"
    )

    print(
        "Repeated saved-model testing: "
        "BLOCKED BY STATUS"
    )

    print("\nPredictive models trained: 0")

    print("Calibration models fitted: 0")

    print("Datasets loaded: 0")

    print("Datasets modified: 0")

    print("Model artifacts created: 0")

    print(
        "\nFunctional validation is required "
        "before real experiments."
    )


if __name__ == "__main__":

    main()