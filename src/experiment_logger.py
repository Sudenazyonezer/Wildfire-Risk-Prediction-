
"""
Shared experiment logger for Wildfire Risk Prediction.

Responsibilities:
- Generate unique experiment IDs.
- Validate experiment records.
- Save experiment parameters and metrics as JSON.
- Maintain experiment summary CSV files.
- Save row-level predictions as Parquet.
- Prevent silent experiment overwrites.

No model training, threshold optimization or sampling.
"""

import json
import math
import os
import re
import time
from contextlib import contextmanager

from datetime import datetime, date, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from model_config import (
    RANDOM_STATE,
    HORIZONS,
    FEATURE_SETS,
    FIXED_FEATURE_COUNTS,
    FORBIDDEN_FEATURES,
    MODELING_SUBDIRECTORIES,
    DEFAULT_THRESHOLD,
    POSITIVE_CLASS,
    NEGATIVE_CLASS,
    METRICS,
    CV_FOLDS,
    SPLIT_DATES,
    SAMPLING_METHODS,
    SAMPLING_RATIOS,
    IMBALANCE_STRATEGIES,
    SCALING_METHODS,
    EXPECTED_FEATURE_COUNT,
    get_experiment_dir,
    validate_horizon,
)


# =========================================================
# 1. LOGGER SCHEMA
# =========================================================

EXPERIMENT_FIELDS = (
    "experiment_id",
    "experiment_group",
    "model_name",
    "horizon",
    "feature_set",
    "feature_count",
    "selected_features",
    "imbalance_strategy",
    "sampling_method",
    "requested_ratio",
    "actual_ratio",
    "class_counts_before",
    "class_counts_after",
    "class_weights",
    "scaler",
    "pca_variance",
    "pca_n_components",
    "hyperparameters",
    "random_state",
    "fold_id",
    "train_date_range",
    "validation_date_range",
    "threshold",
    "threshold_selection_metric",
    "threshold_selection_split",
    "fit_time_seconds",
    "inference_time_seconds",
    "metrics",
    "status",
    "error_message",
    "created_at",
)

PREDICTION_COLUMNS = (
    "experiment_id",
    "split",
    "cell_id",
    "date",
    "forecast_origin",
    "horizon",
    "y_true",
    "y_probability",
    "y_pred",
    "threshold",
    "fold_id",
    "probability_type",
)

PREDICTION_SPLITS = (
    "train",
    "validation",
    "test",
    "cv_train",
    "cv_validation",
    "calibration",
    "threshold_validation",
)

VALID_STATUSES = (
    "completed",
    "failed",
    "skipped",
)

VALID_METRIC_SPLITS = (
    "train",
    "validation",
    "test",
    "cv_train",
    "cv_validation",
    "calibration",
    "threshold_validation",
)


# =========================================================
# 2. JSON SERIALIZATION
# =========================================================

def _to_serializable(value):

    if value is None or value is pd.NA:
        return None

    if value is pd.NaT:
        return None

    if isinstance(value, np.generic):
        return _to_serializable(value.item())

    if isinstance(value, np.ndarray):
        return [
            _to_serializable(item)
            for item in value.tolist()
        ]

    if isinstance(value, dict):

        return {
            str(key): _to_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            _to_serializable(item)
            for item in value
        ]

    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, (str, int, bool)):
        return value

    raise TypeError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


# =========================================================
# 3. EXPERIMENT ID
# =========================================================

def _safe_name(value):

    value = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(value),
    )

    value = value.strip("_-")

    if not value:
        raise ValueError("Invalid experiment name.")

    return value.lower()


def _validate_experiment_id(experiment_id):

    if not isinstance(experiment_id, str):
        raise ValueError("Experiment ID must be a string.")

    if not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,200}",
        experiment_id,
    ):
        raise ValueError(
            f"Invalid experiment ID: {experiment_id}"
        )


def create_experiment_id(config):

    required = (
        "model_name",
        "horizon",
        "feature_set",
    )

    for field in required:

        if field not in config:
            raise ValueError(
                f"Missing experiment ID field: {field}"
            )

    horizon = config["horizon"]

    validate_horizon(horizon)

    model_name = _safe_name(
        config["model_name"]
    )

    feature_set = _safe_name(
        config["feature_set"]
    )

    sampling_method = _safe_name(
        config.get("sampling_method") or "none"
    )

    fold_id = config.get("fold_id")
    _validate_fold_id(fold_id)

    fold_part = (
        f"fold{fold_id}"
        if fold_id is not None
        else "final"
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%f")

    unique_suffix = uuid4().hex[:12]

    experiment_id = (
        f"{model_name}"
        f"__h{horizon:02d}"
        f"__{feature_set}"
        f"__{sampling_method}"
        f"__{fold_part}"
        f"__{timestamp}"
        f"__{unique_suffix}"
    )

    _validate_experiment_id(experiment_id)

    return experiment_id


# =========================================================
# 4. OUTPUT DIRECTORIES
# =========================================================

def _get_output_directories(experiment_group):

    if experiment_group not in MODELING_SUBDIRECTORIES:
        raise ValueError(
            f"Unknown experiment group: {experiment_group}"
        )

    root = get_experiment_dir(
        experiment_group
    )

    directories = {
        "root": root,
        "tables": root / "tables",
        "parameters": root / "parameters",
        "predictions": root / "predictions",
        "figures": root / "figures",
    }

    for path in directories.values():

        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    return directories


# =========================================================
# 5. EXPERIMENT RECORD VALIDATION
# =========================================================

def _validate_threshold(threshold):

    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("Invalid threshold type.")

    if not isinstance(
        threshold,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError("Threshold must be numeric.")

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )


def _validate_fold_id(fold_id):
    if fold_id is None:
        return
    if (
        isinstance(fold_id, (bool, np.bool_))
        or not isinstance(fold_id, (int, np.integer))
        or fold_id not in {fold["fold_id"] for fold in CV_FOLDS}
    ):
        raise ValueError("Invalid fold ID.")


def _validate_split_for_fold(split, fold_id):
    _validate_fold_id(fold_id)
    if split.startswith("cv_") != (fold_id is not None):
        raise ValueError("CV splits require fold_id; global splits must not have one.")


def _split_date_bounds(split, fold_id):
    _validate_split_for_fold(split, fold_id)
    if fold_id is not None:
        fold = next(item for item in CV_FOLDS if item["fold_id"] == fold_id)
        prefix = "train" if split == "cv_train" else "validation"
        return pd.Timestamp(fold[prefix + "_start"]), pd.Timestamp(fold[prefix + "_end"])
    period = "validation" if split in ("calibration", "threshold_validation") else split
    return pd.Timestamp(SPLIT_DATES[period]["start"]), pd.Timestamp(SPLIT_DATES[period]["end"])


def _validate_record_date_range(value, split, fold_id):
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"Invalid date range for {split}.")
    start, end = map(pd.Timestamp, value)
    lower, upper = _split_date_bounds(split, fold_id)
    if (
        pd.isna(start) or pd.isna(end)
        or start.tz is not None or end.tz is not None
        or start != start.normalize() or end != end.normalize()
        or not lower <= start <= end <= upper
    ):
        raise ValueError(f"Date range outside configured {split} period.")
    return start, end


def _validate_experiment(result):

    required = (
        "experiment_id",
        "experiment_group",
        "model_name",
        "horizon",
        "feature_set",
        "feature_count",
        "selected_features",
        "status",
    )

    for field in required:

        if result.get(field) is None:
            raise ValueError(
                f"Missing experiment field: {field}"
            )

    _validate_experiment_id(
        result["experiment_id"]
    )

    validate_horizon(
        result["horizon"]
    )

    fold_id = result.get("fold_id")
    _validate_fold_id(fold_id)
    train_split = "cv_train" if fold_id is not None else "train"
    val_split = "cv_validation" if fold_id is not None else "validation"
    train_range = _validate_record_date_range(result.get("train_date_range"), train_split, fold_id)
    val_range = _validate_record_date_range(result.get("validation_date_range"), val_split, fold_id)
    if train_range and val_range:
        if train_range[1] >= val_range[0] - pd.Timedelta(days=result["horizon"]):
            raise ValueError("Experiment date ranges violate strict forecast origin.")

    if result["experiment_group"] not in MODELING_SUBDIRECTORIES:
        raise ValueError("Invalid experiment group.")

    if not isinstance(result["model_name"], str):
        raise ValueError("Invalid model name.")

    if not result["model_name"].strip():
        raise ValueError("Empty model name.")

    if result["feature_set"] not in FEATURE_SETS:
        raise ValueError("Unknown feature set.")

    features = result["selected_features"]

    if not isinstance(features, list):
        raise ValueError(
            "selected_features must be a list."
        )

    if not all(
        isinstance(feature, str) and feature.strip()
        for feature in features
    ):
        raise ValueError("Invalid feature names.")

    if len(features) != len(set(features)):
        raise ValueError(
            "Duplicate selected features."
        )

    if set(features).intersection(FORBIDDEN_FEATURES):
        raise ValueError(
            "Forbidden model features detected."
        )

    feature_count = result["feature_count"]

    if isinstance(feature_count, bool):
        raise ValueError("Invalid feature count.")

    if not isinstance(
        feature_count,
        (int, np.integer),
    ):
        raise ValueError("Feature count must be an integer.")

    if not 0 <= feature_count <= EXPECTED_FEATURE_COUNT:
        raise ValueError("Feature count outside permitted range.")

    if feature_count != len(features):
        raise ValueError(
            "Feature count does not match selected features."
        )

    expected_count = FIXED_FEATURE_COUNTS.get(
        result["feature_set"]
    )

    if expected_count is not None:

        if feature_count != expected_count:

            # Data-dependent feature sets can have
            # different counts inside temporal CV.
            from model_config import (
                DATA_DEPENDENT_FEATURE_SETS,
            )

            fold_local_selection = (
                result.get("fold_id") is not None
                and result["feature_set"]
                in DATA_DEPENDENT_FEATURE_SETS
            )

            if not fold_local_selection:
                raise ValueError(
                    "Unexpected fixed feature count."
                )

    for field, allowed in (
        ("imbalance_strategy", IMBALANCE_STRATEGIES),
        ("sampling_method", SAMPLING_METHODS),
        ("scaler", SCALING_METHODS),
    ):
        if result.get(field) is not None and result[field] not in allowed:
            raise ValueError(f"Invalid {field}.")
    requested = result.get("requested_ratio")
    if requested is not None and (
        isinstance(requested, (bool, np.bool_)) or requested not in SAMPLING_RATIOS
    ):
        raise ValueError("Invalid requested sampling ratio.")
    actual = result.get("actual_ratio")
    if actual is not None and (
        isinstance(actual, (bool, np.bool_))
        or not isinstance(actual, (int, float, np.integer, np.floating))
        or not np.isfinite(actual) or actual < 0
    ):
        raise ValueError("Invalid actual sampling ratio.")

    if result["status"] not in VALID_STATUSES:
        raise ValueError("Invalid experiment status.")

    if result.get("threshold") is not None:

        _validate_threshold(
            result["threshold"]
        )

    if result.get("threshold_selection_split") not in (
        None,
        "validation",
        "cv_validation",
        "threshold_validation",
    ):
        raise ValueError(
            "Invalid threshold selection split."
        )

    selection_split = result.get("threshold_selection_split")
    if selection_split is not None:
        _validate_split_for_fold(selection_split, fold_id)

    for field in (
        "fit_time_seconds",
        "inference_time_seconds",
    ):

        value = result.get(field)

        if value is not None:

            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"Invalid timing value: {field}"
                )

    if result["status"] == "completed":

        if feature_count == 0:
            raise ValueError(
                "Completed experiment has no features."
            )

        if not isinstance(result.get("metrics"), dict):
            raise ValueError(
                "Completed experiment requires metrics."
            )

        if not result["metrics"]:
            raise ValueError(
                "Completed experiment has empty metrics."
            )

    if result["status"] == "failed":

        if not result.get("error_message"):
            raise ValueError(
                "Failed experiment requires an error message."
            )

    metrics = result.get("metrics")

    if metrics is not None:

        if not isinstance(metrics, dict):
            raise ValueError("Metrics must be a dictionary.")

        for split, values in metrics.items():

            if split not in VALID_METRIC_SPLITS:
                raise ValueError(
                    f"Unknown metric split: {split}"
                )

            if not isinstance(values, dict):
                raise ValueError(
                    f"Invalid metrics for {split}."
                )

            _validate_split_for_fold(split, fold_id)


# =========================================================
# 6. ATOMIC FILE WRITING
# =========================================================

def _atomic_write(path, writer, overwrite=False):

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {path}"
        )

    temporary_path = path.with_name(
        f".{path.name}.{uuid4().hex}.tmp"
    )

    try:

        writer(temporary_path)

        if overwrite:

            os.replace(
                temporary_path,
                path,
            )

        else:

            # Exclusive destination creation through
            # a hard link prevents silent overwrites.
            os.link(
                temporary_path,
                path,
            )

    finally:

        if temporary_path.exists():
            temporary_path.unlink()


# =========================================================
# 7. EXPERIMENT SUMMARY
# =========================================================

def _flatten_experiment(result):

    row = {}

    for key, value in result.items():

        if key == "metrics":
            continue

        if isinstance(value, (dict, list)):

            row[key] = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
            )

        else:

            row[key] = value

    metrics = result.get("metrics") or {}

    for split, values in metrics.items():

        for metric, value in values.items():

            column = f"{split}_{metric}"

            if isinstance(value, (dict, list)):

                value = json.dumps(
                    value,
                    ensure_ascii=False,
                    allow_nan=False,
                )

            row[column] = value

    return row


@contextmanager
def _summary_lock(path, timeout=60.0):
    """Serialize summary rebuilds on local Windows/POSIX filesystems.

    The lock file remains in place: deleting it could split writers onto
    different lock handles. OS locks are released even if a process exits.
    """
    import errno
    with path.open("a+b", buffering=0) as handle:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b"\0")
            def acquire():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            def release():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            def release():
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        deadline = time.monotonic() + timeout
        while True:
            try:
                acquire()
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Experiment summary lock timed out: {path}") from error
                time.sleep(0.05)
        try:
            yield
        finally:
            release()


def rebuild_experiment_summary(experiment_group):
    directories = _get_output_directories(experiment_group)
    with _summary_lock(directories["tables"] / ".experiment_summary.lock"):
        return _rebuild_summary_locked(experiment_group, directories)


def _rebuild_summary_locked(experiment_group, directories):
    rows = []

    parameter_files = sorted(
        directories["parameters"].glob("*.json")
    )

    for path in parameter_files:

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            result = json.load(file)

        _validate_experiment(result)

        if result["experiment_group"] != experiment_group:
            raise ValueError(
                f"Experiment group mismatch: {path}"
            )

        if path.stem != result["experiment_id"]:
            raise ValueError(
                f"Experiment filename mismatch: {path}"
            )

        rows.append(
            _flatten_experiment(result)
        )

    if rows:

        summary = pd.DataFrame(rows)

        if summary["experiment_id"].duplicated().any():
            raise ValueError(
                "Duplicate experiment IDs in summary."
            )

        summary = summary.sort_values(
            ["created_at", "experiment_id"]
        ).reset_index(drop=True)

    else:

        summary = pd.DataFrame(
            columns=EXPERIMENT_FIELDS
        )

    summary_path = (
        directories["tables"]
        / "experiment_summary.csv"
    )

    _atomic_write(
        summary_path,
        lambda path: summary.to_csv(
            path,
            index=False,
        ),
        overwrite=True,
    )

    return summary_path


# =========================================================
# 8. MAIN EXPERIMENT LOGGER
# =========================================================

def log_experiment(result):

    if not isinstance(result, dict):
        raise TypeError(
            "Experiment result must be a dictionary."
        )

    unknown_fields = set(result).difference(
        EXPERIMENT_FIELDS
    )

    if unknown_fields:
        raise ValueError(
            f"Unknown experiment fields: "
            f"{sorted(unknown_fields)}"
        )

    record = {
        field: None
        for field in EXPERIMENT_FIELDS
    }

    record.update(result)

    if record["experiment_id"] is None:

        record["experiment_id"] = (
            create_experiment_id(record)
        )

    if record["random_state"] is None:
        record["random_state"] = RANDOM_STATE

    if record["created_at"] is None:

        record["created_at"] = datetime.now(
            timezone.utc
        ).isoformat()

    if record["status"] is None:
        record["status"] = "completed"

    if record["threshold"] is None:

        if record["status"] == "completed":
            record["threshold"] = DEFAULT_THRESHOLD

    _validate_experiment(record)

    record = _to_serializable(record)

    directories = _get_output_directories(
        record["experiment_group"]
    )

    json_path = (
        directories["parameters"]
        / f"{record['experiment_id']}.json"
    )

    def write_json(path):

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                record,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False,
            )

    _atomic_write(
        json_path,
        write_json,
    )

    summary_path = rebuild_experiment_summary(
        record["experiment_group"]
    )

    return {
        "experiment_id": record["experiment_id"],
        "json_path": json_path,
        "summary_path": summary_path,
    }


# =========================================================
# 9. PREDICTION VALIDATION
# =========================================================

def _validate_prediction_inputs(
    metadata,
    y_true,
    y_probability,
    horizon,
    threshold,
):

    validate_horizon(horizon)

    _validate_threshold(threshold)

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
            f"Missing prediction metadata: {sorted(missing)}"
        )

    if metadata.empty:
        raise ValueError("Empty prediction metadata.")

    if metadata[list(required_columns)].isna().any().any():
        raise ValueError(
            "Missing prediction metadata values."
        )

    if metadata.duplicated(
        subset=["cell_id", "date"]
    ).any():
        raise ValueError(
            "Duplicate prediction cell-date pairs."
        )

    for name, values in (
        ("y_true", y_true),
        ("y_probability", y_probability),
    ):

        if isinstance(values, pd.Series):

            if not values.index.equals(metadata.index):
                raise ValueError(
                    f"{name} index does not match metadata."
                )

    targets = np.asarray(y_true)
    probabilities = np.asarray(y_probability)

    if targets.ndim != 1:
        raise ValueError("y_true must be one-dimensional.")

    if probabilities.ndim != 1:
        raise ValueError(
            "y_probability must be one-dimensional."
        )

    if not (
        len(metadata)
        == len(targets)
        == len(probabilities)
    ):
        raise ValueError(
            "Prediction input lengths do not match."
        )

    if pd.isna(targets).any():
        raise ValueError("Missing target values.")

    if not set(np.unique(targets)).issubset(
        {NEGATIVE_CLASS, POSITIVE_CLASS}
    ):
        raise ValueError("Invalid prediction targets.")

    probabilities = probabilities.astype(
        np.float64
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite probabilities detected."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    dates = pd.to_datetime(
        metadata["date"],
        errors="raise",
    ).dt.as_unit("ns")

    origins = pd.to_datetime(
        metadata["forecast_origin"],
        errors="raise",
    ).dt.as_unit("ns")

    if dates.isna().any() or origins.isna().any():
        raise ValueError("Invalid prediction dates.")
    if dates.dt.tz is not None or origins.dt.tz is not None:
        raise ValueError("Prediction dates must be timezone-naive.")
    if not dates.eq(dates.dt.normalize()).all():
        raise ValueError(
            "Prediction dates must be daily timestamps."
        )

    if not origins.eq(
        dates - pd.Timedelta(days=horizon)
    ).all():
        raise ValueError(
            "Incorrect prediction forecast origins."
        )

    return targets, probabilities, dates, origins


# =========================================================
# 10. SAVE ROW-LEVEL PREDICTIONS
# =========================================================

def save_predictions(
    experiment_id,
    experiment_group,
    split,
    metadata,
    y_true,
    y_probability,
    horizon,
    threshold=DEFAULT_THRESHOLD,
    fold_id=None,
    probability_type="raw",
):

    _validate_experiment_id(experiment_id)

    if split not in PREDICTION_SPLITS:
        raise ValueError("Invalid prediction split.")

    if probability_type not in (
        "raw",
        "calibrated",
    ):
        raise ValueError(
            "Invalid probability type."
        )

    _validate_split_for_fold(split, fold_id)

    (
        targets,
        probabilities,
        dates,
        origins,
    ) = _validate_prediction_inputs(
        metadata,
        y_true,
        y_probability,
        horizon,
        threshold,
    )

    lower, upper = _split_date_bounds(split, fold_id)
    if dates.dt.tz is not None or origins.dt.tz is not None:
        raise ValueError("Prediction dates must be timezone-naive daily timestamps.")
    if not dates.between(lower, upper).all():
        raise ValueError(f"Prediction dates outside configured {split} period.")

    # Register a completed experiment before saving its predictions.
    # Immutable JSON is the identity and threshold source of truth.
    directories = _get_output_directories(experiment_group)
    record_path = directories["parameters"] / f"{experiment_id}.json"
    if not record_path.is_file():
        raise ValueError(f"No experiment JSON found for {experiment_id}. Call log_experiment first.")
    with record_path.open("r", encoding="utf-8") as file:
        record = json.load(file)
    _validate_experiment(record)
    for key, expected in (
        ("experiment_id", experiment_id),
        ("experiment_group", experiment_group),
        ("horizon", horizon),
        ("fold_id", fold_id),
        ("threshold", float(threshold)),
        ("status", "completed"),
    ):
        if record.get(key) != expected:
            raise ValueError(f"Prediction {key} does not match experiment JSON.")
    range_field = (
        "train_date_range" if split in ("train", "cv_train")
        else "validation_date_range" if split in ("validation", "cv_validation", "calibration", "threshold_validation")
        else None
    )
    if range_field and record.get(range_field) is not None:
        start, end = map(pd.Timestamp, record[range_field])
        if not dates.between(start, end).all():
            raise ValueError(f"Prediction dates outside recorded {range_field}.")

    predictions = np.where(
        probabilities >= threshold,
        POSITIVE_CLASS,
        NEGATIVE_CLASS,
    )

    frame = pd.DataFrame({
        "experiment_id": experiment_id,
        "split": split,
        "cell_id": metadata["cell_id"].to_numpy(),
        "date": dates.to_numpy(),
        "forecast_origin": origins.to_numpy(),
        "horizon": horizon,
        "y_true": targets.astype(np.int8),
        "y_probability": probabilities,
        "y_pred": predictions.astype(np.int8),
        "threshold": float(threshold),
        "fold_id": pd.array(
            [fold_id] * len(metadata),
            dtype="Int64",
        ),
        "probability_type": probability_type,
    })

    fold_suffix = (
        f"__fold{fold_id}"
        if fold_id is not None
        else ""
    )

    probability_suffix = (
        "__calibrated"
        if probability_type == "calibrated"
        else ""
    )

    path = (
        directories["predictions"]
        / (
            f"{experiment_id}"
            f"__{split}"
            f"{fold_suffix}"
            f"{probability_suffix}.parquet"
        )
    )

    _atomic_write(
        path,
        lambda temporary_path: frame.to_parquet(
            temporary_path,
            index=False,
            engine="pyarrow",
        ),
    )

    return path


# =========================================================
# 11. SYNTHETIC SMOKE TEST
# =========================================================

def main():

    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    print("=" * 70)
    print("EXPERIMENT LOGGER SMOKE TEST")
    print("=" * 70)

    # Synthetic data only.
    # No actual model or project dataset is used.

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
            "2024-02-01",
            "2024-02-01",
        ]),
    })

    horizon = 7

    metadata["forecast_origin"] = (
        metadata["date"]
        - pd.Timedelta(days=horizon)
    )

    y_true = pd.Series([0, 1, 0, 1])

    y_probability = np.array([
        0.10,
        0.80,
        0.40,
        0.90,
    ])

    result = {
        "experiment_group": "Pipeline_Validation",
        "model_name": "synthetic_smoke_test",
        "horizon": horizon,
        "feature_set": "elevation_only",
        "feature_count": 1,
        "selected_features": ["elevation"],
        "imbalance_strategy": "none",
        "sampling_method": "none",
        "requested_ratio": None,
        "actual_ratio": 1.0,
        "class_counts_before": {
            0: 2,
            1: 2,
        },
        "class_counts_after": {
            0: 2,
            1: 2,
        },
        "scaler": "none",
        "hyperparameters": {},
        "random_state": RANDOM_STATE,
        "threshold": 0.5,
        "fit_time_seconds": 0.0,
        "inference_time_seconds": 0.0,
        "metrics": {
            "validation": {
                "average_precision": 1.0,
                "f2": 1.0,
            },
        },
        "status": "completed",
    }

    # Redirect all smoke-test outputs to a temporary
    # directory so real experiment reports stay clean.

    with TemporaryDirectory() as temporary_dir:

        root = Path(temporary_dir)

        with patch(
            __name__ + ".get_experiment_dir",
            side_effect=lambda group: root / group,
        ):

            logged = log_experiment(result)

            print("[PASS] Experiment JSON saved")

            print(
                "[PASS] Experiment summary CSV saved"
            )

            prediction_path = save_predictions(
                experiment_id=logged["experiment_id"],
                experiment_group="Pipeline_Validation",
                split="validation",
                metadata=metadata,
                y_true=y_true,
                y_probability=y_probability,
                horizon=horizon,
                threshold=0.5,
            )

            print("[PASS] Predictions Parquet saved")

            with logged["json_path"].open(
                "r",
                encoding="utf-8",
            ) as file:

                saved_result = json.load(file)

            assert (
                saved_result["experiment_id"]
                == logged["experiment_id"]
            )

            print("[PASS] JSON read-back")

            summary = pd.read_csv(
                logged["summary_path"]
            )

            assert len(summary) == 1

            assert (
                summary.loc[
                    0,
                    "validation_average_precision",
                ] == 1.0
            )

            print("[PASS] Summary CSV read-back")

            saved_predictions = pd.read_parquet(
                prediction_path
            )

            assert len(saved_predictions) == 4

            assert (
                saved_predictions["y_pred"].tolist()
                == [0, 1, 0, 1]
            )

            print("[PASS] Predictions read-back")

            duplicate_result = {
                **result,
                "experiment_id": logged["experiment_id"],
            }

            try:

                log_experiment(duplicate_result)

            except FileExistsError:

                print(
                    "[PASS] Duplicate experiment rejected"
                )

            else:

                raise AssertionError(
                    "Duplicate experiment was accepted."
                )

    print("\n" + "=" * 70)
    print("Experiment logger smoke test completed.")
    print("Models trained: 0")
    print("Sampling applied: 0")
    print("Datasets modified: 0")
    print("Temporary test files cleaned: YES")
    print("=" * 70)


if __name__ == "__main__":
    main()
