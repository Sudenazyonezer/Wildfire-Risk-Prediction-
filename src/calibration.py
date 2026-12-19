
"""
Shared probability calibration module for Wildfire Risk Prediction.

Calibration Protocol C:
    Model selection: Temporal CV (2019-2023)
    Calibration: 2024-01-31 to 2024-07-31
    Gap: 2024-08-01 to 2024-08-30
    Threshold validation: 2024-08-31 to 2024-12-31

Supported methods:
    - raw
    - sigmoid (logistic calibration on probability logits)
    - isotonic

Calibration method selection:
    1. Minimum Brier Score
    2. Minimum Log Loss
    3. Configured method priority

Threshold selection:
    Maximum F2 using threshold_optimization.py

This module does not automatically train predictive models,
read test datasets, modify datasets or perform sampling.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    average_precision_score,
    roc_auc_score,
)
from sklearn.utils.validation import check_is_fitted

from model_config import (
    CALIBRATION_CONFIG,
    CALIBRATION_METHODS,
    CALIBRATION_PRIMARY_METRIC,
    CALIBRATION_SECONDARY_METRIC,
    CALIBRATION_N_BINS,
    CALIBRATION_BIN_STRATEGY,
    CALIBRATION_MIN_POSITIVE_SAMPLES,
    CALIBRATION_MIN_NEGATIVE_SAMPLES,
    CALIBRATION_PROBABILITY_EPSILON,
    CALIBRATION_TIE_TOLERANCE,
    CALIBRATION_METHOD_PRIORITY,
    EXPECTED_CELL_COUNT,
    EXPECTED_SPLIT_ROWS,
    EXPECTED_POSITIVE_COUNTS,
    SPLIT_DATES,
    RANDOM_STATE,
    TARGET_COLUMN,
    DEFAULT_THRESHOLD,
    THRESHOLD_METRIC,
    validate_horizon,
)

from evaluation import evaluate_predictions

from threshold_optimization import optimize_threshold


# ============================================================
# 1. CONSTANTS
# ============================================================

ALLOWED_FIT_SPLITS = (
    "calibration",
)

ALLOWED_SELECTION_SPLITS = (
    "threshold_validation",
)

ALLOWED_PREDICTION_SPLITS = (
    "calibration",
    "threshold_validation",
    "test",
)

CALIBRATION_PERIODS = (
    "calibration",
    "gap",
    "threshold_validation",
)


# ============================================================
# 2. DATA STRUCTURES
# ============================================================

@dataclass
class CalibrationPartition:

    split: str

    horizon: int

    indices: np.ndarray

    metadata: pd.DataFrame

    y_true: pd.Series

    y_probability: pd.Series

    start_date: pd.Timestamp

    end_date: pd.Timestamp

    @property
    def n_samples(self):

        return len(self.y_true)

    @property
    def positive_count(self):

        return int(self.y_true.sum())

    @property
    def negative_count(self):

        return self.n_samples - self.positive_count


# ============================================================
# 3. BASIC VALIDATION
# ============================================================

def validate_method(method):

    if method not in CALIBRATION_METHODS:

        raise ValueError(
            f"Unsupported calibration method: {method}. "
            f"Allowed methods: {CALIBRATION_METHODS}"
        )


def validate_fit_split(split):

    if split not in ALLOWED_FIT_SPLITS:

        raise ValueError(
            "Calibration fitting is allowed only on "
            f"{ALLOWED_FIT_SPLITS}. Received: {split}"
        )


def validate_selection_split(split):

    if split not in ALLOWED_SELECTION_SPLITS:

        raise ValueError(
            "Calibration method selection is allowed only on "
            f"{ALLOWED_SELECTION_SPLITS}. Received: {split}"
        )


def validate_prediction_split(split):

    if split not in ALLOWED_PREDICTION_SPLITS:

        raise ValueError(
            f"Unsupported prediction split: {split}"
        )


def validate_probabilities(y_probability):

    raw = np.asarray(y_probability)

    if raw.ndim != 1:

        raise ValueError(
            "Probabilities must be a one-dimensional array."
        )

    if len(raw) == 0:

        raise ValueError(
            "Probability array cannot be empty."
        )

    if raw.dtype.kind not in "biuf":

        raise TypeError(
            "Probabilities must contain numeric values."
        )

    probabilities = raw.astype(
        np.float64,
        copy=True,
    )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Probabilities contain NaN or infinity."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Probabilities must be within [0, 1]."
        )

    return probabilities


def validate_binary_target(
    y_true,
    *,
    require_both_classes=True,
):

    raw = np.asarray(y_true)

    if raw.ndim != 1:

        raise ValueError(
            "Target must be one-dimensional."
        )

    if len(raw) == 0:

        raise ValueError(
            "Target cannot be empty."
        )

    if raw.dtype.kind not in "biuf":

        raise TypeError(
            "Target must contain numeric binary values."
        )

    if not np.isfinite(raw).all():

        raise ValueError(
            "Target contains missing or infinite values."
        )

    unique_values = set(np.unique(raw))

    if not unique_values.issubset({0, 1}):

        raise ValueError(
            "Target must contain only classes 0 and 1."
        )

    if (
        require_both_classes
        and unique_values != {0, 1}
    ):

        raise ValueError(
            "Both target classes must be present."
        )

    return raw.astype(
        np.int8,
        copy=True,
    )


def validate_calibration_inputs(
    y_true,
    y_probability,
    *,
    require_both_classes=True,
):

    if (
        isinstance(y_true, pd.Series)
        and isinstance(y_probability, pd.Series)
        and not y_true.index.equals(
            y_probability.index
        )
    ):

        raise ValueError(
            "Target and probability indices are not aligned."
        )

    y = validate_binary_target(
        y_true,
        require_both_classes=require_both_classes,
    )

    p = validate_probabilities(
        y_probability
    )

    if len(y) != len(p):

        raise ValueError(
            "Target and probability lengths differ."
        )

    return y, p


def validate_minimum_samples(y_true):

    y = validate_binary_target(y_true)

    positive = int(y.sum())

    negative = len(y) - positive

    if positive < CALIBRATION_MIN_POSITIVE_SAMPLES:

        raise ValueError(
            "Insufficient positive calibration samples: "
            f"{positive} < "
            f"{CALIBRATION_MIN_POSITIVE_SAMPLES}"
        )

    if negative < CALIBRATION_MIN_NEGATIVE_SAMPLES:

        raise ValueError(
            "Insufficient negative calibration samples: "
            f"{negative} < "
            f"{CALIBRATION_MIN_NEGATIVE_SAMPLES}"
        )

    return {
        "total_rows": len(y),
        "positive_rows": positive,
        "negative_rows": negative,
    }


# ============================================================
# 4. METADATA VALIDATION
# ============================================================

def validate_metadata(
    metadata,
    horizon,
):

    validate_horizon(horizon)

    if not isinstance(metadata, pd.DataFrame):

        raise TypeError(
            "Metadata must be a pandas DataFrame."
        )

    if metadata.empty:

        raise ValueError(
            "Metadata cannot be empty."
        )

    if not metadata.columns.is_unique:

        raise ValueError(
            "Metadata contains duplicate column names."
        )

    if not metadata.index.is_unique:

        raise ValueError(
            "Metadata index must be unique."
        )

    required = {
        "cell_id",
        "date",
        "forecast_origin",
    }

    missing = required - set(metadata.columns)

    if missing:

        raise ValueError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    result = metadata.copy()

    if result[list(required)].isna().any().any():

        raise ValueError(
            "Required metadata contains missing values."
        )

    result["date"] = pd.to_datetime(
        result["date"],
        errors="raise",
    )

    result["forecast_origin"] = pd.to_datetime(
        result["forecast_origin"],
        errors="raise",
    )

    if (
        result["date"].dt.tz is not None
        or result["forecast_origin"].dt.tz is not None
    ):

        raise ValueError(
            "Metadata dates must be timezone-naive."
        )

    if not result["date"].eq(
        result["date"].dt.normalize()
    ).all():

        raise ValueError(
            "Target dates must be normalized daily dates."
        )

    if not result["forecast_origin"].eq(
        result["forecast_origin"].dt.normalize()
    ).all():

        raise ValueError(
            "Forecast origins must be normalized daily dates."
        )

    if result.duplicated(
        ["cell_id", "date"]
    ).any():

        raise ValueError(
            "Duplicate cell-date records detected."
        )

    expected_origins = (
        result["date"]
        - pd.to_timedelta(
            horizon,
            unit="D",
        )
    )

    if not result["forecast_origin"].eq(
        expected_origins
    ).all():

        raise ValueError(
            "Forecast origins do not match target date "
            "minus horizon."
        )

    return result


def validate_complete_grid(
    metadata,
    start_date,
    end_date,
):

    start = pd.Timestamp(start_date)

    end = pd.Timestamp(end_date)

    expected_dates = pd.date_range(
        start,
        end,
        freq="D",
    )

    actual_dates = pd.DatetimeIndex(
        metadata["date"]
        .drop_duplicates()
        .sort_values()
    )

    if not actual_dates.equals(expected_dates):

        raise ValueError(
            "Incomplete or unexpected target dates."
        )

    if (
        metadata["cell_id"].nunique()
        != EXPECTED_CELL_COUNT
    ):

        raise ValueError(
            "Unexpected number of grid cells."
        )

    daily_counts = metadata.groupby(
        "date"
    ).size()

    if not (
        daily_counts == EXPECTED_CELL_COUNT
    ).all():

        raise ValueError(
            "Incomplete daily grid coverage."
        )

    cell_counts = metadata.groupby(
        "cell_id"
    )["date"].nunique()

    if not (
        cell_counts == len(expected_dates)
    ).all():

        raise ValueError(
            "Incomplete date coverage for grid cells."
        )

    expected_rows = (
        len(expected_dates)
        * EXPECTED_CELL_COUNT
    )

    if len(metadata) != expected_rows:

        raise ValueError(
            "Unexpected number of cell-day records."
        )


# ============================================================
# 5. PROTOCOL C PARTITION VALIDATION
# ============================================================

def validate_calibration_data(
    metadata,
    y_true,
    y_probability,
    horizon,
    *,
    split,
):

    if split not in CALIBRATION_PERIODS:

        raise ValueError(
            f"Unsupported calibration period: {split}"
        )

    if isinstance(y_true, pd.Series):

        if not y_true.index.equals(metadata.index):

            raise ValueError(
                "Target and metadata indices differ."
            )

    if isinstance(y_probability, pd.Series):

        if not y_probability.index.equals(
            metadata.index
        ):

            raise ValueError(
                "Probability and metadata indices differ."
            )

    y, p = validate_calibration_inputs(
        y_true,
        y_probability,
    )

    checked_metadata = validate_metadata(
        metadata,
        horizon,
    )

    if len(checked_metadata) != len(y):

        raise ValueError(
            "Metadata, target and probability lengths differ."
        )

    period = CALIBRATION_CONFIG[split]

    start = pd.Timestamp(period["start"])

    end = pd.Timestamp(period["end"])

    validate_complete_grid(
        checked_metadata,
        start,
        end,
    )

    if len(y) != period["expected_rows"]:

        raise ValueError(
            f"{split}: unexpected row count."
        )

    positive = int(y.sum())

    negative = len(y) - positive

    if positive != period["expected_positive"]:

        raise ValueError(
            f"{split}: unexpected positive count."
        )

    if negative != period["expected_negative"]:

        raise ValueError(
            f"{split}: unexpected negative count."
        )

    if split == "calibration":

        previous_end = pd.Timestamp(
            SPLIT_DATES["train"]["end"]
        )

    elif split == "threshold_validation":

        previous_end = pd.Timestamp(
            CALIBRATION_CONFIG[
                "calibration"
            ]["end"]
        )

    else:

        previous_end = None

    if previous_end is not None:

        if not (
            checked_metadata["forecast_origin"]
            > previous_end
        ).all():

            raise ValueError(
                f"{split}: strict forecast origin violated."
            )

        validate_minimum_samples(y)

    return checked_metadata, y, p


# ============================================================
# 6. VALIDATION DATA PARTITIONING
# ============================================================

def split_calibration_data(
    metadata,
    y_true,
    y_probability,
    horizon,
    *,
    source_split,
):

    if source_split != "validation":

        raise ValueError(
            "Protocol C must use the original validation split."
        )

    if isinstance(y_true, pd.Series):

        if not y_true.index.equals(metadata.index):

            raise ValueError(
                "Target and metadata indices differ."
            )

    if isinstance(y_probability, pd.Series):

        if not y_probability.index.equals(
            metadata.index
        ):

            raise ValueError(
                "Probability and metadata indices differ."
            )

    checked_metadata = validate_metadata(
        metadata,
        horizon,
    )

    y, p = validate_calibration_inputs(
        y_true,
        y_probability,
    )

    if len(checked_metadata) != len(y):

        raise ValueError(
            "Metadata, target and probability lengths differ."
        )

    if len(y) != EXPECTED_SPLIT_ROWS["validation"]:

        raise ValueError(
            "Expected the complete original validation dataset."
        )

    if (
        int(y.sum())
        != EXPECTED_POSITIVE_COUNTS["validation"]
    ):

        raise ValueError(
            "Unexpected validation positive count."
        )

    validate_complete_grid(
        checked_metadata,
        SPLIT_DATES["validation"]["start"],
        SPLIT_DATES["validation"]["end"],
    )

    membership = np.zeros(
        len(y),
        dtype=np.int8,
    )

    partitions = {}

    for split in CALIBRATION_PERIODS:

        period = CALIBRATION_CONFIG[split]

        start = pd.Timestamp(
            period["start"]
        )

        end = pd.Timestamp(
            period["end"]
        )

        mask = checked_metadata["date"].between(
            start,
            end,
        ).to_numpy()

        membership += mask.astype(np.int8)

        indices = np.flatnonzero(mask)

        part_metadata = (
            checked_metadata
            .iloc[indices]
            .reset_index(drop=True)
            .copy()
        )

        part_y = pd.Series(
            y[indices],
            name=TARGET_COLUMN,
            dtype=np.int8,
        )

        part_p = pd.Series(
            p[indices],
            name="y_probability",
            dtype=np.float64,
        )

        validate_calibration_data(
            part_metadata,
            part_y,
            part_p,
            horizon,
            split=split,
        )

        partitions[split] = CalibrationPartition(
            split=split,
            horizon=horizon,
            indices=indices.copy(),
            metadata=part_metadata,
            y_true=part_y,
            y_probability=part_p,
            start_date=start,
            end_date=end,
        )

    if not (membership == 1).all():

        raise ValueError(
            "Calibration periods overlap or leave "
            "unassigned validation records."
        )

    total_rows = sum(
        part.n_samples
        for part in partitions.values()
    )

    if total_rows != len(y):

        raise ValueError(
            "Partition row conservation failed."
        )

    total_positive = sum(
        part.positive_count
        for part in partitions.values()
    )

    if total_positive != int(y.sum()):

        raise ValueError(
            "Partition target conservation failed."
        )

    return partitions


def build_partition_summary(partitions):

    rows = []

    for split in CALIBRATION_PERIODS:

        part = partitions[split]

        rows.append({
            "horizon": part.horizon,
            "split": split,
            "start_date": part.start_date,
            "end_date": part.end_date,
            "total_rows": part.n_samples,
            "positive_rows": part.positive_count,
            "negative_rows": part.negative_count,
            "positive_rate": (
                part.positive_count
                / part.n_samples
            ),
            "first_forecast_origin": (
                part.metadata[
                    "forecast_origin"
                ].min()
            ),
            "last_forecast_origin": (
                part.metadata[
                    "forecast_origin"
                ].max()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. PROBABILITY TRANSFORMATION
# ============================================================

def probability_to_logit(y_probability):

    p = validate_probabilities(
        y_probability
    )

    epsilon = (
        CALIBRATION_PROBABILITY_EPSILON
    )

    clipped = np.clip(
        p,
        epsilon,
        1.0 - epsilon,
    )

    logits = (
        np.log(clipped)
        - np.log1p(-clipped)
    )

    return logits.reshape(-1, 1)


# ============================================================
# 8. CALIBRATOR CLASS
# ============================================================

class ProbabilityCalibrator(BaseEstimator):

    """
    Probability calibration independent of the predictive model.

    Raw:
        Identity transformation.

    Sigmoid:
        Logistic regression on clipped probability logits.

    Isotonic:
        Non-decreasing isotonic regression.
    """

    def __init__(
        self,
        method="raw",
        random_state=RANDOM_STATE,
    ):

        self.method = method

        self.random_state = random_state

    def fit(
        self,
        y_probability,
        y_true,
        *,
        split,
    ):

        validate_method(self.method)

        validate_fit_split(split)

        if getattr(self, "is_fitted_", False):

            raise RuntimeError(
                "This calibrator is already fitted. "
                "Create a new instance instead of refitting."
            )

        y, p = validate_calibration_inputs(
            y_true,
            y_probability,
        )

        sample_summary = validate_minimum_samples(
            y
        )

        model = None

        if self.method == "sigmoid":

            logits = probability_to_logit(p)

            model = LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=2000,
                random_state=self.random_state,
                class_weight=None,
            )

            model.fit(
                logits,
                y,
            )

            if (
                model.n_iter_.max()
                >= model.max_iter
            ):

                raise RuntimeError(
                    "Sigmoid calibration did not converge."
                )

        elif self.method == "isotonic":

            model = IsotonicRegression(
                y_min=0.0,
                y_max=1.0,
                increasing=True,
                out_of_bounds="clip",
            )

            model.fit(
                p,
                y,
            )

        self.model_ = model

        self.method_ = self.method

        self.fit_split_ = split

        self.n_samples_fit_ = len(y)

        self.positive_count_ = (
            sample_summary["positive_rows"]
        )

        self.negative_count_ = (
            sample_summary["negative_rows"]
        )

        self.training_prevalence_ = float(
            y.mean()
        )

        self.is_fitted_ = True

        return self

    def predict(
        self,
        y_probability,
        *,
        split,
    ):

        check_is_fitted(
            self,
            "is_fitted_",
        )

        validate_prediction_split(split)

        p = validate_probabilities(
            y_probability
        )

        if self.method_ == "raw":

            result = p.copy()

        elif self.method_ == "sigmoid":

            logits = probability_to_logit(p)

            probabilities = (
                self.model_.predict_proba(
                    logits
                )
            )

            positive_index = np.flatnonzero(
                self.model_.classes_ == 1
            )

            if len(positive_index) != 1:

                raise RuntimeError(
                    "Positive class not found."
                )

            result = probabilities[
                :,
                positive_index[0],
            ]

        elif self.method_ == "isotonic":

            result = self.model_.predict(p)

        else:

            raise RuntimeError(
                "Unknown fitted calibration method."
            )

        result = validate_probabilities(
            result
        )

        if len(result) != len(p):

            raise RuntimeError(
                "Calibrator changed prediction count."
            )

        return result

    def get_parameters(self):

        check_is_fitted(
            self,
            "is_fitted_",
        )

        parameters = {
            "method": self.method_,
            "fit_split": self.fit_split_,
            "random_state": self.random_state,
            "n_samples_fit": self.n_samples_fit_,
            "positive_count": self.positive_count_,
            "negative_count": self.negative_count_,
            "training_prevalence": (
                self.training_prevalence_
            ),
        }

        if self.method_ == "sigmoid":

            parameters.update({
                "input_transformation": "logit",
                "coefficient": float(
                    self.model_.coef_[0, 0]
                ),
                "intercept": float(
                    self.model_.intercept_[0]
                ),
                "regularization_c": float(
                    self.model_.C
                ),
                "iterations": int(
                    self.model_.n_iter_.max()
                ),
            })

        elif self.method_ == "isotonic":

            parameters.update({
                "n_thresholds": len(
                    self.model_.X_thresholds_
                ),
                "x_thresholds": (
                    self.model_.X_thresholds_
                    .tolist()
                ),
                "y_thresholds": (
                    self.model_.y_thresholds_
                    .tolist()
                ),
                "out_of_bounds": "clip",
                "increasing": True,
            })

        return parameters


# ============================================================
# 9. CALIBRATOR HELPERS
# ============================================================

def fit_calibrator(
    y_true,
    y_probability,
    method="raw",
    random_state=RANDOM_STATE,
    *,
    split,
):

    validate_fit_split(split)

    calibrator = ProbabilityCalibrator(
        method=method,
        random_state=random_state,
    )

    calibrator.fit(
        y_probability,
        y_true,
        split=split,
    )

    return calibrator


def calibrate_probabilities(
    calibrator,
    y_probability,
    *,
    split,
):

    if not isinstance(
        calibrator,
        ProbabilityCalibrator,
    ):

        raise TypeError(
            "Expected a ProbabilityCalibrator instance."
        )

    return calibrator.predict(
        y_probability,
        split=split,
    )


# ============================================================
# 10. RELIABILITY TABLE
# ============================================================

def validate_bin_configuration(
    n_bins,
    strategy,
):

    if (
        isinstance(n_bins, bool)
        or not isinstance(
            n_bins,
            (int, np.integer),
        )
        or n_bins < 2
    ):

        raise ValueError(
            "n_bins must be an integer >= 2."
        )

    if strategy != "uniform":

        raise ValueError(
            "Only uniform reliability bins are supported."
        )


def build_reliability_table(
    y_true,
    y_probability,
    n_bins=CALIBRATION_N_BINS,
    strategy=CALIBRATION_BIN_STRATEGY,
):

    validate_bin_configuration(
        n_bins,
        strategy,
    )

    y, p = validate_calibration_inputs(
        y_true,
        y_probability,
        require_both_classes=False,
    )

    edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    # Bins are [lower, upper), except the last
    # bin, which includes probability 1.0.

    bin_ids = np.searchsorted(
        edges[1:-1],
        p,
        side="right",
    )

    counts = np.bincount(
        bin_ids,
        minlength=n_bins,
    )

    probability_sums = np.bincount(
        bin_ids,
        weights=p,
        minlength=n_bins,
    )

    positive_counts = np.bincount(
        bin_ids,
        weights=y,
        minlength=n_bins,
    ).astype(np.int64)

    rows = []

    for bin_id in range(n_bins):

        count = int(counts[bin_id])

        if count:

            mean_probability = (
                probability_sums[bin_id]
                / count
            )

            observed_rate = (
                positive_counts[bin_id]
                / count
            )

            absolute_error = abs(
                mean_probability
                - observed_rate
            )

            signed_error = (
                mean_probability
                - observed_rate
            )

        else:

            mean_probability = np.nan

            observed_rate = np.nan

            absolute_error = np.nan

            signed_error = np.nan

        sample_fraction = (
            count / len(y)
        )

        weighted_error = (
            sample_fraction * absolute_error
            if count
            else 0.0
        )

        rows.append({
            "bin_id": bin_id + 1,
            "lower_bound": float(
                edges[bin_id]
            ),
            "upper_bound": float(
                edges[bin_id + 1]
            ),
            "sample_count": count,
            "positive_count": int(
                positive_counts[bin_id]
            ),
            "negative_count": int(
                count - positive_counts[bin_id]
            ),
            "sample_fraction": sample_fraction,
            "mean_predicted_probability": (
                mean_probability
            ),
            "observed_positive_rate": (
                observed_rate
            ),
            "signed_calibration_error": (
                signed_error
            ),
            "absolute_calibration_error": (
                absolute_error
            ),
            "weighted_calibration_error": (
                weighted_error
            ),
        })

    table = pd.DataFrame(rows)

    if table["sample_count"].sum() != len(y):

        raise RuntimeError(
            "Reliability bin row conservation failed."
        )

    if table["positive_count"].sum() != int(y.sum()):

        raise RuntimeError(
            "Reliability bin target conservation failed."
        )

    return table


# ============================================================
# 11. CALIBRATION METRICS
# ============================================================

def calculate_ece(
    y_true,
    y_probability,
    n_bins=CALIBRATION_N_BINS,
    strategy=CALIBRATION_BIN_STRATEGY,
):

    table = build_reliability_table(
        y_true,
        y_probability,
        n_bins=n_bins,
        strategy=strategy,
    )

    return float(
        table[
            "weighted_calibration_error"
        ].sum()
    )


def evaluate_calibration(
    y_true,
    y_probability,
    n_bins=CALIBRATION_N_BINS,
    strategy=CALIBRATION_BIN_STRATEGY,
):

    y, p = validate_calibration_inputs(
        y_true,
        y_probability,
    )

    reliability = build_reliability_table(
        y,
        p,
        n_bins=n_bins,
        strategy=strategy,
    )

    clipped = np.clip(
        p,
        CALIBRATION_PROBABILITY_EPSILON,
        1.0 - CALIBRATION_PROBABILITY_EPSILON,
    )

    brier = float(
        brier_score_loss(
            y,
            p,
        )
    )

    loss = float(
        log_loss(
            y,
            clipped,
            labels=[0, 1],
        )
    )

    ece = float(
        reliability[
            "weighted_calibration_error"
        ].sum()
    )

    nonempty_bins = reliability.loc[
        reliability["sample_count"] > 0
    ]

    mce = float(
        nonempty_bins[
            "absolute_calibration_error"
        ].max()
    )

    prevalence = float(y.mean())

    mean_probability = float(p.mean())

    return {
        "n_samples": len(y),
        "positive_count": int(y.sum()),
        "negative_count": len(y) - int(y.sum()),
        "positive_prevalence": prevalence,
        "mean_predicted_probability": mean_probability,
        "calibration_bias": (
            mean_probability - prevalence
        ),
        "brier_score": brier,
        "log_loss": loss,
        "ece": ece,
        "mce": mce,
        "average_precision": float(
            average_precision_score(y, p)
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "n_bins": n_bins,
        "nonempty_bins": len(nonempty_bins),
        "bin_strategy": strategy,
        "minimum_probability": float(p.min()),
        "maximum_probability": float(p.max()),
    }


# ============================================================
# 12. METHOD COMPARISON
# ============================================================

def compare_calibration_methods(
    calibration_partition,
    threshold_partition,
    methods=CALIBRATION_METHODS,
    random_state=RANDOM_STATE,
):

    if not isinstance(
        calibration_partition,
        CalibrationPartition,
    ):

        raise TypeError(
            "Invalid calibration partition."
        )

    if not isinstance(
        threshold_partition,
        CalibrationPartition,
    ):

        raise TypeError(
            "Invalid threshold partition."
        )

    validate_fit_split(
        calibration_partition.split
    )

    validate_selection_split(
        threshold_partition.split
    )

    if (
        calibration_partition.horizon
        != threshold_partition.horizon
    ):

        raise ValueError(
            "Calibration and threshold horizons differ."
        )

    horizon = calibration_partition.horizon

    cal_metadata, cal_y, cal_p = (
        validate_calibration_data(
            calibration_partition.metadata,
            calibration_partition.y_true,
            calibration_partition.y_probability,
            horizon,
            split="calibration",
        )
    )

    threshold_metadata, threshold_y, threshold_p = (
        validate_calibration_data(
            threshold_partition.metadata,
            threshold_partition.y_true,
            threshold_partition.y_probability,
            horizon,
            split="threshold_validation",
        )
    )

    if (
        cal_metadata["date"].max()
        >= threshold_metadata[
            "forecast_origin"
        ].min()
    ):

        raise ValueError(
            "Calibration-threshold temporal leakage."
        )

    methods = tuple(methods)

    if (
        not methods
        or len(set(methods)) != len(methods)
    ):

        raise ValueError(
            "Calibration methods must be nonempty and unique."
        )

    if "raw" not in methods:

        raise ValueError(
            "Raw baseline must be included."
        )

    for method in methods:

        validate_method(method)

    calibrators = {}

    predictions = {}

    metric_rows = []

    reliability_tables = []

    for method in methods:

        calibrator = fit_calibrator(
            cal_y,
            cal_p,
            method=method,
            random_state=random_state,
            split="calibration",
        )

        calibrated_fit = calibrate_probabilities(
            calibrator,
            cal_p,
            split="calibration",
        )

        calibrated_threshold = (
            calibrate_probabilities(
                calibrator,
                threshold_p,
                split="threshold_validation",
            )
        )

        calibrators[method] = calibrator

        predictions[method] = {
            "calibration": calibrated_fit,
            "threshold_validation": (
                calibrated_threshold
            ),
        }

        for split, y, p in (
            (
                "calibration",
                cal_y,
                calibrated_fit,
            ),
            (
                "threshold_validation",
                threshold_y,
                calibrated_threshold,
            ),
        ):

            metrics = evaluate_calibration(
                y,
                p,
            )

            metric_rows.append({
                "horizon": horizon,
                "method": method,
                "split": split,
                "is_in_sample": (
                    split == "calibration"
                    and method != "raw"
                ),
                **metrics,
            })

            reliability = build_reliability_table(
                y,
                p,
            )

            reliability.insert(
                0,
                "split",
                split,
            )

            reliability.insert(
                0,
                "method",
                method,
            )

            reliability.insert(
                0,
                "horizon",
                horizon,
            )

            reliability_tables.append(
                reliability
            )

    metrics_table = pd.DataFrame(
        metric_rows
    )

    reliability_table = pd.concat(
        reliability_tables,
        ignore_index=True,
    )

    return {
        "calibrators": calibrators,
        "predictions": predictions,
        "metrics": metrics_table,
        "reliability": reliability_table,
    }


# ============================================================
# 13. BEST METHOD SELECTION
# ============================================================

def select_best_calibration_method(
    metrics_table,
    *,
    split,
):

    validate_selection_split(split)

    if not isinstance(
        metrics_table,
        pd.DataFrame,
    ):

        raise TypeError(
            "Metrics table must be a DataFrame."
        )

    required = {
        "method",
        "split",
        CALIBRATION_PRIMARY_METRIC,
        CALIBRATION_SECONDARY_METRIC,
    }

    missing = required - set(
        metrics_table.columns
    )

    if missing:

        raise ValueError(
            f"Missing metric columns: {sorted(missing)}"
        )

    candidates = metrics_table.loc[
        metrics_table["split"] == split
    ].copy()

    if candidates.empty:

        raise ValueError(
            "No eligible calibration method results."
        )

    if candidates["method"].duplicated().any():

        raise ValueError(
            "Multiple results for the same method. "
            "Select one model and horizon first."
        )

    for method in candidates["method"]:

        validate_method(method)

    if "raw" not in set(candidates["method"]):

        raise ValueError(
            "Raw baseline is missing."
        )

    metric_columns = [
        CALIBRATION_PRIMARY_METRIC,
        CALIBRATION_SECONDARY_METRIC,
    ]

    values = candidates[
        metric_columns
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite calibration metrics."
        )

    if (values < 0).any():

        raise ValueError(
            "Calibration losses cannot be negative."
        )

    if (
        candidates[
            CALIBRATION_PRIMARY_METRIC
        ] > 1
    ).any():

        raise ValueError(
            "Brier Score cannot exceed 1."
        )

    tolerance = CALIBRATION_TIE_TOLERANCE

    best_primary = float(
        candidates[
            CALIBRATION_PRIMARY_METRIC
        ].min()
    )

    primary_ties = candidates.loc[
        np.abs(
            candidates[
                CALIBRATION_PRIMARY_METRIC
            ] - best_primary
        ) <= tolerance
    ].copy()

    best_secondary = float(
        primary_ties[
            CALIBRATION_SECONDARY_METRIC
        ].min()
    )

    secondary_ties = primary_ties.loc[
        np.abs(
            primary_ties[
                CALIBRATION_SECONDARY_METRIC
            ] - best_secondary
        ) <= tolerance
    ].copy()

    priority = {
        method: rank
        for rank, method in enumerate(
            CALIBRATION_METHOD_PRIORITY
        )
    }

    secondary_ties["priority"] = (
        secondary_ties["method"]
        .map(priority)
    )

    selected = secondary_ties.sort_values(
        ["priority", "method"]
    ).iloc[0]

    raw = candidates.loc[
        candidates["method"] == "raw"
    ].iloc[0]

    return {
        "selected_method": str(
            selected["method"]
        ),
        "selection_split": split,
        "primary_metric": (
            CALIBRATION_PRIMARY_METRIC
        ),
        "secondary_metric": (
            CALIBRATION_SECONDARY_METRIC
        ),
        "selected_brier_score": float(
            selected[
                CALIBRATION_PRIMARY_METRIC
            ]
        ),
        "selected_log_loss": float(
            selected[
                CALIBRATION_SECONDARY_METRIC
            ]
        ),
        "raw_brier_score": float(
            raw[
                CALIBRATION_PRIMARY_METRIC
            ]
        ),
        "raw_log_loss": float(
            raw[
                CALIBRATION_SECONDARY_METRIC
            ]
        ),
        "brier_score_improvement": float(
            raw[
                CALIBRATION_PRIMARY_METRIC
            ]
            - selected[
                CALIBRATION_PRIMARY_METRIC
            ]
        ),
        "log_loss_improvement": float(
            raw[
                CALIBRATION_SECONDARY_METRIC
            ]
            - selected[
                CALIBRATION_SECONDARY_METRIC
            ]
        ),
        "candidate_methods": len(candidates),
        "primary_tied_methods": len(
            primary_ties
        ),
        "secondary_tied_methods": len(
            secondary_ties
        ),
        "tie_tolerance": tolerance,
    }


# ============================================================
# 14. RELIABILITY DIAGRAM
# ============================================================

def plot_reliability_diagram(
    reliability_table,
    output_path,
    *,
    split="threshold_validation",
    title="Probability Calibration",
):

    import matplotlib.pyplot as plt

    required = {
        "method",
        "split",
        "sample_count",
        "mean_predicted_probability",
        "observed_positive_rate",
    }

    missing = required - set(
        reliability_table.columns
    )

    if missing:

        raise ValueError(
            f"Missing reliability columns: {sorted(missing)}"
        )

    data = reliability_table.loc[
        reliability_table["split"] == split
    ].copy()

    if data.empty:

        raise ValueError(
            "No reliability results for requested split."
        )

    if "horizon" in data.columns:

        if data["horizon"].nunique() != 1:

            raise ValueError(
                "Plot one horizon at a time."
            )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration",
    )

    colors = {
        "raw": "#4C78A8",
        "sigmoid": "#F58518",
        "isotonic": "#54A24B",
    }

    for method in CALIBRATION_METHODS:

        subset = data.loc[
            (data["method"] == method)
            & (data["sample_count"] > 0)
        ].sort_values(
            "mean_predicted_probability"
        )

        if subset.empty:

            continue

        ax.plot(
            subset[
                "mean_predicted_probability"
            ],
            subset[
                "observed_positive_rate"
            ],
            marker="o",
            linewidth=1.8,
            color=colors[method],
            label=method.title(),
        )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1)

    ax.set_xlabel(
        "Mean predicted probability"
    )

    ax.set_ylabel(
        "Observed positive frequency"
    )

    ax.set_title(title)

    ax.legend()

    ax.grid(alpha=0.2)

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    return output_path


# ============================================================
# 15. CALIBRATION PROTOCOL C
# ============================================================

def run_calibration_protocol(
    metadata,
    y_true,
    y_probability,
    horizon,
    *,
    source_split,
    random_state=RANDOM_STATE,
):

    """
    Execute Protocol C on predictions from a fixed model.

    Required:
        Complete original validation metadata,
        binary targets and raw positive probabilities.

    Does not access the final test dataset.

    The caller must ensure probabilities originate
    from the same fixed predictive model trained
    exclusively on the permitted training data.
    """

    partitions = split_calibration_data(
        metadata,
        y_true,
        y_probability,
        horizon,
        source_split=source_split,
    )

    calibration_partition = partitions[
        "calibration"
    ]

    threshold_partition = partitions[
        "threshold_validation"
    ]

    comparison = compare_calibration_methods(
        calibration_partition,
        threshold_partition,
        methods=CALIBRATION_METHODS,
        random_state=random_state,
    )

    selection = select_best_calibration_method(
        comparison["metrics"],
        split="threshold_validation",
    )

    selected_method = selection[
        "selected_method"
    ]

    selected_calibrator = comparison[
        "calibrators"
    ][selected_method]

    selected_probabilities = comparison[
        "predictions"
    ][selected_method][
        "threshold_validation"
    ]

    threshold_result, threshold_table = (
        optimize_threshold(
            threshold_partition.y_true,
            selected_probabilities,
            metric=THRESHOLD_METRIC,
            split="threshold_validation",
        )
    )

    selected_threshold = float(
        threshold_result["threshold"]
    )

    raw_probabilities = (
        threshold_partition.y_probability
        .to_numpy(dtype=np.float64)
    )

    raw_default_metrics = evaluate_predictions(
        threshold_partition.y_true,
        raw_probabilities,
        threshold=DEFAULT_THRESHOLD,
    )

    calibrated_default_metrics = (
        evaluate_predictions(
            threshold_partition.y_true,
            selected_probabilities,
            threshold=DEFAULT_THRESHOLD,
        )
    )

    calibrated_optimized_metrics = (
        evaluate_predictions(
            threshold_partition.y_true,
            selected_probabilities,
            threshold=selected_threshold,
        )
    )

    evaluation_rows = [
        {
            "method": "raw",
            "threshold_strategy": "default",
            **raw_default_metrics,
        },
        {
            "method": selected_method,
            "threshold_strategy": "default",
            **calibrated_default_metrics,
        },
        {
            "method": selected_method,
            "threshold_strategy": "optimized",
            **calibrated_optimized_metrics,
        },
    ]

    threshold_comparison = pd.DataFrame(
        evaluation_rows
    )

    threshold_comparison.insert(
        0,
        "split",
        "threshold_validation",
    )

    threshold_comparison.insert(
        0,
        "horizon",
        horizon,
    )

    summary = {
        "protocol": CALIBRATION_CONFIG["protocol"],
        "horizon": horizon,
        "source_split": source_split,
        "model_selection_source": (
            CALIBRATION_CONFIG[
                "model_selection_source"
            ]
        ),
        "calibration_rows": (
            calibration_partition.n_samples
        ),
        "threshold_validation_rows": (
            threshold_partition.n_samples
        ),
        "gap_rows": (
            partitions["gap"].n_samples
        ),
        "selected_method": selected_method,
        "selected_threshold": selected_threshold,
        "threshold_metric": THRESHOLD_METRIC,
        "calibration_fit_split": "calibration",
        "method_selection_split": (
            "threshold_validation"
        ),
        "threshold_selection_split": (
            "threshold_validation"
        ),
        "selection_metrics_are_final_test": False,
        "random_state": random_state,
        "sampling_applied": False,
        "class_weight_applied_to_calibrator": False,
        "predictive_models_trained": 0,
        "calibration_models_fitted": sum(
            method != "raw"
            for method in comparison["calibrators"]
        ),
        "test_datasets_loaded": 0,
        "datasets_modified": 0,
    }

    return {
        "summary": summary,
        "partition_summary": (
            build_partition_summary(
                partitions
            )
        ),
        "partitions": partitions,
        "calibrators": (
            comparison["calibrators"]
        ),
        "calibration_metrics": (
            comparison["metrics"]
        ),
        "reliability_table": (
            comparison["reliability"]
        ),
        "method_predictions": (
            comparison["predictions"]
        ),
        "method_selection": selection,
        "selected_calibrator": (
            selected_calibrator
        ),
        "selected_calibrator_parameters": (
            selected_calibrator.get_parameters()
        ),
        "selected_method": selected_method,
        "selected_threshold": selected_threshold,
        "threshold_result": threshold_result,
        "threshold_table": threshold_table,
        "threshold_comparison": (
            threshold_comparison
        ),
        "threshold_probabilities": (
            selected_probabilities.copy()
        ),
    }


# ============================================================
# 16. CONSOLE REPORT
# ============================================================

def print_calibration_report(result):

    print("=" * 80)

    print("CALIBRATION PROTOCOL REPORT")

    print("=" * 80)

    print("\nPARTITION SUMMARY")

    print(
        result[
            "partition_summary"
        ].to_string(index=False)
    )

    print("\nCALIBRATION METHOD COMPARISON")

    metrics = result[
        "calibration_metrics"
    ]

    columns = [
        "method",
        "split",
        "brier_score",
        "log_loss",
        "ece",
        "average_precision",
        "roc_auc",
    ]

    print(
        metrics[columns].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    print("\nSELECTED CALIBRATION METHOD")

    for key, value in result[
        "method_selection"
    ].items():

        print(f"{key}: {value}")

    print("\nTHRESHOLD COMPARISON")

    comparison = result[
        "threshold_comparison"
    ]

    columns = [
        "method",
        "threshold_strategy",
        "threshold",
        "precision",
        "recall",
        "f1",
        "f2",
        "brier_score",
    ]

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    print("\nPROTOCOL SUMMARY")

    for key, value in result[
        "summary"
    ].items():

        print(f"{key}: {value}")

    print(
        "\nSelection-period results are not "
        "independent final-test results."
    )


# ============================================================
# 17. MODULE ENTRY POINT
# ============================================================

if __name__ == "__main__":

    print("=" * 70)

    print("SHARED PROBABILITY CALIBRATION MODULE")

    print("=" * 70)

    print(
        "Protocol:",
        CALIBRATION_CONFIG["protocol"],
    )

    print(
        "Supported methods:",
        CALIBRATION_METHODS,
    )

    print(
        "Calibration primary metric:",
        CALIBRATION_PRIMARY_METRIC,
    )

    print(
        "Calibration secondary metric:",
        CALIBRATION_SECONDARY_METRIC,
    )

    print(
        "Reliability bins:",
        CALIBRATION_N_BINS,
    )

    print(
        "Threshold metric:",
        THRESHOLD_METRIC,
    )

    print("\nModule imported successfully.")

    print("Predictive models trained: 0")

    print("Calibration models fitted: 0")

    print("Datasets loaded: 0")

    print("Datasets modified: 0")

    print(
        "\nRun validate_calibration.py "
        "for functional validation."
    )
