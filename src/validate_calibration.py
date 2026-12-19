
"""
Comprehensive validation of the shared calibration module.

Wildfire Risk Prediction
Calibration Protocol C

Validates:
    - Protocol C data partitioning
    - Temporal boundaries
    - Probability calibration methods
    - Independent metric calculations
    - Reliability bin calculations
    - Method selection
    - Threshold optimization
    - Reproducibility
    - Input validation
    - End-to-end protocol execution
    - Dataset integrity

Only validation metadata and targets are loaded.
All probabilities are synthetic.

No predictive wildfire models are trained.
No test datasets are loaded.
No sampling is performed.
"""

import hashlib
import json
import time
import traceback

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from model_config import (
    HORIZONS,
    RANDOM_STATE,
    TARGET_COLUMN,
    MODELING_DIR,
    MODEL_READY_DIR,
    SPLIT_DATES,
    EXPECTED_CELL_COUNT,
    EXPECTED_SPLIT_ROWS,
    EXPECTED_POSITIVE_COUNTS,
    CALIBRATION_CONFIG,
    CALIBRATION_METHODS,
    CALIBRATION_N_BINS,
    CALIBRATION_PROBABILITY_EPSILON,
    CALIBRATION_TIE_TOLERANCE,
    CALIBRATION_MIN_POSITIVE_SAMPLES,
    CALIBRATION_MIN_NEGATIVE_SAMPLES,
    DEFAULT_THRESHOLD,
    get_dataset_path,
)

from calibration import (
    ProbabilityCalibrator,
    validate_method,
    validate_fit_split,
    validate_selection_split,
    validate_prediction_split,
    validate_probabilities,
    validate_binary_target,
    validate_calibration_inputs,
    validate_minimum_samples,
    validate_metadata,
    validate_complete_grid,
    validate_calibration_data,
    split_calibration_data,
    build_partition_summary,
    probability_to_logit,
    fit_calibrator,
    calibrate_probabilities,
    build_reliability_table,
    calculate_ece,
    evaluate_calibration,
    compare_calibration_methods,
    select_best_calibration_method,
    plot_reliability_diagram,
    run_calibration_protocol,
)


# ============================================================
# 1. SETTINGS
# ============================================================

OUTPUT_DIR = (
    MODELING_DIR
    / "Pipeline_Validation"
    / "Calibration_Validation"
)

TABLE_DIR = OUTPUT_DIR / "tables"

FIGURE_DIR = OUTPUT_DIR / "figures"

PERIODS = (
    "calibration",
    "gap",
    "threshold_validation",
)

RTOL = 1e-9
ATOL = 1e-10

CHECKS = []

PARTITION_REPORTS = []
METRIC_REPORTS = []
RELIABILITY_REPORTS = []
SELECTION_REPORTS = []
THRESHOLD_REPORTS = []
PARAMETER_REPORTS = []
PERFORMANCE_REPORTS = []
INTEGRITY_REPORTS = []
REPRODUCIBILITY_REPORTS = []
SYNTHETIC_REPORTS = []

CALIBRATOR_FIT_COUNT = 0

VALIDATION_FILES_LOADED = 0

COMPLETED_HORIZONS = []


# ============================================================
# 2. CHECK HELPERS
# ============================================================

def check(
    category,
    name,
    condition,
    *,
    horizon=None,
    details="",
):

    passed = bool(condition)

    CHECKS.append({
        "category": category,
        "horizon": horizon,
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": str(details),
    })

    if not passed:

        print(
            f"[FAIL] {category} | "
            f"H={horizon} | {name} | {details}"
        )

    return passed


def expect_error(
    category,
    name,
    function,
    expected_errors=(ValueError, TypeError),
    *,
    horizon=None,
):

    try:

        function()

    except expected_errors as error:

        return check(
            category,
            name,
            True,
            horizon=horizon,
            details=type(error).__name__,
        )

    except Exception as error:

        return check(
            category,
            name,
            False,
            horizon=horizon,
            details=(
                f"Unexpected exception: "
                f"{type(error).__name__}: {error}"
            ),
        )

    return check(
        category,
        name,
        False,
        horizon=horizon,
        details="Expected exception was not raised.",
    )


def check_close(
    category,
    name,
    actual,
    expected,
    *,
    horizon=None,
    rtol=RTOL,
    atol=ATOL,
):

    return check(
        category,
        name,
        np.allclose(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        ),
        horizon=horizon,
        details=(
            f"Actual={actual}; "
            f"Expected={expected}"
        ),
    )


def print_section(title):

    print("\n" + "=" * 80)

    print(title)

    print("=" * 80)


def print_category_summary(category):

    rows = [
        row
        for row in CHECKS
        if row["category"] == category
    ]

    passed = sum(
        row["status"] == "PASS"
        for row in rows
    )

    failed = len(rows) - passed

    print(
        f"{category}: "
        f"{passed}/{len(rows)} PASS | "
        f"{failed} FAIL"
    )


# ============================================================
# 3. INTEGRITY HELPERS
# ============================================================

def file_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:

                break

            digest.update(chunk)

    return digest.hexdigest()


def pandas_hash(obj):

    values = pd.util.hash_pandas_object(
        obj,
        index=True,
    ).to_numpy()

    digest = hashlib.sha256()

    digest.update(values.tobytes())

    if isinstance(obj, pd.DataFrame):

        digest.update(
            repr(list(obj.columns)).encode()
        )

        digest.update(
            repr(
                obj.dtypes.astype(str).tolist()
            ).encode()
        )

    else:

        digest.update(
            str(obj.dtype).encode()
        )

        digest.update(
            str(obj.name).encode()
        )

    return digest.hexdigest()


def snapshot_model_ready_files():

    snapshot = {}

    for horizon in HORIZONS:

        for split in (
            "train",
            "validation",
            "test",
        ):

            path = get_dataset_path(
                horizon,
                split,
            )

            if not path.is_file():

                raise FileNotFoundError(path)

            stat = path.stat()

            # Only file metadata is inspected for
            # train and test files.
            # Validation files are hashed separately.

            snapshot[str(path)] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }

    return snapshot


# ============================================================
# 4. SYNTHETIC PROBABILITIES
# ============================================================

def generate_synthetic_calibration_case(
    n_samples=12000,
    seed=RANDOM_STATE,
):

    rng = np.random.default_rng(seed)

    latent = rng.normal(
        loc=0.0,
        scale=1.2,
        size=n_samples,
    )

    true_probability = (
        1.0
        / (1.0 + np.exp(-latent))
    )

    y = rng.binomial(
        1,
        true_probability,
    ).astype(np.int8)

    # Deliberately miscalibrated probabilities.
    # Labels are generated from the latent risk,
    # not used to construct individual predictions.

    raw_probability = (
        1.0
        / (
            1.0
            + np.exp(
                -(2.5 * latent + 0.9)
            )
        )
    )

    return y, raw_probability


def generate_protocol_probabilities(
    metadata,
    seed=RANDOM_STATE,
):

    rng = np.random.default_rng(seed)

    n = len(metadata)

    # Synthetic probabilities independent of target.
    # Seasonal structure is derived from known
    # calendar information only.

    dates = pd.to_datetime(
        metadata["date"]
    )

    month = dates.dt.month.to_numpy()

    seasonal_signal = np.cos(
        2.0 * np.pi
        * (month - 9)
        / 12.0
    )

    noise = rng.normal(
        0.0,
        0.8,
        size=n,
    )

    logits = (
        -1.6
        + 0.65 * seasonal_signal
        + noise
    )

    probabilities = (
        1.0
        / (1.0 + np.exp(-logits))
    )

    return pd.Series(
        probabilities,
        index=metadata.index,
        name="y_probability",
        dtype=np.float64,
    )


# ============================================================
# 5. INDEPENDENT METRIC IMPLEMENTATIONS
# ============================================================

def manual_brier(y, p):

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    p = np.asarray(
        p,
        dtype=np.float64,
    )

    return float(
        np.mean((p - y) ** 2)
    )


def manual_log_loss(y, p):

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    p = np.asarray(
        p,
        dtype=np.float64,
    )

    epsilon = (
        CALIBRATION_PROBABILITY_EPSILON
    )

    p = np.clip(
        p,
        epsilon,
        1.0 - epsilon,
    )

    losses = (
        -y * np.log(p)
        - (1.0 - y) * np.log1p(-p)
    )

    return float(
        losses.mean()
    )


def manual_reliability(
    y,
    p,
    n_bins=CALIBRATION_N_BINS,
):

    y = np.asarray(y)

    p = np.asarray(p)

    edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    rows = []

    for i in range(n_bins):

        lower = edges[i]

        upper = edges[i + 1]

        if i == n_bins - 1:

            mask = (
                (p >= lower)
                & (p <= upper)
            )

        else:

            mask = (
                (p >= lower)
                & (p < upper)
            )

        count = int(mask.sum())

        positives = int(y[mask].sum())

        if count:

            mean_p = float(
                p[mask].mean()
            )

            observed = float(
                y[mask].mean()
            )

            error = abs(
                mean_p - observed
            )

            weighted = (
                count / len(y)
            ) * error

        else:

            mean_p = np.nan
            observed = np.nan
            error = np.nan
            weighted = 0.0

        rows.append({
            "sample_count": count,
            "positive_count": positives,
            "mean_predicted_probability": mean_p,
            "observed_positive_rate": observed,
            "absolute_calibration_error": error,
            "weighted_calibration_error": weighted,
        })

    return pd.DataFrame(rows)


def manual_f2(y, p, threshold):

    y = np.asarray(y)

    predicted = (
        np.asarray(p) >= threshold
    )

    tp = int(
        ((y == 1) & predicted).sum()
    )

    fp = int(
        ((y == 0) & predicted).sum()
    )

    fn = int(
        ((y == 1) & ~predicted).sum()
    )

    denominator = (
        5 * tp
        + 4 * fn
        + fp
    )

    if denominator == 0:

        return 0.0

    return (
        5 * tp / denominator
    )


def independent_threshold_search(y, p):

    # Independent grouped-count implementation.
    # Avoids an O(N^2) brute-force search.

    frame = pd.DataFrame({
        "probability": np.asarray(p),
        "target": np.asarray(y),
    })

    grouped = (
        frame.groupby(
            "probability",
            sort=True,
        )["target"]
        .agg(["sum", "count"])
        .sort_index(ascending=False)
    )

    grouped["tp"] = (
        grouped["sum"].cumsum()
    )

    grouped["fp"] = (
        grouped["count"]
        - grouped["sum"]
    ).cumsum()

    total_positive = int(
        frame["target"].sum()
    )

    grouped["fn"] = (
        total_positive
        - grouped["tp"]
    )

    denominator = (
        5 * grouped["tp"]
        + 4 * grouped["fn"]
        + grouped["fp"]
    )

    grouped["f2"] = np.divide(
        5 * grouped["tp"],
        denominator,
        out=np.zeros(
            len(grouped),
            dtype=float,
        ),
        where=denominator.to_numpy() != 0,
    )

    scores = {
        float(threshold): float(score)
        for threshold, score
        in grouped["f2"].items()
    }

    for threshold in (
        0.0,
        DEFAULT_THRESHOLD,
        1.0,
    ):

        scores[threshold] = manual_f2(
            y,
            p,
            threshold,
        )

    best_score = max(scores.values())

    tied_thresholds = [
        threshold
        for threshold, score
        in scores.items()
        if abs(score - best_score) <= 1e-12
    ]

    return {
        "threshold": max(tied_thresholds),
        "f2": best_score,
        "candidate_count": len(scores),
    }


# ============================================================
# 6. INVALID INPUT TESTS
# ============================================================

def test_invalid_inputs():

    category = "Invalid_Inputs"

    print_section(
        "INVALID INPUT VALIDATION"
    )

    invalid_probabilities = {
        "empty": [],
        "nan": [0.2, np.nan],
        "positive_infinity": [0.2, np.inf],
        "negative_infinity": [-np.inf, 0.2],
        "negative_probability": [-0.1, 0.5],
        "probability_above_one": [0.5, 1.1],
        "two_dimensional": [[0.2], [0.3]],
        "scalar": 0.5,
        "string_values": ["0.2", "0.5"],
        "complex_values": [0.2 + 1j],
    }

    for name, values in (
        invalid_probabilities.items()
    ):

        expect_error(
            category,
            f"Reject probability: {name}",
            lambda values=values:
                validate_probabilities(values),
        )

    invalid_targets = {
        "empty": [],
        "nan": [0, np.nan],
        "infinity": [0, np.inf],
        "invalid_class": [0, 2],
        "negative_class": [-1, 1],
        "fractional_class": [0, 0.5],
        "single_negative_class": [0, 0],
        "single_positive_class": [1, 1],
        "two_dimensional": [[0], [1]],
        "string_values": ["0", "1"],
    }

    for name, values in (
        invalid_targets.items()
    ):

        expect_error(
            category,
            f"Reject target: {name}",
            lambda values=values:
                validate_binary_target(values),
        )

    expect_error(
        category,
        "Reject unequal target/probability lengths",
        lambda: validate_calibration_inputs(
            [0, 1],
            [0.5],
        ),
    )

    expect_error(
        category,
        "Reject misaligned pandas indices",
        lambda: validate_calibration_inputs(
            pd.Series(
                [0, 1],
                index=[0, 1],
            ),
            pd.Series(
                [0.2, 0.8],
                index=[1, 0],
            ),
        ),
    )

    expect_error(
        category,
        "Reject insufficient calibration samples",
        lambda: validate_minimum_samples(
            [0, 1]
        ),
    )

    for method in (
        "unknown",
        "platt",
        None,
        123,
    ):

        expect_error(
            category,
            f"Reject unsupported method: {method}",
            lambda method=method:
                validate_method(method),
        )

    for split in (
        "train",
        "validation",
        "test",
        "gap",
        "threshold_validation",
        "cv_train",
        "cv_validation",
    ):

        expect_error(
            category,
            f"Reject calibrator fit split: {split}",
            lambda split=split:
                validate_fit_split(split),
        )

    for split in (
        "train",
        "validation",
        "calibration",
        "gap",
        "test",
        "cv_validation",
    ):

        expect_error(
            category,
            f"Reject selection split: {split}",
            lambda split=split:
                validate_selection_split(split),
        )

    for split in (
        "train",
        "gap",
        "unknown",
    ):

        expect_error(
            category,
            f"Reject prediction split: {split}",
            lambda split=split:
                validate_prediction_split(split),
        )

    for n_bins in (
        0,
        1,
        -1,
        2.5,
        True,
    ):

        expect_error(
            category,
            f"Reject invalid bin count: {n_bins}",
            lambda n_bins=n_bins:
                build_reliability_table(
                    [0, 1],
                    [0.2, 0.8],
                    n_bins=n_bins,
                ),
        )

    expect_error(
        category,
        "Reject unsupported bin strategy",
        lambda: build_reliability_table(
            [0, 1],
            [0.2, 0.8],
            strategy="quantile",
        ),
    )

    expect_error(
        category,
        "Reject prediction before fitting",
        lambda: ProbabilityCalibrator(
            method="raw"
        ).predict(
            [0.2, 0.8],
            split="test",
        ),
        expected_errors=(NotFittedError,),
    )

    expect_error(
        category,
        "Reject invalid calibrator object",
        lambda: calibrate_probabilities(
            object(),
            [0.2, 0.8],
            split="test",
        ),
    )

    print_category_summary(category)


# ============================================================
# 7. METRIC AND RELIABILITY TESTS
# ============================================================

def test_metrics():

    category = "Metric_Validation"

    print_section(
        "INDEPENDENT METRIC VALIDATION"
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    cases = {
        "perfect": (
            np.array([0, 1, 0, 1]),
            np.array([0., 1., 0., 1.]),
        ),
        "completely_wrong": (
            np.array([0, 1, 0, 1]),
            np.array([1., 0., 1., 0.]),
        ),
        "constant_half": (
            np.array([0, 1, 0, 1]),
            np.full(4, 0.5),
        ),
        "constant_low": (
            np.array([0, 1, 0, 0]),
            np.full(4, 0.1),
        ),
        "bin_boundaries": (
            np.arange(11) % 2,
            np.linspace(0, 1, 11),
        ),
        "empty_bins": (
            np.array([0, 0, 1, 1]),
            np.array([0.01, 0.02, 0.98, 0.99]),
        ),
    }

    for prevalence in (
        0.05,
        0.10,
        0.25,
        0.50,
    ):

        y = rng.binomial(
            1,
            prevalence,
            size=2000,
        )

        p = rng.uniform(
            0,
            1,
            size=2000,
        )

        cases[
            f"random_prevalence_{prevalence}"
        ] = (y, p)

    for case_name, (y, p) in cases.items():

        metrics = evaluate_calibration(
            y,
            p,
        )

        check_close(
            category,
            f"{case_name}: Brier Score",
            metrics["brier_score"],
            manual_brier(y, p),
        )

        check_close(
            category,
            f"{case_name}: Log Loss",
            metrics["log_loss"],
            manual_log_loss(y, p),
        )

        check_close(
            category,
            f"{case_name}: calibration bias",
            metrics["calibration_bias"],
            np.mean(p) - np.mean(y),
        )

        for n_bins in (
            2,
            5,
            10,
            20,
        ):

            actual = build_reliability_table(
                y,
                p,
                n_bins=n_bins,
            )

            expected = manual_reliability(
                y,
                p,
                n_bins=n_bins,
            )

            for column in expected.columns:

                check_close(
                    category,
                    (
                        f"{case_name}: "
                        f"{n_bins} bins: {column}"
                    ),
                    actual[column].to_numpy(),
                    expected[column].to_numpy(),
                )

            expected_ece = float(
                expected[
                    "weighted_calibration_error"
                ].sum()
            )

            actual_ece = calculate_ece(
                y,
                p,
                n_bins=n_bins,
            )

            check_close(
                category,
                f"{case_name}: ECE {n_bins} bins",
                actual_ece,
                expected_ece,
            )

            check(
                category,
                f"{case_name}: row conservation",
                actual["sample_count"].sum()
                == len(y),
            )

            check(
                category,
                f"{case_name}: target conservation",
                actual["positive_count"].sum()
                == int(np.sum(y)),
            )

            check_close(
                category,
                f"{case_name}: bin fractions",
                actual["sample_fraction"].sum(),
                1.0,
            )

            empty = actual.loc[
                actual["sample_count"] == 0
            ]

            check(
                category,
                f"{case_name}: empty bin means",
                empty[
                    "mean_predicted_probability"
                ].isna().all(),
            )

            check(
                category,
                f"{case_name}: empty bin weights",
                (
                    empty[
                        "weighted_calibration_error"
                    ] == 0
                ).all(),
            )

        expected_table = manual_reliability(
            y,
            p,
        )

        check_close(
            category,
            f"{case_name}: MCE",
            metrics["mce"],
            expected_table[
                "absolute_calibration_error"
            ].max(),
        )

        check_close(
            category,
            f"{case_name}: ECE metric",
            metrics["ece"],
            expected_table[
                "weighted_calibration_error"
            ].sum(),
        )

        check(
            category,
            f"{case_name}: metric bounds",
            0 <= metrics["brier_score"] <= 1
            and 0 <= metrics["ece"] <= 1
            and 0 <= metrics["mce"] <= 1
            and metrics["log_loss"] >= 0,
        )

        SYNTHETIC_REPORTS.append({
            "test_type": "metric_validation",
            "case": case_name,
            **metrics,
        })

    perfect = evaluate_calibration(
        [0, 1],
        [0, 1],
    )

    check_close(
        category,
        "Perfect Brier Score equals zero",
        perfect["brier_score"],
        0.0,
    )

    check_close(
        category,
        "Perfect ECE equals zero",
        perfect["ece"],
        0.0,
    )

    wrong = evaluate_calibration(
        [0, 1],
        [1, 0],
    )

    check_close(
        category,
        "Completely wrong Brier equals one",
        wrong["brier_score"],
        1.0,
    )

    single_class_table = (
        build_reliability_table(
            [0, 0, 0],
            [0.1, 0.2, 0.3],
        )
    )

    check(
        category,
        "Reliability supports single-class inputs",
        single_class_table[
            "sample_count"
        ].sum() == 3,
    )

    logits = probability_to_logit(
        [0, 0.5, 1]
    )

    check(
        category,
        "Boundary logits remain finite",
        np.isfinite(logits).all(),
    )

    check_close(
        category,
        "Probability 0.5 has zero logit",
        logits[1, 0],
        0.0,
    )

    print_category_summary(category)


# ============================================================
# 8. CALIBRATOR FUNCTIONAL TESTS
# ============================================================

def test_calibrators():

    global CALIBRATOR_FIT_COUNT

    category = "Calibrator_Functionality"

    print_section(
        "CALIBRATOR FUNCTIONAL VALIDATION"
    )

    y_fit, p_fit = (
        generate_synthetic_calibration_case(
            n_samples=12000,
            seed=RANDOM_STATE,
        )
    )

    y_eval, p_eval = (
        generate_synthetic_calibration_case(
            n_samples=8000,
            seed=RANDOM_STATE + 1,
        )
    )

    original_y = y_fit.copy()

    original_p = p_fit.copy()

    raw_metrics = evaluate_calibration(
        y_eval,
        p_eval,
    )

    for method in CALIBRATION_METHODS:

        start = time.perf_counter()

        calibrator = fit_calibrator(
            y_fit,
            p_fit,
            method=method,
            split="calibration",
        )

        CALIBRATOR_FIT_COUNT += int(
            method != "raw"
        )

        fit_seconds = (
            time.perf_counter() - start
        )

        prediction = calibrate_probabilities(
            calibrator,
            p_eval,
            split="threshold_validation",
        )

        check(
            category,
            f"{method}: output shape",
            prediction.shape == p_eval.shape,
        )

        check(
            category,
            f"{method}: finite predictions",
            np.isfinite(prediction).all(),
        )

        check(
            category,
            f"{method}: probability range",
            (
                (prediction >= 0)
                & (prediction <= 1)
            ).all(),
        )

        check(
            category,
            f"{method}: fitted sample count",
            calibrator.n_samples_fit_
            == len(y_fit),
        )

        check(
            category,
            f"{method}: fitted positive count",
            calibrator.positive_count_
            == int(y_fit.sum()),
        )

        check(
            category,
            f"{method}: correct fit split",
            calibrator.fit_split_
            == "calibration",
        )

        parameters = (
            calibrator.get_parameters()
        )

        check(
            category,
            f"{method}: serializable parameters",
            isinstance(
                json.dumps(
                    parameters,
                    allow_nan=False,
                ),
                str,
            ),
        )

        cloned = clone(calibrator)

        check(
            category,
            f"{method}: sklearn clone",
            cloned.method == method
            and not hasattr(
                cloned,
                "is_fitted_",
            ),
        )

        boundary = np.array([
            0.0,
            1e-15,
            0.1,
            0.5,
            0.9,
            1.0 - 1e-15,
            1.0,
        ])

        boundary_prediction = (
            calibrate_probabilities(
                calibrator,
                boundary,
                split="test",
            )
        )

        check(
            category,
            f"{method}: boundary predictions",
            np.isfinite(
                boundary_prediction
            ).all()
            and (
                (boundary_prediction >= 0)
                & (boundary_prediction <= 1)
            ).all(),
        )

        if method == "raw":

            check(
                category,
                "Raw probabilities unchanged exactly",
                np.array_equal(
                    prediction,
                    p_eval,
                ),
            )

            check(
                category,
                "Raw prediction does not share memory",
                not np.shares_memory(
                    prediction,
                    p_eval,
                ),
            )

        elif method == "sigmoid":

            coefficient = parameters[
                "coefficient"
            ]

            intercept = parameters[
                "intercept"
            ]

            logits = (
                probability_to_logit(p_eval)
                .ravel()
            )

            expected = (
                1.0
                / (
                    1.0
                    + np.exp(
                        -(
                            coefficient * logits
                            + intercept
                        )
                    )
                )
            )

            check_close(
                category,
                "Sigmoid independent prediction",
                prediction,
                expected,
            )

            check(
                category,
                "Sigmoid class weighting disabled",
                calibrator.model_.class_weight
                is None,
            )

            check(
                category,
                "Sigmoid convergence",
                calibrator.model_.n_iter_.max()
                < calibrator.model_.max_iter,
            )

        elif method == "isotonic":

            grid = np.linspace(
                0,
                1,
                10001,
            )

            grid_prediction = (
                calibrator.predict(
                    grid,
                    split="test",
                )
            )

            check(
                category,
                "Isotonic monotonicity",
                (
                    np.diff(grid_prediction)
                    >= -ATOL
                ).all(),
            )

            check(
                category,
                "Isotonic out-of-bounds clipping",
                calibrator.model_.out_of_bounds
                == "clip",
            )

            expected = np.interp(
                p_eval,
                parameters["x_thresholds"],
                parameters["y_thresholds"],
            )

            check_close(
                category,
                "Isotonic independent interpolation",
                prediction,
                expected,
            )

            check_close(
                category,
                "Isotonic lower boundary clipping",
                boundary_prediction[0],
                parameters["y_thresholds"][0],
            )

            check_close(
                category,
                "Isotonic upper boundary clipping",
                boundary_prediction[-1],
                parameters["y_thresholds"][-1],
            )

        metrics = evaluate_calibration(
            y_eval,
            prediction,
        )

        # This synthetic case was deliberately
        # constructed to be miscalibrated.
        # Improvement is expected here, not
        # guaranteed on real model predictions.

        if method != "raw":

            check(
                category,
                f"{method}: synthetic Brier improvement",
                metrics["brier_score"]
                < raw_metrics["brier_score"],
            )

        SYNTHETIC_REPORTS.append({
            "test_type": "calibrator_functionality",
            "case": method,
            "fit_seconds": fit_seconds,
            **metrics,
        })

        expect_error(
            category,
            f"{method}: reject refitting",
            lambda calibrator=calibrator:
                calibrator.fit(
                    p_fit,
                    y_fit,
                    split="calibration",
                ),
            expected_errors=(RuntimeError,),
        )

        repeat = fit_calibrator(
            y_fit,
            p_fit,
            method=method,
            split="calibration",
        )

        CALIBRATOR_FIT_COUNT += int(
            method != "raw"
        )

        repeat_prediction = (
            repeat.predict(
                p_eval,
                split="threshold_validation",
            )
        )

        reproducible = np.allclose(
            prediction,
            repeat_prediction,
            rtol=RTOL,
            atol=ATOL,
        )

        check(
            "Reproducibility",
            f"{method}: repeated synthetic fit",
            reproducible,
        )

        REPRODUCIBILITY_REPORTS.append({
            "scope": "synthetic",
            "method": method,
            "maximum_absolute_difference": float(
                np.max(
                    np.abs(
                        prediction
                        - repeat_prediction
                    )
                )
            ),
            "passed": reproducible,
        })

        print(
            f"{method:10s} | "
            f"Brier={metrics['brier_score']:.6f} | "
            f"Log Loss={metrics['log_loss']:.6f} | "
            f"ECE={metrics['ece']:.6f}"
        )

    check(
        category,
        "Original synthetic targets unchanged",
        np.array_equal(
            y_fit,
            original_y,
        ),
    )

    check(
        category,
        "Original synthetic probabilities unchanged",
        np.array_equal(
            p_fit,
            original_p,
        ),
    )

    print_category_summary(category)


# ============================================================
# 9. METHOD SELECTION TESTS
# ============================================================

def make_selection_table(
    raw,
    sigmoid,
    isotonic,
):

    rows = []

    for method, values in (
        ("raw", raw),
        ("sigmoid", sigmoid),
        ("isotonic", isotonic),
    ):

        rows.append({
            "method": method,
            "split": "threshold_validation",
            "brier_score": values[0],
            "log_loss": values[1],
        })

    return pd.DataFrame(rows)


def test_method_selection():

    category = "Method_Selection"

    print_section(
        "CALIBRATION METHOD SELECTION"
    )

    tolerance = (
        CALIBRATION_TIE_TOLERANCE
    )

    scenarios = [
        (
            "raw_wins",
            (0.10, 0.40),
            (0.12, 0.35),
            (0.13, 0.30),
            "raw",
        ),
        (
            "sigmoid_wins",
            (0.15, 0.40),
            (0.10, 0.50),
            (0.12, 0.30),
            "sigmoid",
        ),
        (
            "isotonic_wins",
            (0.15, 0.40),
            (0.12, 0.35),
            (0.10, 0.30),
            "isotonic",
        ),
        (
            "secondary_metric",
            (0.10, 0.50),
            (0.10, 0.30),
            (0.10, 0.40),
            "sigmoid",
        ),
        (
            "complete_tie",
            (0.10, 0.40),
            (0.10, 0.40),
            (0.10, 0.40),
            "raw",
        ),
        (
            "sigmoid_isotonic_tie",
            (0.15, 0.40),
            (0.10, 0.30),
            (0.10, 0.30),
            "sigmoid",
        ),
        (
            "within_tolerance",
            (0.10 + tolerance / 2, 0.40),
            (0.10, 0.40),
            (0.15, 0.30),
            "raw",
        ),
        (
            "outside_tolerance",
            (0.10 + tolerance * 10, 0.30),
            (0.10, 0.40),
            (0.15, 0.30),
            "sigmoid",
        ),
    ]

    for name, raw, sigmoid, isotonic, expected in (
        scenarios
    ):

        table = make_selection_table(
            raw,
            sigmoid,
            isotonic,
        )

        result = select_best_calibration_method(
            table,
            split="threshold_validation",
        )

        check(
            category,
            name,
            result["selected_method"] == expected,
            details=(
                f"Expected={expected}; "
                f"Actual={result['selected_method']}"
            ),
        )

        shuffled = table.sample(
            frac=1,
            random_state=RANDOM_STATE,
        )

        shuffled_result = (
            select_best_calibration_method(
                shuffled,
                split="threshold_validation",
            )
        )

        check(
            category,
            f"{name}: row order independence",
            shuffled_result["selected_method"]
            == expected,
        )

    valid = make_selection_table(
        (0.15, 0.4),
        (0.10, 0.3),
        (0.12, 0.35),
    )

    invalid_cases = {
        "missing_raw": valid.loc[
            valid["method"] != "raw"
        ],
        "duplicate_method": pd.concat(
            [valid, valid.iloc[[0]]],
            ignore_index=True,
        ),
        "missing_metric": valid.drop(
            columns=["brier_score"]
        ),
        "empty_table": valid.iloc[:0],
        "nan_metric": valid.assign(
            brier_score=np.nan
        ),
        "infinite_metric": valid.assign(
            log_loss=np.inf
        ),
        "negative_loss": valid.assign(
            log_loss=-0.1
        ),
        "invalid_brier": valid.assign(
            brier_score=1.1
        ),
        "wrong_split": valid.assign(
            split="test"
        ),
        "unknown_method": valid.assign(
            method=[
                "raw",
                "unknown",
                "isotonic",
            ]
        ),
    }

    for name, table in invalid_cases.items():

        expect_error(
            category,
            f"Reject {name}",
            lambda table=table:
                select_best_calibration_method(
                    table,
                    split="threshold_validation",
                ),
        )

    fit_rows = valid.copy()

    fit_rows["split"] = "calibration"

    fit_rows["brier_score"] = 0.0

    combined = pd.concat(
        [valid, fit_rows],
        ignore_index=True,
    )

    selected = select_best_calibration_method(
        combined,
        split="threshold_validation",
    )

    check(
        category,
        "Calibration fit metrics ignored",
        selected["selected_method"]
        == "sigmoid",
    )

    expect_error(
        category,
        "Reject test-based method selection",
        lambda: select_best_calibration_method(
            valid,
            split="test",
        ),
    )

    print_category_summary(category)


# ============================================================
# 10. LOAD VALIDATION DATA ONLY
# ============================================================

def load_validation_metadata(horizon):

    global VALIDATION_FILES_LOADED

    path = get_dataset_path(
        horizon,
        "validation",
    )

    data = pd.read_parquet(
        path,
        columns=[
            "cell_id",
            "date",
            TARGET_COLUMN,
        ],
    )

    VALIDATION_FILES_LOADED += 1

    metadata = data[
        ["cell_id", "date"]
    ].copy()

    metadata["date"] = pd.to_datetime(
        metadata["date"]
    )

    metadata["forecast_origin"] = (
        metadata["date"]
        - pd.to_timedelta(
            horizon,
            unit="D",
        )
    )

    y = data[TARGET_COLUMN].copy()

    p = generate_protocol_probabilities(
        metadata,
        seed=RANDOM_STATE + horizon,
    )

    return metadata, y, p


# ============================================================
# 11. REAL PARTITION TESTS
# ============================================================

def test_partitions(
    horizon,
    metadata,
    y,
    p,
):

    category = "Data_Partitioning"

    partitions = split_calibration_data(
        metadata,
        y,
        p,
        horizon,
        source_split="validation",
    )

    check(
        category,
        "Three protocol partitions",
        set(partitions) == set(PERIODS),
        horizon=horizon,
    )

    all_indices = []

    for split in PERIODS:

        part = partitions[split]

        config = CALIBRATION_CONFIG[split]

        start = pd.Timestamp(
            config["start"]
        )

        end = pd.Timestamp(
            config["end"]
        )

        # Independent date-based membership.

        expected_indices = np.flatnonzero(
            (
                (metadata["date"] >= start)
                & (metadata["date"] <= end)
            ).to_numpy()
        )

        check(
            category,
            f"{split}: exact positional membership",
            np.array_equal(
                part.indices,
                expected_indices,
            ),
            horizon=horizon,
        )

        check(
            category,
            f"{split}: expected rows",
            part.n_samples
            == config["expected_rows"],
            horizon=horizon,
        )

        check(
            category,
            f"{split}: expected positive count",
            part.positive_count
            == config["expected_positive"],
            horizon=horizon,
        )

        check(
            category,
            f"{split}: expected negative count",
            part.negative_count
            == config["expected_negative"],
            horizon=horizon,
        )

        check(
            category,
            f"{split}: target preservation",
            np.array_equal(
                part.y_true.to_numpy(),
                y.iloc[expected_indices].to_numpy(),
            ),
            horizon=horizon,
        )

        check(
            category,
            f"{split}: probability preservation",
            np.array_equal(
                part.y_probability.to_numpy(),
                p.iloc[expected_indices].to_numpy(),
            ),
            horizon=horizon,
        )

        check(
            category,
            f"{split}: start date",
            part.metadata["date"].min()
            == start,
            horizon=horizon,
        )

        check(
            category,
            f"{split}: end date",
            part.metadata["date"].max()
            == end,
            horizon=horizon,
        )

        check(
            category,
            f"{split}: unique target dates",
            part.metadata["date"].nunique()
            == config["expected_days"],
            horizon=horizon,
        )

        check(
            category,
            f"{split}: complete grid",
            part.metadata["cell_id"].nunique()
            == EXPECTED_CELL_COUNT,
            horizon=horizon,
        )

        check(
            category,
            f"{split}: metadata alignment",
            part.metadata.index.equals(
                part.y_true.index
            )
            and part.metadata.index.equals(
                part.y_probability.index
            ),
            horizon=horizon,
        )

        check(
            category,
            f"{split}: no duplicate keys",
            not part.metadata.duplicated(
                ["cell_id", "date"]
            ).any(),
            horizon=horizon,
        )

        all_indices.extend(
            part.indices.tolist()
        )

    check(
        category,
        "All validation rows assigned exactly once",
        np.array_equal(
            np.sort(all_indices),
            np.arange(len(metadata)),
        ),
        horizon=horizon,
    )

    check(
        category,
        "Total positive count conserved",
        sum(
            part.positive_count
            for part in partitions.values()
        ) == int(y.sum()),
        horizon=horizon,
    )

    cal = partitions["calibration"]

    gap = partitions["gap"]

    threshold = partitions[
        "threshold_validation"
    ]

    check(
        "Temporal_Leakage",
        "Training cutoff before calibration origin",
        pd.Timestamp(
            SPLIT_DATES["train"]["end"]
        ) < cal.metadata[
            "forecast_origin"
        ].min(),
        horizon=horizon,
    )

    check(
        "Temporal_Leakage",
        "Calibration cutoff before threshold origin",
        cal.metadata["date"].max()
        < threshold.metadata[
            "forecast_origin"
        ].min(),
        horizon=horizon,
    )

    first_test_origin = (
        pd.Timestamp(
            SPLIT_DATES["test"]["start"]
        )
        - pd.Timedelta(days=horizon)
    )

    check(
        "Temporal_Leakage",
        "Threshold cutoff before first test origin",
        threshold.metadata["date"].max()
        < first_test_origin,
        horizon=horizon,
    )

    check(
        "Temporal_Leakage",
        "Thirty-day calibration gap",
        gap.metadata["date"].nunique() == 30,
        horizon=horizon,
    )

    check(
        "Temporal_Leakage",
        "Calibration and threshold indices disjoint",
        len(
            np.intersect1d(
                cal.indices,
                threshold.indices,
            )
        ) == 0,
        horizon=horizon,
    )

    check(
        "Temporal_Leakage",
        "Gap excluded from calibration",
        len(
            np.intersect1d(
                gap.indices,
                cal.indices,
            )
        ) == 0,
        horizon=horizon,
    )

    check(
        "Temporal_Leakage",
        "Gap excluded from threshold selection",
        len(
            np.intersect1d(
                gap.indices,
                threshold.indices,
            )
        ) == 0,
        horizon=horizon,
    )

    summary = build_partition_summary(
        partitions
    )

    PARTITION_REPORTS.append(summary)

    return partitions


# ============================================================
# 12. METADATA REJECTION TESTS
# ============================================================

def test_metadata_rejections(
    horizon,
    metadata,
    y,
    p,
    partitions,
):

    category = "Metadata_Validation"

    invalid_metadata = {}

    missing_column = metadata.drop(
        columns=["forecast_origin"]
    )

    invalid_metadata[
        "missing_forecast_origin"
    ] = missing_column

    wrong_origin = metadata.copy()

    wrong_origin.loc[
        wrong_origin.index[0],
        "forecast_origin",
    ] += pd.Timedelta(days=1)

    invalid_metadata[
        "wrong_forecast_origin"
    ] = wrong_origin

    missing_cell = metadata.copy()

    missing_cell.loc[
        missing_cell.index[0],
        "cell_id",
    ] = None

    invalid_metadata[
        "missing_cell_id"
    ] = missing_cell

    duplicate_key = metadata.copy()

    duplicate_key.iloc[1] = (
        duplicate_key.iloc[0]
    )

    invalid_metadata[
        "duplicate_cell_date"
    ] = duplicate_key

    duplicate_index = metadata.copy()

    index = duplicate_index.index.to_numpy(
        copy=True
    )

    index[1] = index[0]

    duplicate_index.index = index

    invalid_metadata[
        "duplicate_index"
    ] = duplicate_index

    non_daily = metadata.copy()

    non_daily.loc[
        non_daily.index[0],
        "date",
    ] += pd.Timedelta(hours=1)

    invalid_metadata[
        "non_daily_date"
    ] = non_daily

    timezone_data = metadata.copy()

    timezone_data["date"] = (
        timezone_data["date"]
        .dt.tz_localize("UTC")
    )

    invalid_metadata[
        "timezone_aware"
    ] = timezone_data

    for name, invalid in (
        invalid_metadata.items()
    ):

        expect_error(
            category,
            f"Reject {name}",
            lambda invalid=invalid:
                validate_metadata(
                    invalid,
                    horizon,
                ),
            horizon=horizon,
        )

    expect_error(
        category,
        "Reject incomplete validation data",
        lambda: split_calibration_data(
            metadata.iloc[:-1],
            y.iloc[:-1],
            p.iloc[:-1],
            horizon,
            source_split="validation",
        ),
        horizon=horizon,
    )

    expect_error(
        category,
        "Reject misaligned target indices",
        lambda: split_calibration_data(
            metadata,
            y.iloc[::-1],
            p,
            horizon,
            source_split="validation",
        ),
        horizon=horizon,
    )

    expect_error(
        category,
        "Reject misaligned probability indices",
        lambda: split_calibration_data(
            metadata,
            y,
            p.iloc[::-1],
            horizon,
            source_split="validation",
        ),
        horizon=horizon,
    )

    for source_split in (
        "train",
        "test",
        "calibration",
    ):

        expect_error(
            category,
            f"Reject source split {source_split}",
            lambda source_split=source_split:
                split_calibration_data(
                    metadata,
                    y,
                    p,
                    horizon,
                    source_split=source_split,
                ),
            horizon=horizon,
        )

    cal = partitions["calibration"]

    changed_target = cal.y_true.copy()

    changed_target.iloc[0] = (
        1 - changed_target.iloc[0]
    )

    expect_error(
        category,
        "Reject incorrect positive count",
        lambda: validate_calibration_data(
            cal.metadata,
            changed_target,
            cal.y_probability,
            horizon,
            split="calibration",
        ),
        horizon=horizon,
    )

    expect_error(
        category,
        "Reject calibration data as threshold data",
        lambda: validate_calibration_data(
            cal.metadata,
            cal.y_true,
            cal.y_probability,
            horizon,
            split="threshold_validation",
        ),
        horizon=horizon,
    )

    expect_error(
        category,
        "Reject gap data as calibration data",
        lambda: validate_calibration_data(
            partitions["gap"].metadata,
            partitions["gap"].y_true,
            partitions["gap"].y_probability,
            horizon,
            split="calibration",
        ),
        horizon=horizon,
    )


# ============================================================
# 13. END-TO-END PROTOCOL VALIDATION
# ============================================================

def test_end_to_end(
    horizon,
    metadata,
    y,
    p,
):

    global CALIBRATOR_FIT_COUNT

    category = "End_to_End"

    start = time.perf_counter()

    result = run_calibration_protocol(
        metadata,
        y,
        p,
        horizon,
        source_split="validation",
        random_state=RANDOM_STATE,
    )

    elapsed = (
        time.perf_counter() - start
    )

    CALIBRATOR_FIT_COUNT += result[
        "summary"
    ]["calibration_models_fitted"]

    check(
        category,
        "Correct protocol",
        result["summary"]["protocol"] == "C",
        horizon=horizon,
    )

    check(
        category,
        "All calibration methods present",
        set(result["calibrators"])
        == set(CALIBRATION_METHODS),
        horizon=horizon,
    )

    metrics = result[
        "calibration_metrics"
    ]

    check(
        category,
        "Six calibration metric rows",
        len(metrics) == 6,
        horizon=horizon,
    )

    reliability = result[
        "reliability_table"
    ]

    check(
        category,
        "Sixty reliability rows",
        len(reliability)
        == 6 * CALIBRATION_N_BINS,
        horizon=horizon,
    )

    cal = result["partitions"][
        "calibration"
    ]

    threshold = result["partitions"][
        "threshold_validation"
    ]

    for method in CALIBRATION_METHODS:

        calibrator = result[
            "calibrators"
        ][method]

        check(
            category,
            f"{method}: correct fit sample count",
            calibrator.n_samples_fit_
            == cal.n_samples,
            horizon=horizon,
        )

        check(
            category,
            f"{method}: natural calibration prevalence",
            np.isclose(
                calibrator.training_prevalence_,
                cal.y_true.mean(),
            ),
            horizon=horizon,
        )

        for split, partition in (
            ("calibration", cal),
            (
                "threshold_validation",
                threshold,
            ),
        ):

            probability = result[
                "method_predictions"
            ][method][split]

            row = metrics.loc[
                (metrics["method"] == method)
                & (metrics["split"] == split)
            ].iloc[0]

            check_close(
                category,
                f"{method}/{split}: independent Brier",
                row["brier_score"],
                manual_brier(
                    partition.y_true,
                    probability,
                ),
                horizon=horizon,
            )

            check_close(
                category,
                f"{method}/{split}: independent Log Loss",
                row["log_loss"],
                manual_log_loss(
                    partition.y_true,
                    probability,
                ),
                horizon=horizon,
            )

            expected_reliability = (
                manual_reliability(
                    partition.y_true,
                    probability,
                )
            )

            check_close(
                category,
                f"{method}/{split}: independent ECE",
                row["ece"],
                expected_reliability[
                    "weighted_calibration_error"
                ].sum(),
                horizon=horizon,
            )

            check(
                category,
                f"{method}/{split}: correct sample count",
                len(probability)
                == partition.n_samples,
                horizon=horizon,
            )

            check(
                category,
                f"{method}/{split}: finite probabilities",
                np.isfinite(probability).all(),
                horizon=horizon,
            )

            check(
                category,
                f"{method}/{split}: valid probability range",
                (
                    (probability >= 0)
                    & (probability <= 1)
                ).all(),
                horizon=horizon,
            )

            check(
                category,
                f"{method}/{split}: correct in-sample flag",
                bool(row["is_in_sample"])
                == (
                    split == "calibration"
                    and method != "raw"
                ),
                horizon=horizon,
            )

        PARAMETER_REPORTS.append({
            "horizon": horizon,
            **calibrator.get_parameters(),
        })

    selected_method = result[
        "selected_method"
    ]

    selected_probability = result[
        "threshold_probabilities"
    ]

    selected_threshold = result[
        "selected_threshold"
    ]

    # Independent calibration method selection.

    candidates = metrics.loc[
        metrics["split"]
        == "threshold_validation"
    ]

    minimum_brier = candidates[
        "brier_score"
    ].min()

    eligible = candidates.loc[
        candidates["brier_score"]
        <= (
            minimum_brier
            + CALIBRATION_TIE_TOLERANCE
        )
    ]

    minimum_loss = eligible[
        "log_loss"
    ].min()

    eligible = eligible.loc[
        eligible["log_loss"]
        <= (
            minimum_loss
            + CALIBRATION_TIE_TOLERANCE
        )
    ]

    expected_method = next(
        method
        for method in CALIBRATION_METHODS
        if method in set(eligible["method"])
    )

    check(
        category,
        "Independent best method selection",
        selected_method == expected_method,
        horizon=horizon,
    )

    check(
        category,
        "Selected probability consistency",
        np.array_equal(
            selected_probability,
            result["method_predictions"][
                selected_method
            ]["threshold_validation"],
        ),
        horizon=horizon,
    )

    independent = (
        independent_threshold_search(
            threshold.y_true,
            selected_probability,
        )
    )

    check_close(
        "Threshold_Validation",
        "Independent optimal threshold",
        selected_threshold,
        independent["threshold"],
        horizon=horizon,
    )

    check_close(
        "Threshold_Validation",
        "Independent maximum F2",
        manual_f2(
            threshold.y_true,
            selected_probability,
            selected_threshold,
        ),
        independent["f2"],
        horizon=horizon,
    )

    comparison = result[
        "threshold_comparison"
    ]

    optimized = comparison.loc[
        comparison["threshold_strategy"]
        == "optimized"
    ].iloc[0]

    check_close(
        "Threshold_Validation",
        "Reported F2 matches independent F2",
        optimized["f2"],
        independent["f2"],
        horizon=horizon,
    )

    check(
        "Threshold_Validation",
        "Optimized F2 not below default F2",
        optimized["f2"] + ATOL
        >= manual_f2(
            threshold.y_true,
            selected_probability,
            DEFAULT_THRESHOLD,
        ),
        horizon=horizon,
    )

    check(
        "Threshold_Validation",
        "Threshold selection uses permitted split",
        result["summary"][
            "threshold_selection_split"
        ] == "threshold_validation",
        horizon=horizon,
    )

    check(
        category,
        "No sampling in protocol",
        result["summary"][
            "sampling_applied"
        ] is False,
        horizon=horizon,
    )

    check(
        category,
        "No class weighting in calibrator",
        result["summary"][
            "class_weight_applied_to_calibrator"
        ] is False,
        horizon=horizon,
    )

    check(
        category,
        "Selection results not labelled final test",
        result["summary"][
            "selection_metrics_are_final_test"
        ] is False,
        horizon=horizon,
    )

    METRIC_REPORTS.append(
        metrics.copy()
    )

    RELIABILITY_REPORTS.append(
        reliability.copy()
    )

    THRESHOLD_REPORTS.append(
        comparison.copy()
    )

    SELECTION_REPORTS.append({
        "horizon": horizon,
        **result["method_selection"],
        "selected_threshold": selected_threshold,
        "independent_maximum_f2": independent["f2"],
        "candidate_thresholds": independent[
            "candidate_count"
        ],
    })

    PERFORMANCE_REPORTS.append({
        "horizon": horizon,
        "protocol_seconds": elapsed,
        "validation_rows": len(y),
        "calibration_rows": cal.n_samples,
        "threshold_rows": threshold.n_samples,
        "calibration_models_fitted": result[
            "summary"
        ]["calibration_models_fitted"],
    })

    output_path = (
        FIGURE_DIR
        / f"horizon_{horizon}d"
        / "01_reliability_diagram.png"
    )

    plot_reliability_diagram(
        reliability,
        output_path,
        split="threshold_validation",
        title=(
            f"H{horizon}: Calibration Validation "
            "(Synthetic Probabilities)"
        ),
    )

    check(
        category,
        "Reliability figure generated",
        output_path.is_file()
        and output_path.stat().st_size > 0,
        horizon=horizon,
    )

    print(
        f"H{horizon:02d} | "
        f"Selected={selected_method} | "
        f"Threshold={selected_threshold:.6f} | "
        f"F2={independent['f2']:.6f} | "
        f"Time={elapsed:.2f}s"
    )

    return result


# ============================================================
# 14. PROTOCOL REPRODUCIBILITY
# ============================================================

def test_protocol_reproducibility(
    horizon,
    metadata,
    y,
    p,
    original,
):

    global CALIBRATOR_FIT_COUNT

    category = "Reproducibility"

    repeated = run_calibration_protocol(
        metadata,
        y,
        p,
        horizon,
        source_split="validation",
        random_state=RANDOM_STATE,
    )

    CALIBRATOR_FIT_COUNT += repeated[
        "summary"
    ]["calibration_models_fitted"]

    check(
        category,
        "Repeated protocol selects same method",
        original["selected_method"]
        == repeated["selected_method"],
        horizon=horizon,
    )

    check_close(
        category,
        "Repeated protocol selects same threshold",
        original["selected_threshold"],
        repeated["selected_threshold"],
        horizon=horizon,
    )

    for method in CALIBRATION_METHODS:

        first = original[
            "method_predictions"
        ][method]["threshold_validation"]

        second = repeated[
            "method_predictions"
        ][method]["threshold_validation"]

        difference = float(
            np.max(
                np.abs(first - second)
            )
        )

        passed = np.allclose(
            first,
            second,
            rtol=RTOL,
            atol=ATOL,
        )

        check(
            category,
            f"{method}: repeated protocol probabilities",
            passed,
            horizon=horizon,
        )

        REPRODUCIBILITY_REPORTS.append({
            "scope": "protocol",
            "horizon": horizon,
            "method": method,
            "maximum_absolute_difference": difference,
            "passed": passed,
        })

    # Change only gap probabilities.
    # Calibration and threshold results must
    # remain unaffected.

    changed_p = p.copy()

    gap_indices = original[
        "partitions"
    ]["gap"].indices

    changed_p.iloc[gap_indices] = (
        1.0 - changed_p.iloc[gap_indices]
    )

    changed = run_calibration_protocol(
        metadata,
        y,
        changed_p,
        horizon,
        source_split="validation",
        random_state=RANDOM_STATE,
    )

    CALIBRATOR_FIT_COUNT += changed[
        "summary"
    ]["calibration_models_fitted"]

    check(
        "Temporal_Leakage",
        "Gap perturbation leaves method unchanged",
        changed["selected_method"]
        == original["selected_method"],
        horizon=horizon,
    )

    check_close(
        "Temporal_Leakage",
        "Gap perturbation leaves threshold unchanged",
        changed["selected_threshold"],
        original["selected_threshold"],
        horizon=horizon,
    )

    for method in CALIBRATION_METHODS:

        check_close(
            "Temporal_Leakage",
            f"{method}: gap perturbation invariance",
            changed["method_predictions"][
                method
            ]["threshold_validation"],
            original["method_predictions"][
                method
            ]["threshold_validation"],
            horizon=horizon,
        )

    # Change threshold probabilities only.
    # Fitted calibrator parameters must not change.

    changed_threshold_p = p.copy()

    threshold_indices = original[
        "partitions"
    ]["threshold_validation"].indices

    changed_threshold_p.iloc[
        threshold_indices
    ] = (
        1.0
        - changed_threshold_p.iloc[
            threshold_indices
        ]
    )

    threshold_changed = (
        run_calibration_protocol(
            metadata,
            y,
            changed_threshold_p,
            horizon,
            source_split="validation",
            random_state=RANDOM_STATE,
        )
    )

    CALIBRATOR_FIT_COUNT += threshold_changed[
        "summary"
    ]["calibration_models_fitted"]

    for method in CALIBRATION_METHODS:

        original_parameters = original[
            "calibrators"
        ][method].get_parameters()

        changed_parameters = threshold_changed[
            "calibrators"
        ][method].get_parameters()

        check(
            "Temporal_Leakage",
            (
                f"{method}: threshold perturbation "
                "does not change fitted parameters"
            ),
            original_parameters
            == changed_parameters,
            horizon=horizon,
        )


# ============================================================
# 15. VALIDATE ALL HORIZONS
# ============================================================

def validate_all_horizons():

    print_section(
        "PROTOCOL C VALIDATION ACROSS ALL HORIZONS"
    )

    reference_keys = None

    for horizon in HORIZONS:

        print(
            f"\n{'-' * 70}"
        )

        print(
            f"HORIZON {horizon} DAYS"
        )

        print("-" * 70)

        path = get_dataset_path(
            horizon,
            "validation",
        )

        file_hash_before = file_sha256(
            path
        )

        metadata, y, p = (
            load_validation_metadata(
                horizon
            )
        )

        metadata_hash_before = (
            pandas_hash(metadata)
        )

        target_hash_before = pandas_hash(y)

        probability_hash_before = (
            pandas_hash(p)
        )

        check(
            "Data_Partitioning",
            "Original validation row count",
            len(metadata)
            == EXPECTED_SPLIT_ROWS["validation"],
            horizon=horizon,
        )

        check(
            "Data_Partitioning",
            "Original validation positive count",
            int(y.sum())
            == EXPECTED_POSITIVE_COUNTS[
                "validation"
            ],
            horizon=horizon,
        )

        current_keys = metadata[
            ["cell_id", "date"]
        ].copy()

        current_keys[TARGET_COLUMN] = (
            y.to_numpy()
        )

        current_keys = (
            current_keys.sort_values(
                ["cell_id", "date"]
            )
            .reset_index(drop=True)
        )

        if reference_keys is None:

            reference_keys = current_keys.copy()

        check(
            "Cross_Horizon_Consistency",
            "Identical validation keys and targets",
            current_keys.equals(
                reference_keys
            ),
            horizon=horizon,
        )

        partitions = test_partitions(
            horizon,
            metadata,
            y,
            p,
        )

        test_metadata_rejections(
            horizon,
            metadata,
            y,
            p,
            partitions,
        )

        result = test_end_to_end(
            horizon,
            metadata,
            y,
            p,
        )

        test_protocol_reproducibility(
            horizon,
            metadata,
            y,
            p,
            result,
        )

        metadata_unchanged = (
            pandas_hash(metadata)
            == metadata_hash_before
        )

        target_unchanged = (
            pandas_hash(y)
            == target_hash_before
        )

        probability_unchanged = (
            pandas_hash(p)
            == probability_hash_before
        )

        file_hash_after = file_sha256(
            path
        )

        file_unchanged = (
            file_hash_before
            == file_hash_after
        )

        for name, passed in (
            (
                "Metadata unchanged",
                metadata_unchanged,
            ),
            (
                "Target unchanged",
                target_unchanged,
            ),
            (
                "Synthetic probabilities unchanged",
                probability_unchanged,
            ),
            (
                "Validation parquet SHA256 unchanged",
                file_unchanged,
            ),
        ):

            check(
                "Data_Integrity",
                name,
                passed,
                horizon=horizon,
            )

        INTEGRITY_REPORTS.append({
            "horizon": horizon,
            "file": str(path),
            "sha256_before": file_hash_before,
            "sha256_after": file_hash_after,
            "file_unchanged": file_unchanged,
            "metadata_unchanged": metadata_unchanged,
            "target_unchanged": target_unchanged,
            "probability_unchanged": (
                probability_unchanged
            ),
        })

        COMPLETED_HORIZONS.append(
            horizon
        )

        horizon_checks = [
            row
            for row in CHECKS
            if row["horizon"] == horizon
        ]

        passed = sum(
            row["status"] == "PASS"
            for row in horizon_checks
        )

        print(
            f"H{horizon} checks: "
            f"{passed}/{len(horizon_checks)} PASS"
        )


# ============================================================
# 16. REPORT FIGURES
# ============================================================

def save_figure(fig, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def plot_metric_comparisons():

    if not METRIC_REPORTS:

        return

    data = pd.concat(
        METRIC_REPORTS,
        ignore_index=True,
    )

    data = data.loc[
        data["split"]
        == "threshold_validation"
    ]

    for number, metric in (
        (2, "brier_score"),
        (3, "log_loss"),
        (4, "ece"),
    ):

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        for method in CALIBRATION_METHODS:

            subset = data.loc[
                data["method"] == method
            ].sort_values("horizon")

            ax.plot(
                subset["horizon"],
                subset[metric],
                marker="o",
                linewidth=2,
                label=method.title(),
            )

        ax.set_xticks(HORIZONS)

        ax.set_xlabel(
            "Forecast horizon (days)"
        )

        ax.set_ylabel(
            metric.replace("_", " ").title()
        )

        ax.set_title(
            f"{metric.replace('_', ' ').title()} "
            "Comparison\nSynthetic Validation Probabilities"
        )

        ax.legend()

        ax.grid(alpha=0.2)

        save_figure(
            fig,
            FIGURE_DIR
            / f"{number:02d}_{metric}_comparison.png",
        )


def plot_threshold_comparison():

    if not THRESHOLD_REPORTS:

        return

    data = pd.concat(
        THRESHOLD_REPORTS,
        ignore_index=True,
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    horizons = sorted(
        data["horizon"].unique()
    )

    x = np.arange(
        len(horizons)
    )

    default_scores = []

    optimized_scores = []

    for horizon in horizons:

        subset = data.loc[
            data["horizon"] == horizon
        ]

        # Row order:
        # raw default, selected default,
        # selected optimized.

        default_scores.append(
            subset.iloc[1]["f2"]
        )

        optimized_scores.append(
            subset.iloc[2]["f2"]
        )

    ax.bar(
        x - 0.18,
        default_scores,
        width=0.36,
        label="Default threshold",
    )

    ax.bar(
        x + 0.18,
        optimized_scores,
        width=0.36,
        label="Optimized threshold",
    )

    ax.set_xticks(
        x,
        labels=[
            f"H{h}"
            for h in horizons
        ],
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel("F2 Score")

    ax.set_title(
        "Threshold Optimization Validation\n"
        "Synthetic Probabilities"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    save_figure(
        fig,
        FIGURE_DIR
        / "05_threshold_f2_comparison.png",
    )


def plot_partition_distribution():

    if not PARTITION_REPORTS:

        return

    data = pd.concat(
        PARTITION_REPORTS,
        ignore_index=True,
    )

    data = data.loc[
        data["horizon"]
        == HORIZONS[0]
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    labels = [
        "Calibration",
        "Gap",
        "Threshold validation",
    ]

    ax.bar(
        labels,
        data["negative_rows"],
        label="Negative",
    )

    ax.bar(
        labels,
        data["positive_rows"],
        bottom=data["negative_rows"],
        label="Positive",
    )

    ax.set_ylabel("Cell-day records")

    ax.set_title(
        "Protocol C Partition Distribution\n"
        "Real Validation Targets"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    save_figure(
        fig,
        FIGURE_DIR
        / "06_partition_distribution.png",
    )


def plot_check_summary():

    data = pd.DataFrame(CHECKS)

    summary = (
        data.groupby(
            ["category", "status"]
        )
        .size()
        .unstack(fill_value=0)
    )

    for column in (
        "PASS",
        "FAIL",
    ):

        if column not in summary:

            summary[column] = 0

    summary = summary.sort_values(
        "PASS"
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.barh(
        summary.index,
        summary["PASS"],
        label="PASS",
    )

    ax.barh(
        summary.index,
        summary["FAIL"],
        left=summary["PASS"],
        label="FAIL",
    )

    ax.set_xlabel(
        "Number of validation checks"
    )

    ax.set_title(
        "Calibration Module Validation Summary"
    )

    ax.legend()

    save_figure(
        fig,
        FIGURE_DIR
        / "07_validation_check_summary.png",
    )


# ============================================================
# 17. SAVE REPORTS
# ============================================================

def save_dataframe(
    data,
    filename,
):

    if isinstance(data, list):

        if not data:

            return

        if isinstance(
            data[0],
            pd.DataFrame,
        ):

            frame = pd.concat(
                data,
                ignore_index=True,
            )

        else:

            frame = pd.DataFrame(data)

    else:

        frame = data

    frame.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8",
    )


def save_reports(elapsed):

    print_section(
        "SAVING VALIDATION REPORTS"
    )

    checks = pd.DataFrame(CHECKS)

    failed = checks.loc[
        checks["status"] == "FAIL"
    ]

    category_summary = (
        checks.groupby(
            ["category", "status"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in (
        "PASS",
        "FAIL",
    ):

        if column not in category_summary:

            category_summary[column] = 0

    category_summary["total"] = (
        category_summary["PASS"]
        + category_summary["FAIL"]
    )

    save_dataframe(
        checks,
        "calibration_validation_checks.csv",
    )

    save_dataframe(
        failed,
        "failed_checks.csv",
    )

    save_dataframe(
        category_summary,
        "category_summary.csv",
    )

    save_dataframe(
        PARTITION_REPORTS,
        "partition_summary.csv",
    )

    save_dataframe(
        METRIC_REPORTS,
        "calibration_metrics.csv",
    )

    save_dataframe(
        RELIABILITY_REPORTS,
        "reliability_tables.csv",
    )

    save_dataframe(
        SELECTION_REPORTS,
        "method_selection_summary.csv",
    )

    save_dataframe(
        THRESHOLD_REPORTS,
        "threshold_comparison.csv",
    )

    save_dataframe(
        PERFORMANCE_REPORTS,
        "performance_summary.csv",
    )

    save_dataframe(
        INTEGRITY_REPORTS,
        "data_integrity_summary.csv",
    )

    save_dataframe(
        REPRODUCIBILITY_REPORTS,
        "reproducibility_summary.csv",
    )

    save_dataframe(
        SYNTHETIC_REPORTS,
        "synthetic_test_results.csv",
    )

    with (
        OUTPUT_DIR
        / "calibrator_parameters.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            PARAMETER_REPORTS,
            file,
            indent=2,
            allow_nan=False,
        )

    plot_metric_comparisons()

    plot_threshold_comparison()

    plot_partition_distribution()

    plot_check_summary()

    total = len(checks)

    passed = int(
        (checks["status"] == "PASS").sum()
    )

    failed_count = len(failed)

    summary = {
        "protocol": "C",
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": failed_count,
        "completed_horizons": COMPLETED_HORIZONS,
        "horizon_count": len(COMPLETED_HORIZONS),
        "validation_files_loaded": (
            VALIDATION_FILES_LOADED
        ),
        "probability_source": "synthetic",
        "target_source": (
            "synthetic unit tests and "
            "real validation targets"
        ),
        "predictive_models_trained": 0,
        "calibration_models_fitted": (
            CALIBRATOR_FIT_COUNT
        ),
        "sampling_applied": 0,
        "test_datasets_loaded": 0,
        "training_datasets_loaded": 0,
        "validation_files_sha256_unchanged": all(
            row["file_unchanged"]
            for row in INTEGRITY_REPORTS
        ),
        "elapsed_seconds": elapsed,
        "csv_reports": len(
            list(TABLE_DIR.glob("*.csv"))
        ),
        "png_figures": len(
            list(FIGURE_DIR.rglob("*.png"))
        ),
        "status": (
            "PASS"
            if failed_count == 0
            and len(COMPLETED_HORIZONS)
            == len(HORIZONS)
            else "FAIL"
        ),
    }

    with (
        OUTPUT_DIR
        / "validation_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            allow_nan=False,
        )

    print(
        category_summary.to_string(
            index=False
        )
    )

    return summary


# ============================================================
# 18. MAIN
# ============================================================

def main():

    start = time.perf_counter()

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print_section(
        "COMPREHENSIVE CALIBRATION VALIDATION"
    )

    print(
        "Protocol:",
        CALIBRATION_CONFIG["protocol"],
    )

    print(
        "Horizons:",
        HORIZONS,
    )

    print(
        "Methods:",
        CALIBRATION_METHODS,
    )

    print(
        "Probability source: SYNTHETIC"
    )

    print(
        "Predictive model training: DISABLED"
    )

    print(
        "Test dataset loading: DISABLED"
    )

    print(
        "Output directory:",
        OUTPUT_DIR,
    )

    initial_snapshot = (
        snapshot_model_ready_files()
    )

    stages = [
        (
            "Invalid input validation",
            test_invalid_inputs,
        ),
        (
            "Metric validation",
            test_metrics,
        ),
        (
            "Calibrator functionality",
            test_calibrators,
        ),
        (
            "Method selection",
            test_method_selection,
        ),
        (
            "All-horizon protocol validation",
            validate_all_horizons,
        ),
    ]

    for stage_name, function in stages:

        try:

            function()

        except Exception as error:

            check(
                "Execution",
                stage_name,
                False,
                details=(
                    f"{type(error).__name__}: "
                    f"{error}"
                ),
            )

            traceback.print_exc()

    final_snapshot = (
        snapshot_model_ready_files()
    )

    for path, before in (
        initial_snapshot.items()
    ):

        after = final_snapshot.get(path)

        check(
            "Data_Integrity",
            f"File size and modification time: {Path(path).parent.name}/{Path(path).name}",
            before == after,
        )

    check(
        "Execution",
        "All horizons completed",
        set(COMPLETED_HORIZONS)
        == set(HORIZONS),
    )

    check(
        "Execution",
        "Exactly five validation files loaded",
        VALIDATION_FILES_LOADED
        == len(HORIZONS),
    )

    elapsed = (
        time.perf_counter() - start
    )

    summary = save_reports(
        elapsed
    )

    print_section(
        "CALIBRATION VALIDATION SUMMARY"
    )

    print(
        f"Total checks: "
        f"{summary['total_checks']}"
    )

    print(
        f"Passed: "
        f"{summary['passed_checks']}"
    )

    print(
        f"Failed: "
        f"{summary['failed_checks']}"
    )

    print(
        f"Horizons completed: "
        f"{summary['horizon_count']}"
        f"/{len(HORIZONS)}"
    )

    print(
        f"Validation files loaded: "
        f"{VALIDATION_FILES_LOADED}"
    )

    print(
        "Probability source: SYNTHETIC"
    )

    print(
        "Predictive models trained: 0"
    )

    print(
        f"Calibration models fitted: "
        f"{CALIBRATOR_FIT_COUNT}"
    )

    print("Sampling applied: 0")

    print("Training datasets loaded: 0")

    print("Test datasets loaded: 0")

    print(
        "Validation parquet hashes unchanged:",
        summary[
            "validation_files_sha256_unchanged"
        ],
    )

    print(
        f"CSV reports: "
        f"{summary['csv_reports']}"
    )

    print(
        f"PNG figures: "
        f"{summary['png_figures']}"
    )

    print(
        f"Elapsed time: "
        f"{elapsed:.2f} seconds"
    )

    print(
        f"Elapsed time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        "\nReports saved to:",
        OUTPUT_DIR,
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "Calibration results in this validation "
        "use synthetic probabilities."
    )

    print(
        "They are not wildfire prediction "
        "performance results."
    )

    if summary["status"] != "PASS":

        print(
            "\nCALIBRATION VALIDATION FAILED"
        )

        raise SystemExit(1)

    print(
        "\nCALIBRATION VALIDATION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":

    main()
