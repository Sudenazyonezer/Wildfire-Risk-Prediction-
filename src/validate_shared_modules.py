
"""
Extended Shared Modules Audit
Wildfire Risk Prediction

Validates:
    model_config.py
    sampling.py
    evaluation.py
    threshold_optimization.py

No model training.
No validation/test dataset loading.
No modification of project datasets.
"""

import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import model_config as config

from sampling import (
    validate_features,
    validate_target,
    validate_training_data,
    get_class_distribution,
    get_balanced_class_weights,
    get_scale_pos_weight,
    resample_train,
    make_pipeline,
)

from evaluation import (
    evaluate_predictions,
    get_positive_class_probability,
)

from threshold_optimization import (
    build_threshold_table,
    optimize_threshold,
    compare_threshold_strategies,
)


# =========================================================
# 1. SETTINGS
# =========================================================

OUTPUT_DIR = (
    config.MODELING_DIR
    / "Pipeline_Validation"
    / "Shared_Modules_Audit"
)

RANDOM_STATE = config.RANDOM_STATE

SYNTHETIC_ROWS = 3000
REAL_SAMPLE_ROWS = 5000

TEST_HORIZON = config.PILOT_HORIZON

ATOL = 1e-10

CHECKS = []
SAMPLING_RESULTS = []
THRESHOLD_RESULTS = []
PERFORMANCE_RESULTS = []

START_TIME = time.perf_counter()


# =========================================================
# 2. REPORTING HELPERS
# =========================================================

def check(category, name, condition, details=""):

    passed = bool(condition)

    CHECKS.append({
        "category": category,
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": str(details),
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {category} | {name}")

    if not passed and details:
        print(f"       Details: {details}")

    return passed


def expect_error(category, name, function):

    try:
        function()

    except (ValueError, TypeError) as error:

        check(
            category,
            name,
            True,
            str(error),
        )

    except Exception as error:

        check(
            category,
            name,
            False,
            f"Unexpected exception: {error}",
        )

    else:

        check(
            category,
            name,
            False,
            "Expected exception was not raised.",
        )


def run_section(name, function):

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    try:
        function()

    except Exception as error:

        check(
            name,
            "Section completed",
            False,
            traceback.format_exc(),
        )

        print(f"Section error: {error}")


def dataframe_memory_mib(X):

    return float(
        X.memory_usage(
            index=True,
            deep=True,
        ).sum()
        / (1024 ** 2)
    )


# =========================================================
# 3. SYNTHETIC DATA
# =========================================================

def create_synthetic_data():

    X_array, y_array = make_classification(
        n_samples=SYNTHETIC_ROWS,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        weights=[0.90, 0.10],
        class_sep=0.8,
        random_state=RANDOM_STATE,
    )

    X = pd.DataFrame(
        X_array.astype(np.float32),
        columns=[
            f"feature_{i}"
            for i in range(X_array.shape[1])
        ],
    )

    y = pd.Series(
        y_array.astype(np.int8),
        name=config.TARGET_COLUMN,
    )

    return X, y


# =========================================================
# 4. CONFIGURATION AUDIT
# =========================================================

def audit_configuration():

    category = "Configuration"

    check(
        category,
        "Random state equals 42",
        config.RANDOM_STATE == 42,
    )

    check(
        category,
        "All five horizons configured",
        tuple(config.HORIZONS)
        == (1, 3, 7, 14, 30),
    )

    check(
        category,
        "Pilot horizon is valid",
        config.PILOT_HORIZON in config.HORIZONS,
    )

    check(
        category,
        "All rolling windows configured",
        tuple(config.ROLLING_WINDOWS)
        == (3, 7, 14, 30),
    )

    check(
        category,
        "Binary classes configured correctly",
        config.NEGATIVE_CLASS == 0
        and config.POSITIVE_CLASS == 1,
    )

    check(
        category,
        "Target excluded from features",
        config.TARGET_COLUMN
        in config.FORBIDDEN_FEATURES,
    )

    check(
        category,
        "All metadata excluded from features",
        set(config.METADATA_COLUMNS).issubset(
            config.FORBIDDEN_FEATURES
        ),
    )

    check(
        category,
        "Direct leakage variables excluded",
        {"fire_count", "frp_max"}.issubset(
            config.FORBIDDEN_FEATURES
        ),
    )

    check(
        category,
        "Primary metric is average precision",
        config.PRIMARY_METRIC
        == "average_precision",
    )

    check(
        category,
        "Threshold selection uses F2",
        config.THRESHOLD_METRIC == "f2"
        and config.F_BETA == 2,
    )

    check(
        category,
        "Default sampling ratio is supported",
        config.DEFAULT_SAMPLING_RATIO
        in config.SAMPLING_RATIOS,
    )

    check(
        category,
        "Synthetic sampling exclusions correct",
        set(config.SYNTHETIC_EXCLUDED_FEATURES)
        == set(
            config.CALENDAR_FEATURES
            + config.STATIC_FEATURES
        ),
    )

    check(
        category,
        "Expected feature schema consistent",
        config.EXPECTED_TOTAL_COLUMNS
        == (
            config.EXPECTED_FEATURE_COUNT
            + len(config.METADATA_COLUMNS)
            + 1
        ),
    )

    check(
        category,
        "Strict forecast origin enabled",
        config.STRICT_FORECAST_ORIGIN is True,
    )

    for horizon in config.HORIZONS:

        for split in config.SPLITS:

            path = config.get_dataset_path(
                horizon,
                split,
            )

            # Existence check only.
            # Validation and test contents are not loaded.

            check(
                category,
                f"H{horizon} {split} path exists",
                Path(path).is_file(),
                path,
            )


# =========================================================
# 5. SAMPLING AND REPRODUCIBILITY
# =========================================================

def audit_sampling():

    X, y = create_synthetic_data()

    X_original = X.copy(deep=True)
    y_original = y.copy(deep=True)

    before = get_class_distribution(y)

    for method in config.SAMPLING_METHODS:

        ratios = (
            (config.DEFAULT_SAMPLING_RATIO,)
            if method == "none"
            else config.SAMPLING_RATIOS
        )

        for ratio in ratios:

            category = "Sampling"

            label = f"{method}_{ratio}"

            start = time.perf_counter()

            X1, y1, report1 = resample_train(
                X,
                y,
                method=method,
                ratio=ratio,
                random_state=RANDOM_STATE,
                split="train",
            )

            elapsed = time.perf_counter() - start

            X2, y2, report2 = resample_train(
                X,
                y,
                method=method,
                ratio=ratio,
                random_state=RANDOM_STATE,
                split="train",
            )

            after = get_class_distribution(y1)

            check(
                category,
                f"{label}: reproducible features",
                X1.equals(X2),
            )

            check(
                category,
                f"{label}: reproducible target",
                y1.equals(y2),
            )

            check(
                category,
                f"{label}: reproducible report",
                report1 == report2,
            )

            check(
                category,
                f"{label}: feature order preserved",
                list(X1.columns) == list(X.columns),
            )

            check(
                category,
                f"{label}: numeric features preserved",
                all(
                    pd.api.types.is_numeric_dtype(dtype)
                    for dtype in X1.dtypes
                ),
            )

            check(
                category,
                f"{label}: finite values",
                np.isfinite(X1.to_numpy()).all(),
            )

            check(
                category,
                f"{label}: target alignment",
                len(X1) == len(y1)
                and X1.index.equals(y1.index),
            )

            check(
                category,
                f"{label}: report row counts correct",
                report1["rows_before"] == len(X)
                and report1["rows_after"] == len(X1),
            )

            check(
                category,
                f"{label}: report class counts correct",
                report1["positive_after"]
                == int((y1 == 1).sum())
                and report1["negative_after"]
                == int((y1 == 0).sum()),
            )

            check(
                category,
                f"{label}: actual ratio correct",
                np.isclose(
                    report1["actual_ratio"],
                    after["positive_negative_ratio"],
                    atol=ATOL,
                    rtol=0,
                ),
            )

            if method == "none":

                check(
                    category,
                    f"{label}: unchanged distribution",
                    before == after,
                )

                check(
                    category,
                    f"{label}: unchanged feature values",
                    X1.equals(X),
                )

            elif method == "rus":

                expected_negative = int(
                    np.floor(
                        before["positive_count"] / ratio
                    )
                )

                check(
                    category,
                    f"{label}: expected negative count",
                    after["negative_count"]
                    == expected_negative,
                )

                check(
                    category,
                    f"{label}: positive count preserved",
                    after["positive_count"]
                    == before["positive_count"],
                )

            else:

                check(
                    category,
                    f"{label}: negative count preserved",
                    after["negative_count"]
                    == before["negative_count"],
                )

                check(
                    category,
                    f"{label}: positive count increased",
                    after["positive_count"]
                    > before["positive_count"],
                )

                if method != "adasyn":

                    expected_positive = int(
                        np.ceil(
                            before["negative_count"]
                            * ratio
                        )
                    )

                    check(
                        category,
                        f"{label}: expected positive count",
                        after["positive_count"]
                        == expected_positive,
                    )

            if method in ("ros", "rus"):

                original_hashes = set(
                    pd.util.hash_pandas_object(
                        X,
                        index=False,
                    )
                )

                resampled_hashes = set(
                    pd.util.hash_pandas_object(
                        X1,
                        index=False,
                    )
                )

                check(
                    category,
                    f"{label}: no synthetic feature rows",
                    resampled_hashes.issubset(
                        original_hashes
                    ),
                )

            check(
                category,
                f"{label}: original X unchanged",
                X.equals(X_original),
            )

            check(
                category,
                f"{label}: original y unchanged",
                y.equals(y_original),
            )

            SAMPLING_RESULTS.append({
                "dataset": "synthetic",
                **report1,
                "elapsed_seconds": elapsed,
            })

            PERFORMANCE_RESULTS.append({
                "dataset": "synthetic",
                "method": method,
                "ratio": ratio,
                "rows_before": len(X),
                "rows_after": len(X1),
                "features": X.shape[1],
                "elapsed_seconds": elapsed,
                "input_dataframe_mib":
                    dataframe_memory_mib(X),
                "output_dataframe_mib":
                    dataframe_memory_mib(X1),
            })


# =========================================================
# 6. LEAKAGE AND INVALID INPUT PROTECTION
# =========================================================

def audit_leakage_protection():

    category = "Leakage_Protection"

    X, y = create_synthetic_data()

    for split in (
        "validation",
        "cv_validation",
        "threshold_validation",
        "test",
    ):

        expect_error(
            category,
            f"Sampling rejects {split}",
            lambda s=split: resample_train(
                X,
                y,
                method="ros",
                split=s,
            ),
        )

    for feature in config.FORBIDDEN_FEATURES:

        X_invalid = X.assign(**{feature: 1})

        expect_error(
            category,
            f"Forbidden feature rejected: {feature}",
            lambda data=X_invalid: validate_features(
                data,
                "none",
            ),
        )

    for method in config.SYNTHETIC_SAMPLING_METHODS:

        for feature in config.SYNTHETIC_EXCLUDED_FEATURES:

            X_invalid = X.assign(**{feature: 1})

            expect_error(
                category,
                f"{method} rejects {feature}",
                lambda data=X_invalid, m=method:
                    validate_features(data, m),
            )

    y_misaligned = y.copy()
    y_misaligned.index = y_misaligned.index + 1

    expect_error(
        category,
        "Misaligned X and y indexes rejected",
        lambda: validate_training_data(
            X,
            y_misaligned,
            "ros",
            "train",
        ),
    )

    expect_error(
        category,
        "Single-class target rejected",
        lambda: validate_target(
            np.zeros(len(y))
        ),
    )

    expect_error(
        category,
        "Non-binary target rejected",
        lambda: validate_target(
            np.array([0, 1, 2])
        ),
    )

    X_nan = X.copy()
    X_nan.iloc[0, 0] = np.nan

    expect_error(
        category,
        "Missing features rejected",
        lambda: validate_features(X_nan),
    )

    X_inf = X.copy()
    X_inf.iloc[0, 0] = np.inf

    expect_error(
        category,
        "Infinite features rejected",
        lambda: validate_features(X_inf),
    )

    X_text = X.assign(text_feature="invalid")

    expect_error(
        category,
        "Non-numeric features rejected",
        lambda: validate_features(X_text),
    )

    X_duplicate = X.copy()

    columns = list(X_duplicate.columns)
    columns[1] = columns[0]
    X_duplicate.columns = columns

    expect_error(
        category,
        "Duplicate feature names rejected",
        lambda: validate_features(X_duplicate),
    )

    expect_error(
        category,
        "Empty feature matrix rejected",
        lambda: validate_features(X.iloc[:0]),
    )

    expect_error(
        category,
        "Unnecessary oversampling rejected",
        lambda: resample_train(
            pd.DataFrame({
                "feature": np.arange(10)
            }),
            np.array([0] * 6 + [1] * 4),
            method="ros",
            ratio=0.25,
            split="train",
        ),
    )

    expect_error(
        category,
        "SMOTE without scaling rejected",
        lambda: resample_train(
            X,
            y,
            method="smote",
            scaler="none",
            split="train",
        ),
    )

    # Positive class must remain the minority
    # before resampling.

    expect_error(
        category,
        "Reversed class imbalance rejected",
        lambda: resample_train(
            X,
            1 - y,
            method="ros",
            split="train",
        ),
    )


# =========================================================
# 7. CLASS WEIGHT AUDIT
# =========================================================

def audit_class_weights():

    category = "Class_Weights"

    y = np.array(
        [0] * 900 + [1] * 100,
        dtype=np.int8,
    )

    weights = get_balanced_class_weights(y)

    check(
        category,
        "Negative weight correct",
        np.isclose(
            weights[0],
            1000 / 1800,
        ),
    )

    check(
        category,
        "Positive weight correct",
        np.isclose(weights[1], 5.0),
    )

    check(
        category,
        "Weighted class contributions equal",
        np.isclose(
            900 * weights[0],
            100 * weights[1],
        ),
    )

    check(
        category,
        "Scale positive weight correct",
        np.isclose(
            get_scale_pos_weight(y),
            9.0,
        ),
    )


# =========================================================
# 8. INDEPENDENT EVALUATION AUDIT
# =========================================================

def manual_metrics(y, p, threshold):

    y = np.asarray(y)
    p = np.asarray(p)

    pred = (p >= threshold).astype(int)

    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())

    def divide(a, b):
        return a / b if b else 0.0

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,

        "accuracy":
            divide(tp + tn, len(y)),

        "balanced_accuracy":
            (recall + specificity) / 2,

        "precision": precision,

        "recall": recall,

        "specificity": specificity,

        "f1":
            divide(
                2 * tp,
                2 * tp + fp + fn,
            ),

        "f2":
            divide(
                5 * tp,
                5 * tp + 4 * fn + fp,
            ),

        "false_positive_rate":
            divide(fp, fp + tn),

        "false_negative_rate":
            divide(fn, fn + tp),

        "predicted_positive_rate":
            divide(tp + fp, len(y)),

        "brier_score":
            float(np.mean((p - y) ** 2)),
    }


def manual_average_precision(y, p):

    thresholds = np.unique(p)[::-1]

    previous_recall = 0.0
    average_precision = 0.0

    for threshold in thresholds:

        result = manual_metrics(
            y,
            p,
            threshold,
        )

        recall = result["recall"]
        precision = result["precision"]

        average_precision += (
            recall - previous_recall
        ) * precision

        previous_recall = recall

    return average_precision


def manual_roc_auc(y, p):

    positive = p[y == 1]
    negative = p[y == 0]

    differences = (
        positive[:, None]
        - negative[None, :]
    )

    return float(
        (
            (differences > 0).sum()
            + 0.5 * (differences == 0).sum()
        )
        / differences.size
    )


def audit_evaluation():

    category = "Evaluation"

    rng = np.random.default_rng(RANDOM_STATE)

    total_comparisons = 0
    mismatches = 0

    for prevalence in (0.05, 0.10, 0.25, 0.50):

        n = 200

        n_positive = int(n * prevalence)

        y = np.array(
            [0] * (n - n_positive)
            + [1] * n_positive,
        )

        rng.shuffle(y)

        p = np.round(
            rng.random(n),
            2,
        )

        expected_ap = manual_average_precision(
            y,
            p,
        )

        expected_auc = manual_roc_auc(y, p)

        for threshold in (
            0.0,
            0.1,
            0.25,
            0.5,
            0.75,
            0.9,
            1.0,
        ):

            actual = evaluate_predictions(
                y,
                p,
                threshold,
            )

            expected = manual_metrics(
                y,
                p,
                threshold,
            )

            expected["average_precision"] = expected_ap
            expected["roc_auc"] = expected_auc

            for metric, value in expected.items():

                total_comparisons += 1

                if not np.isclose(
                    actual[metric],
                    value,
                    atol=ATOL,
                    rtol=0,
                ):

                    mismatches += 1

                    check(
                        category,
                        f"Mismatch: {metric}",
                        False,
                        (
                            f"prevalence={prevalence}, "
                            f"threshold={threshold}, "
                            f"expected={value}, "
                            f"actual={actual[metric]}"
                        ),
                    )

        check(
            category,
            f"Independent AP at prevalence {prevalence}",
            np.isclose(
                evaluate_predictions(y, p)[
                    "average_precision"
                ],
                expected_ap,
                atol=ATOL,
                rtol=0,
            ),
        )

        check(
            category,
            f"Independent AUC at prevalence {prevalence}",
            np.isclose(
                evaluate_predictions(y, p)["roc_auc"],
                expected_auc,
                atol=ATOL,
                rtol=0,
            ),
        )

    check(
        category,
        "All independent metric comparisons match",
        mismatches == 0,
        f"{total_comparisons} comparisons",
    )

    print(f"Metric comparisons: {total_comparisons}")
    print(f"Mismatches: {mismatches}")

    # Probability extraction with reversed class order.

    class MockEstimator:

        classes_ = np.array([1, 0])

        def predict_proba(self, X):

            p = np.full(len(X), 0.8)

            return np.column_stack([
                p,
                1 - p,
            ])

    X_mock = np.zeros((10, 2))

    extracted = get_positive_class_probability(
        MockEstimator(),
        X_mock,
    )

    check(
        category,
        "Reversed class order handled correctly",
        np.allclose(extracted, 0.8),
    )


# =========================================================
# 9. EXTENDED THRESHOLD AUDIT
# =========================================================

def audit_thresholds():

    category = "Threshold"

    rng = np.random.default_rng(RANDOM_STATE)

    for prevalence in (
        0.05,
        0.10,
        0.25,
        0.50,
    ):

        n = 200
        n_positive = int(n * prevalence)

        y = np.array(
            [0] * (n - n_positive)
            + [1] * n_positive,
        )

        rng.shuffle(y)

        scenarios = {
            "random":
                rng.random(n),

            "rounded":
                np.round(rng.random(n), 1),

            "constant":
                np.full(n, 0.2),

            "perfect":
                y.astype(float),

            "reversed":
                1 - y.astype(float),
        }

        for scenario, p in scenarios.items():

            result, table = optimize_threshold(
                y,
                p,
                split="validation",
            )

            # Independent brute-force search.

            candidates = np.unique(
                np.concatenate([
                    p,
                    np.array([0.0, 0.5, 1.0]),
                ])
            )

            brute_results = []

            for threshold in candidates:

                metrics = manual_metrics(
                    y,
                    p,
                    threshold,
                )

                brute_results.append({
                    "threshold": threshold,
                    "f2": metrics["f2"],
                })

            brute = pd.DataFrame(brute_results)

            best_score = brute["f2"].max()

            best_threshold = brute.loc[
                np.isclose(
                    brute["f2"],
                    best_score,
                    atol=1e-12,
                    rtol=0,
                ),
                "threshold",
            ].max()

            label = f"{prevalence}_{scenario}"

            check(
                category,
                f"{label}: optimum F2 correct",
                np.isclose(
                    result["selection_score"],
                    best_score,
                    atol=ATOL,
                    rtol=0,
                ),
            )

            check(
                category,
                f"{label}: optimum threshold correct",
                np.isclose(
                    result["threshold"],
                    best_threshold,
                    atol=ATOL,
                    rtol=0,
                ),
            )

            check(
                category,
                f"{label}: candidate count correct",
                len(table) == len(candidates),
            )

            check(
                category,
                f"{label}: F2 not worse than default",
                result["metric_improvement"] >= -ATOL,
            )

            check(
                category,
                f"{label}: AP unchanged",
                np.isclose(
                    result["default_metrics"][
                        "average_precision"
                    ],
                    result["selected_metrics"][
                        "average_precision"
                    ],
                    atol=ATOL,
                    rtol=0,
                ),
            )

            THRESHOLD_RESULTS.append({
                "prevalence": prevalence,
                "scenario": scenario,
                "candidate_thresholds": len(table),
                "selected_threshold": result["threshold"],
                "expected_threshold": best_threshold,
                "default_f2":
                    result["default_metrics"]["f2"],
                "selected_f2":
                    result["selected_metrics"]["f2"],
                "expected_f2": best_score,
            })

    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])

    for split in ("train", "cv_train", "test"):

        expect_error(
            category,
            f"Optimization rejects {split}",
            lambda s=split: optimize_threshold(
                y,
                p,
                split=s,
            ),
        )

        expect_error(
            category,
            f"Threshold table rejects {split}",
            lambda s=split: build_threshold_table(
                y,
                p,
                split=s,
            ),
        )

        expect_error(
            category,
            f"Strategy comparison rejects {split}",
            lambda s=split: compare_threshold_strategies(
                y,
                p,
                split=s,
            ),
        )


# =========================================================
# 10. PIPELINE CONSTRUCTION AND CLONING
# =========================================================

def audit_pipeline():

    category = "Pipeline"

    X, y = create_synthetic_data()

    estimator = LogisticRegression(
        random_state=RANDOM_STATE,
    )

    for method in config.SAMPLING_METHODS:

        for scaler in config.SCALING_METHODS:

            for pca_variance in (
                None,
                *config.PCA_VARIANCE_TARGETS,
            ):

                label = (
                    f"{method}_{scaler}_{pca_variance}"
                )

                pipeline = make_pipeline(
                    estimator=estimator,
                    method=method,
                    scaler=scaler,
                    pca_variance=pca_variance,
                    split="cv_train",
                )

                steps = list(
                    pipeline.named_steps
                )

                check(
                    category,
                    f"{label}: feature guard first",
                    steps[0] == "feature_guard",
                )

                check(
                    category,
                    f"{label}: model last",
                    steps[-1] == "model",
                )

                check(
                    category,
                    f"{label}: sampler presence correct",
                    ("sampler" in steps)
                    == (method != "none"),
                )

                check(
                    category,
                    f"{label}: PCA presence correct",
                    ("pca" in steps)
                    == (pca_variance is not None),
                )

                if (
                    method
                    in config.SYNTHETIC_SAMPLING_METHODS
                ):

                    check(
                        category,
                        f"{label}: scaling before sampling",
                        "scaler" in steps
                        and steps.index("scaler")
                        < steps.index("sampler"),
                    )

                if pca_variance is not None:

                    check(
                        category,
                        f"{label}: scaling before PCA",
                        "scaler" in steps
                        and steps.index("scaler")
                        < steps.index("pca"),
                    )

                    if "sampler" in steps:

                        check(
                            category,
                            f"{label}: sampling before PCA",
                            steps.index("sampler")
                            < steps.index("pca"),
                        )

                cloned = clone(pipeline)

                check(
                    category,
                    f"{label}: sklearn clone compatible",
                    list(cloned.named_steps) == steps,
                )

                check(
                    category,
                    f"{label}: estimator not fitted",
                    not hasattr(
                        cloned.named_steps["model"],
                        "classes_",
                    ),
                )

    # Test feature guard independently.
    # No model fitting is performed.

    pipeline = make_pipeline(
        estimator=estimator,
        method="none",
        split="train",
    )

    guard = pipeline.named_steps["feature_guard"]

    guard.fit(X, y)

    check(
        category,
        "Feature guard preserves input",
        guard.transform(X).equals(X),
    )

    expect_error(
        category,
        "Feature order changes rejected",
        lambda: guard.transform(
            X[list(reversed(X.columns))]
        ),
    )

    expect_error(
        category,
        "Missing feature rejected",
        lambda: guard.transform(
            X.drop(columns=X.columns[0])
        ),
    )

    expect_error(
        category,
        "Unexpected feature rejected",
        lambda: guard.transform(
            X.assign(extra_feature=1)
        ),
    )


# =========================================================
# 11. REAL TRAINING SAMPLE AUDIT
# =========================================================

def load_real_training_sample():

    path = config.get_dataset_path(
        TEST_HORIZON,
        "train",
    )

    parquet_file = pq.ParquetFile(path)

    schema_columns = parquet_file.schema_arrow.names

    check(
        "Real_Training",
        "Parquet schema has no duplicate names",
        len(schema_columns)
        == len(set(schema_columns)),
    )

    required_columns = {
        *config.METADATA_COLUMNS,
        config.TARGET_COLUMN,
    }

    if not required_columns.issubset(schema_columns):

        raise ValueError(
            "Required training columns are missing."
        )

    feature_columns = [
        column
        for column in schema_columns
        if column not in required_columns
    ]

    check(
        "Real_Training",
        "Expected feature count",
        len(feature_columns)
        == config.EXPECTED_FEATURE_COUNT,
    )

    check(
        "Real_Training",
        "Expected training row count",
        parquet_file.metadata.num_rows
        == config.EXPECTED_SPLIT_ROWS["train"],
    )

    # Read only date, cell ID and target across training
    # to verify dates and select a reproducible sample.

    metadata = parquet_file.read(
        columns=[
            "cell_id",
            "date",
            config.TARGET_COLUMN,
        ]
    ).to_pandas()

    dates = pd.to_datetime(
        metadata["date"],
        errors="raise",
    )

    train_start = pd.Timestamp(
        config.SPLIT_DATES["train"]["start"]
    )

    train_end = pd.Timestamp(
        config.SPLIT_DATES["train"]["end"]
    )

    check(
        "Real_Training",
        "All dates within training period",
        dates.between(
            train_start,
            train_end,
        ).all(),
    )

    check(
        "Real_Training",
        "Training date boundaries correct",
        dates.min() == train_start
        and dates.max() == train_end,
    )

    check(
        "Real_Training",
        "No duplicate cell-day records",
        not metadata.duplicated(
            subset=["cell_id", "date"]
        ).any(),
    )

    check(
        "Real_Training",
        "Expected cell count",
        metadata["cell_id"].nunique()
        == config.EXPECTED_CELL_COUNT,
    )

    target = validate_target(
        metadata[config.TARGET_COLUMN]
    )

    check(
        "Real_Training",
        "Expected positive class count",
        int((target == 1).sum())
        == config.EXPECTED_POSITIVE_COUNTS["train"],
    )

    # Stop if any training metadata checks failed.

    failures = [
        row for row in CHECKS
        if row["category"] == "Real_Training"
        and row["status"] == "FAIL"
    ]

    if failures:

        raise RuntimeError(
            "Training metadata audit failed."
        )

    rng = np.random.default_rng(RANDOM_STATE)

    positive_indices = np.flatnonzero(target == 1)
    negative_indices = np.flatnonzero(target == 0)

    n_positive = round(
        REAL_SAMPLE_ROWS * target.mean()
    )

    n_negative = REAL_SAMPLE_ROWS - n_positive

    selected_indices = np.sort(
        np.concatenate([
            rng.choice(
                positive_indices,
                size=n_positive,
                replace=False,
            ),
            rng.choice(
                negative_indices,
                size=n_negative,
                replace=False,
            ),
        ])
    )

    # Stream training feature batches.
    # Retain only the selected 5000 rows.

    selected_batches = []

    offset = 0

    for batch in parquet_file.iter_batches(
        batch_size=32768,
        columns=[
            *feature_columns,
            config.TARGET_COLUMN,
        ],
    ):

        batch_end = offset + batch.num_rows

        left = np.searchsorted(
            selected_indices,
            offset,
            side="left",
        )

        right = np.searchsorted(
            selected_indices,
            batch_end,
            side="left",
        )

        local_indices = (
            selected_indices[left:right] - offset
        )

        if len(local_indices):

            selected_batches.append(
                batch.take(
                    local_indices
                ).to_pandas()
            )

        offset = batch_end

    sample = pd.concat(
        selected_batches,
        ignore_index=True,
    )

    X = sample[feature_columns].copy()

    y = sample[
        config.TARGET_COLUMN
    ].astype(np.int8)

    check(
        "Real_Training",
        "Requested sample size loaded",
        len(X) == REAL_SAMPLE_ROWS,
    )

    check(
        "Real_Training",
        "Sample target matches selected rows",
        np.array_equal(
            y.to_numpy(),
            target[selected_indices],
        ),
    )

    return X, y


def audit_real_training_sample():

    category = "Real_Training"

    X, y = load_real_training_sample()

    validate_training_data(
        X,
        y,
        "none",
        "train",
    )

    check(
        category,
        "Full feature set passes validation",
        True,
    )

    X_original = X.copy(deep=True)
    y_original = y.copy(deep=True)

    dynamic_columns = [
        column
        for column in X.columns
        if column
        not in config.SYNTHETIC_EXCLUDED_FEATURES
    ]

    X_dynamic = X[dynamic_columns].copy()

    check(
        category,
        "Dynamic feature count correct",
        X_dynamic.shape[1] == 172,
    )

    print("\nREAL TRAINING SAMPLE")
    print(f"Horizon: {TEST_HORIZON} days")
    print(f"Rows: {len(X):,}")
    print(f"Full features: {X.shape[1]}")
    print(f"Dynamic features: {X_dynamic.shape[1]}")
    print(get_class_distribution(y))

    for method in config.SAMPLING_METHODS:

        X_input = (
            X_dynamic
            if method
            in config.SYNTHETIC_SAMPLING_METHODS
            else X
        )

        start = time.perf_counter()

        try:

            X_res, y_res, report = resample_train(
                X_input,
                y,
                method=method,
                ratio=config.DEFAULT_SAMPLING_RATIO,
                split="train",
            )

        except Exception as error:

            check(
                category,
                f"{method}: real sample completed",
                False,
                str(error),
            )

            continue

        elapsed = time.perf_counter() - start

        check(
            category,
            f"{method}: real sample completed",
            True,
        )

        check(
            category,
            f"{method}: finite resampled features",
            np.isfinite(
                X_res.to_numpy()
            ).all(),
        )

        check(
            category,
            f"{method}: feature names preserved",
            list(X_res.columns)
            == list(X_input.columns),
        )

        check(
            category,
            f"{method}: X/y alignment preserved",
            len(X_res) == len(y_res)
            and X_res.index.equals(y_res.index),
        )

        check(
            category,
            f"{method}: actual ratio correctly logged",
            np.isclose(
                report["actual_ratio"],
                (y_res == 1).sum()
                / (y_res == 0).sum(),
                atol=ATOL,
                rtol=0,
            ),
        )

        SAMPLING_RESULTS.append({
            "dataset": "real_training_sample",
            "horizon": TEST_HORIZON,
            "feature_count": X_input.shape[1],
            **report,
            "elapsed_seconds": elapsed,
        })

        PERFORMANCE_RESULTS.append({
            "dataset": "real_training_sample",
            "method": method,
            "ratio": config.DEFAULT_SAMPLING_RATIO,
            "rows_before": len(X_input),
            "rows_after": len(X_res),
            "features": X_input.shape[1],
            "elapsed_seconds": elapsed,
            "input_dataframe_mib":
                dataframe_memory_mib(X_input),
            "output_dataframe_mib":
                dataframe_memory_mib(X_res),
        })

        print(
            f"{method}: "
            f"{len(X_input):,} -> {len(X_res):,} rows | "
            f"{elapsed:.3f} seconds"
        )

    check(
        category,
        "Original real sample unchanged",
        X.equals(X_original),
    )

    check(
        category,
        "Original real target unchanged",
        y.equals(y_original),
    )


# =========================================================
# 12. SAVE REPORTS
# =========================================================

def save_reports():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checks_df = pd.DataFrame(CHECKS)

    checks_df.to_csv(
        OUTPUT_DIR / "audit_checks.csv",
        index=False,
    )

    failed = checks_df[
        checks_df["status"] == "FAIL"
    ]

    failed.to_csv(
        OUTPUT_DIR / "failed_checks.csv",
        index=False,
    )

    category_summary = (
        checks_df.groupby(
            ["category", "status"]
        )
        .size()
        .unstack(fill_value=0)
        .reindex(
            columns=["PASS", "FAIL"],
            fill_value=0,
        )
        .reset_index()
    )

    category_summary["total"] = (
        category_summary["PASS"]
        + category_summary["FAIL"]
    )

    category_summary.to_csv(
        OUTPUT_DIR / "category_summary.csv",
        index=False,
    )

    pd.DataFrame(
        SAMPLING_RESULTS
    ).to_csv(
        OUTPUT_DIR / "sampling_audit_results.csv",
        index=False,
    )

    pd.DataFrame(
        THRESHOLD_RESULTS
    ).to_csv(
        OUTPUT_DIR / "threshold_audit_results.csv",
        index=False,
    )

    pd.DataFrame(
        PERFORMANCE_RESULTS
    ).to_csv(
        OUTPUT_DIR / "performance_summary.csv",
        index=False,
    )

    elapsed = time.perf_counter() - START_TIME

    summary = {
        "total_checks": int(len(checks_df)),
        "passed": int(
            (checks_df["status"] == "PASS").sum()
        ),
        "failed": int(len(failed)),
        "elapsed_seconds": float(elapsed),
        "models_trained": 0,
        "project_datasets_modified": 0,
        "validation_datasets_loaded": 0,
        "test_datasets_loaded": 0,
        "real_training_sample_rows":
            REAL_SAMPLE_ROWS,
        "real_sample_horizon":
            TEST_HORIZON,
        "pipeline_fit_predict_tested": False,
        "temporal_cv_integration_tested": False,
        "full_dataset_sampling_tested": False,
    }

    with open(
        OUTPUT_DIR / "audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 80)
    print("EXTENDED SHARED MODULES AUDIT SUMMARY")
    print("=" * 80)

    print(
        category_summary.to_string(
            index=False
        )
    )

    print("\nOVERALL RESULTS")
    print("-" * 80)

    for key, value in summary.items():

        print(f"{key}: {value}")

    print(f"\nReports saved to:\n{OUTPUT_DIR}")

    if len(failed):

        print("\nFAILED CHECKS")
        print("-" * 80)

        print(
            failed[[
                "category",
                "check",
                "details",
            ]].to_string(index=False)
        )

        print("\nAUDIT FAILED")

        raise SystemExit(1)

    print(
        "\nEXTENDED SHARED MODULES AUDIT "
        "COMPLETED SUCCESSFULLY"
    )


# =========================================================
# 13. MAIN
# =========================================================

def main():

    print("=" * 80)
    print("WILDFIRE RISK PREDICTION")
    print("EXTENDED SHARED MODULES AUDIT")
    print("=" * 80)

    run_section(
        "CONFIGURATION AUDIT",
        audit_configuration,
    )

    run_section(
        "SAMPLING AND REPRODUCIBILITY",
        audit_sampling,
    )

    run_section(
        "LEAKAGE AND INPUT PROTECTION",
        audit_leakage_protection,
    )

    run_section(
        "CLASS WEIGHT AUDIT",
        audit_class_weights,
    )

    run_section(
        "INDEPENDENT EVALUATION AUDIT",
        audit_evaluation,
    )

    run_section(
        "EXTENDED THRESHOLD AUDIT",
        audit_thresholds,
    )

    run_section(
        "PIPELINE CONSTRUCTION AND CLONING",
        audit_pipeline,
    )

    run_section(
        "REAL TRAINING SAMPLE AUDIT",
        audit_real_training_sample,
    )

    save_reports()


if __name__ == "__main__":
    main()
