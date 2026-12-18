
"""
Shared threshold optimization infrastructure.

Threshold selection is performed on validation data only.
Test data must never be used for threshold optimization.

No models are trained by this module.
"""

import numpy as np
import pandas as pd

from model_config import (
    DEFAULT_THRESHOLD,
    THRESHOLD_METRIC,
    F_BETA,
)

from evaluation import (
    validate_evaluation_inputs,
    evaluate_predictions,
    compare_thresholds,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

ALLOWED_SELECTION_SPLITS = (
    "validation",
    "cv_validation",
    "threshold_validation",
)

SUPPORTED_THRESHOLD_METRICS = (
    "f1",
    "f2",
    "balanced_accuracy",
    "precision",
    "recall",
)

TIE_TOLERANCE = 1e-12


# =========================================================
# 2. VALIDATION
# =========================================================

def validate_selection_split(split):
    if split not in ALLOWED_SELECTION_SPLITS:
        raise ValueError(
            f"Threshold optimization is not allowed "
            f"for split: {split}."
        )


def validate_optimization_config(
    metric,
    min_recall,
    min_precision,
):
    if metric not in SUPPORTED_THRESHOLD_METRICS:
        raise ValueError(
            f"Unsupported threshold metric: {metric}"
        )

    for name, value in (
        ("min_recall", min_recall),
        ("min_precision", min_precision),
    ):
        if value is not None:
            if (
                not np.isscalar(value)
                or not np.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    f"{name} must be between 0 and 1."
                )


# =========================================================
# 3. SAFE VECTOR DIVISION
# =========================================================

def safe_array_divide(numerator, denominator):
    numerator = np.asarray(
        numerator,
        dtype=np.float64,
    )

    denominator = np.asarray(
        denominator,
        dtype=np.float64,
    )

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(
            numerator,
            dtype=np.float64,
        ),
        where=denominator != 0,
    )


# =========================================================
# 4. EXACT THRESHOLD SEARCH
# =========================================================

def build_threshold_table(
    y_true,
    y_probability,
    *,
    split,
):
    """
    Evaluate all distinct probability thresholds.

    Complexity:
        Sorting: O(n log n)
        Metric calculations: O(n)

    Prediction rule:
        probability >= threshold

    Includes thresholds 0, 0.5 and 1.
    """

    validate_selection_split(split)

    y_true, y_probability = validate_evaluation_inputs(
        y_true,
        y_probability,
        DEFAULT_THRESHOLD,
    )

    order = np.argsort(
        -y_probability,
        kind="stable",
    )

    sorted_probabilities = y_probability[order]
    sorted_target = y_true[order]

    cumulative_tp = np.concatenate([
        np.array([0], dtype=np.int64),
        np.cumsum(
            sorted_target == 1,
            dtype=np.int64,
        ),
    ])

    cumulative_fp = np.concatenate([
        np.array([0], dtype=np.int64),
        np.cumsum(
            sorted_target == 0,
            dtype=np.int64,
        ),
    ])

    thresholds = np.unique(
        np.concatenate([
            y_probability,
            np.array([
                0.0,
                DEFAULT_THRESHOLD,
                1.0,
            ]),
        ])
    )[::-1]

    # Number of probabilities >= each threshold.
    predicted_positive_counts = np.searchsorted(
        -sorted_probabilities,
        -thresholds,
        side="right",
    )

    tp = cumulative_tp[predicted_positive_counts]
    fp = cumulative_fp[predicted_positive_counts]

    total_positive = int((y_true == 1).sum())
    total_negative = int((y_true == 0).sum())

    fn = total_positive - tp
    tn = total_negative - fp

    precision = safe_array_divide(
        tp,
        tp + fp,
    )

    recall = safe_array_divide(
        tp,
        tp + fn,
    )

    specificity = safe_array_divide(
        tn,
        tn + fp,
    )

    f1 = safe_array_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    beta_squared = F_BETA ** 2

    f2 = safe_array_divide(
        (1 + beta_squared) * tp,
        (1 + beta_squared) * tp
        + beta_squared * fn
        + fp,
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    accuracy = (
        tp + tn
    ) / len(y_true)

    false_positive_rate = safe_array_divide(
        fp,
        fp + tn,
    )

    false_negative_rate = safe_array_divide(
        fn,
        fn + tp,
    )

    predicted_positive_rate = (
        tp + fp
    ) / len(y_true)

    return pd.DataFrame({
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "f2": f2,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "predicted_positive_rate": predicted_positive_rate,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    })


# =========================================================
# 5. SELECT BEST THRESHOLD
# =========================================================

def select_best_threshold(
    threshold_table,
    metric=THRESHOLD_METRIC,
    min_recall=None,
    min_precision=None,
):
    validate_optimization_config(
        metric,
        min_recall,
        min_precision,
    )

    if threshold_table.empty:
        raise ValueError(
            "Threshold table is empty."
        )

    eligible = threshold_table.copy()

    if min_recall is not None:
        eligible = eligible[
            eligible["recall"] >= min_recall
        ]

    if min_precision is not None:
        eligible = eligible[
            eligible["precision"] >= min_precision
        ]

    if eligible.empty:
        raise ValueError(
            "No threshold satisfies the specified constraints."
        )

    best_score = eligible[metric].max()

    tied = eligible[
        np.isclose(
            eligible[metric],
            best_score,
            atol=TIE_TOLERANCE,
            rtol=0,
        )
    ]

    # Deterministic tie-breaking:
    # prefer the highest threshold.
    selected = tied.sort_values(
        "threshold",
        ascending=False,
    ).iloc[0]

    return {
        "threshold": float(selected["threshold"]),
        "selection_metric": metric,
        "selection_score": float(selected[metric]),
        "eligible_thresholds": int(len(eligible)),
        "tied_thresholds": int(len(tied)),
        "min_recall": min_recall,
        "min_precision": min_precision,
    }


# =========================================================
# 6. MAIN OPTIMIZATION FUNCTION
# =========================================================

def optimize_threshold(
    y_true,
    y_probability,
    metric=THRESHOLD_METRIC,
    min_recall=None,
    min_precision=None,
    *,
    split,
):
    """
    Returns:
        optimization_result, threshold_table

    The selected threshold must be frozen before
    evaluating the final test dataset.
    """

    validate_selection_split(split)

    validate_optimization_config(
        metric,
        min_recall,
        min_precision,
    )

    threshold_table = build_threshold_table(
        y_true,
        y_probability,
        split=split,
    )

    selection = select_best_threshold(
        threshold_table,
        metric=metric,
        min_recall=min_recall,
        min_precision=min_precision,
    )

    comparison = compare_thresholds(
        y_true,
        y_probability,
        selected_threshold=selection["threshold"],
    )

    default_metrics = comparison["default"]
    selected_metrics = comparison["selected"]

    if not np.isclose(
        selected_metrics[metric],
        selection["selection_score"],
        atol=1e-12,
        rtol=0,
    ):
        raise RuntimeError(
            "Threshold search and evaluation disagree."
        )

    result = {
        **selection,
        "selection_split": split,
        "default_threshold": DEFAULT_THRESHOLD,
        "candidate_thresholds": int(
            len(threshold_table)
        ),
        "default_metrics": default_metrics,
        "selected_metrics": selected_metrics,
        "metric_improvement": (
            selected_metrics[metric]
            - default_metrics[metric]
        ),
    }

    return result, threshold_table


# =========================================================
# 7. COMPARE THRESHOLD STRATEGIES
# =========================================================

def compare_threshold_strategies(
    y_true,
    y_probability,
    *,
    split,
):
    validate_selection_split(split)

    threshold_table = build_threshold_table(
        y_true,
        y_probability,
        split=split,
    )

    rows = []

    default_metrics = evaluate_predictions(
        y_true,
        y_probability,
        DEFAULT_THRESHOLD,
    )

    rows.append({
        "strategy": "default",
        **default_metrics,
    })

    for metric in SUPPORTED_THRESHOLD_METRICS:

        selection = select_best_threshold(
            threshold_table,
            metric=metric,
        )

        metrics = evaluate_predictions(
            y_true,
            y_probability,
            selection["threshold"],
        )

        rows.append({
            "strategy": f"max_{metric}",
            **metrics,
        })

    return pd.DataFrame(rows)


# =========================================================
# 8. TERMINAL REPORT
# =========================================================

def print_threshold_report(result):
    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION RESULTS")
    print("=" * 70)

    print(
        f"Selection split: "
        f"{result['selection_split']}"
    )

    print(
        f"Selection metric: "
        f"{result['selection_metric']}"
    )

    print(
        f"Candidate thresholds: "
        f"{result['candidate_thresholds']:,}"
    )

    print(
        f"Eligible thresholds: "
        f"{result['eligible_thresholds']:,}"
    )

    print(
        f"Default threshold: "
        f"{result['default_threshold']:.6f}"
    )

    print(
        f"Selected threshold: "
        f"{result['threshold']:.6f}"
    )

    print(
        f"Metric improvement: "
        f"{result['metric_improvement']:+.6f}"
    )

    print("\nDEFAULT VS SELECTED")
    print("-" * 70)

    print(
        f"{'Metric':<28}"
        f"{'Default':>14}"
        f"{'Selected':>14}"
    )

    metrics = (
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
        "balanced_accuracy",
        "false_positive_rate",
        "false_negative_rate",
        "predicted_positive_rate",
        "brier_score",
    )

    for metric in metrics:
        default = result["default_metrics"][metric]
        selected = result["selected_metrics"][metric]

        print(
            f"{metric:<28}"
            f"{default:>14.6f}"
            f"{selected:>14.6f}"
        )


# =========================================================
# 9. SELF-TESTS
# =========================================================

def run_self_tests():
    print("=" * 70)
    print("SHARED THRESHOLD OPTIMIZATION TEST")
    print("=" * 70)

    checks = []

    def check(name, condition):
        passed = bool(condition)
        checks.append((name, passed))

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    def expect_error(name, function):
        try:
            function()
        except (ValueError, TypeError):
            check(name, True)
        else:
            check(name, False)

    # -----------------------------------------------------
    # Test 1: Known probabilities
    # -----------------------------------------------------

    y = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1,
    ])

    p = np.array([
        0.1, 0.2, 0.3, 0.8,
        0.4, 0.6, 0.7, 0.9,
    ])

    y_original = y.copy()
    p_original = p.copy()

    result, table = optimize_threshold(
        y,
        p,
        split="validation",
    )

    print_threshold_report(result)

    print("\nKNOWN RESULT TESTS")
    print("-" * 70)

    check(
        "Expected optimal threshold",
        np.isclose(result["threshold"], 0.4),
    )

    check(
        "Expected optimal F2",
        np.isclose(
            result["selection_score"],
            20 / 21,
        ),
    )

    check(
        "Optimized recall equals one",
        np.isclose(
            result["selected_metrics"]["recall"],
            1.0,
        ),
    )

    check(
        "Optimized precision equals 0.8",
        np.isclose(
            result["selected_metrics"]["precision"],
            0.8,
        ),
    )

    check(
        "Optimized F2 improves default",
        result["metric_improvement"] > 0,
    )

    check(
        "AP unchanged by threshold",
        result["default_metrics"]["average_precision"]
        == result["selected_metrics"]["average_precision"],
    )

    check(
        "ROC-AUC unchanged by threshold",
        result["default_metrics"]["roc_auc"]
        == result["selected_metrics"]["roc_auc"],
    )

    check(
        "Brier score unchanged by threshold",
        result["default_metrics"]["brier_score"]
        == result["selected_metrics"]["brier_score"],
    )

    check(
        "Default threshold included",
        DEFAULT_THRESHOLD in table["threshold"].values,
    )

    check(
        "Threshold zero included",
        0.0 in table["threshold"].values,
    )

    check(
        "Threshold one included",
        1.0 in table["threshold"].values,
    )

    check(
        "Thresholds are unique",
        table["threshold"].is_unique,
    )

    # -----------------------------------------------------
    # Test 2: Independent brute-force comparison
    # -----------------------------------------------------

    print("\nBRUTE-FORCE COMPARISON")
    print("-" * 70)

    rng = np.random.default_rng(42)

    random_y = np.concatenate([
        np.zeros(90, dtype=int),
        np.ones(10, dtype=int),
    ])

    random_p = np.round(
        rng.random(100),
        2,
    )

    random_table = build_threshold_table(
        random_y,
        random_p,
        split="validation",
    )

    metric_columns = [
        column
        for column in random_table.columns
        if column != "threshold"
    ]

    mismatches = 0

    for row in random_table.to_dict("records"):

        reference = evaluate_predictions(
            random_y,
            random_p,
            row["threshold"],
        )

        for metric in metric_columns:

            if not np.isclose(
                row[metric],
                reference[metric],
                atol=1e-12,
                rtol=0,
            ):
                mismatches += 1

    check(
        "Vectorized metrics match brute force",
        mismatches == 0,
    )

    print(
        f"Thresholds compared: {len(random_table)}"
    )

    print(
        f"Metric comparisons: "
        f"{len(random_table) * len(metric_columns)}"
    )

    print(f"Mismatches: {mismatches}")

    # -----------------------------------------------------
    # Test 3: Perfect predictions
    # -----------------------------------------------------

    perfect, _ = optimize_threshold(
        y,
        y.astype(float),
        split="validation",
    )

    check(
        "Perfect predictions achieve F2 = 1",
        np.isclose(
            perfect["selection_score"],
            1.0,
        ),
    )

    check(
        "Highest threshold selected on ties",
        np.isclose(
            perfect["threshold"],
            1.0,
        ),
    )

    # -----------------------------------------------------
    # Test 4: Constant probabilities
    # -----------------------------------------------------

    constant, _ = optimize_threshold(
        y,
        np.full(len(y), 0.2),
        split="validation",
    )

    check(
        "Constant probability threshold correct",
        np.isclose(
            constant["threshold"],
            0.2,
        ),
    )

    check(
        "Constant probability recall correct",
        np.isclose(
            constant["selected_metrics"]["recall"],
            1.0,
        ),
    )

    # -----------------------------------------------------
    # Test 5: Constraints
    # -----------------------------------------------------

    constrained, _ = optimize_threshold(
        y,
        p,
        min_recall=0.75,
        min_precision=0.75,
        split="validation",
    )

    check(
        "Minimum recall constraint satisfied",
        constrained["selected_metrics"]["recall"]
        >= 0.75,
    )

    check(
        "Minimum precision constraint satisfied",
        constrained["selected_metrics"]["precision"]
        >= 0.75,
    )

    expect_error(
        "Impossible constraints rejected",
        lambda: optimize_threshold(
            y,
            p,
            min_recall=1.0,
            min_precision=1.0,
            split="validation",
        ),
    )

    # -----------------------------------------------------
    # Test 6: Strategy comparison
    # -----------------------------------------------------

    strategies = compare_threshold_strategies(
        y,
        p,
        split="validation",
    )

    check(
        "All strategies included",
        len(strategies)
        == len(SUPPORTED_THRESHOLD_METRICS) + 1,
    )

    check(
        "Default strategy included",
        "default" in strategies["strategy"].values,
    )

    check(
        "F2 strategy included",
        "max_f2" in strategies["strategy"].values,
    )

    print("\nTHRESHOLD STRATEGIES")
    print("-" * 70)

    print(
        strategies[[
            "strategy",
            "threshold",
            "precision",
            "recall",
            "f1",
            "f2",
            "balanced_accuracy",
        ]].to_string(index=False)
    )

    # -----------------------------------------------------
    # Test 7: Split and input protection
    # -----------------------------------------------------

    print("\nVALIDATION AND LEAKAGE GUARD TESTS")
    print("-" * 70)

    for invalid_split in ("train", "cv_train", "test"):

        expect_error(
            f"{invalid_split} optimization rejected",
            lambda s=invalid_split: optimize_threshold(
                y,
                p,
                split=s,
            ),
        )

    expect_error(
        "Direct threshold table creation on test rejected",
        lambda: build_threshold_table(
            y,
            p,
            split="test",
        ),
    )

    expect_error(
        "Unsupported metric rejected",
        lambda: optimize_threshold(
            y,
            p,
            metric="roc_auc",
            split="validation",
        ),
    )

    expect_error(
        "Invalid recall constraint rejected",
        lambda: optimize_threshold(
            y,
            p,
            min_recall=1.5,
            split="validation",
        ),
    )

    expect_error(
        "Invalid precision constraint rejected",
        lambda: optimize_threshold(
            y,
            p,
            min_precision=-0.1,
            split="validation",
        ),
    )

    expect_error(
        "NaN probability rejected",
        lambda: optimize_threshold(
            [0, 1],
            [0.1, np.nan],
            split="validation",
        ),
    )

    expect_error(
        "Single-class target rejected",
        lambda: optimize_threshold(
            [0, 0],
            [0.1, 0.2],
            split="validation",
        ),
    )

    cv_result, _ = optimize_threshold(
        y,
        p,
        split="cv_validation",
    )

    check(
        "CV validation supported",
        np.isclose(
            cv_result["threshold"],
            result["threshold"],
        ),
    )

    check(
        "Original target unchanged",
        np.array_equal(y, y_original),
    )

    check(
        "Original probabilities unchanged",
        np.array_equal(p, p_original),
    )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    passed = sum(
        result for _, result in checks
    )

    failed = len(checks) - passed

    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION TEST SUMMARY")
    print("=" * 70)

    print(f"Total checks: {len(checks)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print("Models trained: 0")
    print("Project datasets modified: 0")
    print("Real test data accessed: 0")

    if failed:
        print("\nFailed checks:")

        for name, result in checks:
            if not result:
                print(f"- {name}")

        raise SystemExit(1)

    print(
        "\nTHRESHOLD OPTIMIZATION "
        "SELF-TEST COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    run_self_tests()
