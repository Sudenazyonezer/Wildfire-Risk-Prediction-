
"""
Shared evaluation infrastructure for Wildfire Risk Prediction.

Evaluates binary classification probabilities using common metrics.
Does not train models or modify project datasets.
"""

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    brier_score_loss,
)

from model_config import (
    DEFAULT_THRESHOLD,
    F_BETA,
    ZERO_DIVISION,
    METRICS,
)


# =========================================================
# 1. INPUT VALIDATION
# =========================================================

def validate_evaluation_inputs(
    y_true,
    y_probability,
    threshold=DEFAULT_THRESHOLD,
):
    y_true = np.asarray(y_true)
    y_probability = np.asarray(
        y_probability,
        dtype=np.float64,
    )

    if y_true.ndim != 1:
        raise ValueError(
            "y_true must be one-dimensional."
        )

    if y_probability.ndim != 1:
        raise ValueError(
            "y_probability must be one-dimensional."
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation data is empty.")

    if len(y_true) != len(y_probability):
        raise ValueError(
            "Target and probability lengths do not match."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "Target must contain binary labels: 0 and 1."
        )

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError(
            "Both classes are required for evaluation."
        )

    if not np.isfinite(y_probability).all():
        raise ValueError(
            "Probabilities contain NaN or infinity."
        )

    if (
        (y_probability < 0).any()
        or (y_probability > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not np.isscalar(threshold):
        raise ValueError("Threshold must be scalar.")

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    return (
        y_true.astype(np.int8),
        y_probability,
    )


# =========================================================
# 2. SAFE DIVISION
# =========================================================

def safe_divide(numerator, denominator):
    if denominator == 0:
        return float(ZERO_DIVISION)

    return float(numerator / denominator)


# =========================================================
# 3. MAIN EVALUATION FUNCTION
# =========================================================

def evaluate_predictions(
    y_true,
    y_probability,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Returns a dictionary containing all shared metrics.

    Positive class: 1
    Negative class: 0

    Prediction rule:
        probability >= threshold

    Average Precision and ROC-AUC are threshold-independent.
    """

    y_true, y_probability = validate_evaluation_inputs(
        y_true,
        y_probability,
        threshold,
    )

    y_pred = (
        y_probability >= threshold
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    tn = int(tn)
    fp = int(fp)
    fn = int(fn)
    tp = int(tp)

    specificity = safe_divide(tn, tn + fp)
    fpr = safe_divide(fp, fp + tn)
    fnr = safe_divide(fn, fn + tp)

    metrics = {
        "average_precision": float(
            average_precision_score(
                y_true,
                y_probability,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                y_probability,
            )
        ),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=ZERO_DIVISION,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=ZERO_DIVISION,
            )
        ),

        "specificity": specificity,

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=ZERO_DIVISION,
            )
        ),

        "f2": float(
            fbeta_score(
                y_true,
                y_pred,
                beta=F_BETA,
                zero_division=ZERO_DIVISION,
            )
        ),

        "false_positive_rate": fpr,

        "false_negative_rate": fnr,

        "predicted_positive_rate": float(
            y_pred.mean()
        ),

        "brier_score": float(
            brier_score_loss(
                y_true,
                y_probability,
            )
        ),

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    if set(metrics) != set(METRICS):
        raise RuntimeError(
            "Evaluation metrics do not match model_config."
        )

    return {
        "threshold": float(threshold),
        "n_samples": int(len(y_true)),
        "negative_count": int((y_true == 0).sum()),
        "positive_count": int((y_true == 1).sum()),
        "positive_prevalence": float(y_true.mean()),
        **metrics,
    }


# =========================================================
# 4. POSITIVE CLASS PROBABILITY
# =========================================================

def get_positive_class_probability(estimator, X):
    """
    Extract class-1 probabilities from a fitted estimator.

    Does not assume that class 1 is always column index 1.
    """

    if not hasattr(estimator, "predict_proba"):
        raise TypeError(
            "Estimator does not support predict_proba."
        )

    if not hasattr(estimator, "classes_"):
        raise ValueError(
            "Estimator must be fitted before evaluation."
        )

    classes = np.asarray(estimator.classes_)

    if set(classes) != {0, 1}:
        raise ValueError(
            "Estimator must contain binary classes."
        )

    positive_index = int(
        np.flatnonzero(classes == 1)[0]
    )

    probabilities = np.asarray(
        estimator.predict_proba(X),
        dtype=np.float64,
    )

    if probabilities.shape != (len(X), len(classes)):
        raise ValueError(
            "Unexpected probability matrix shape."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Estimator returned invalid probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Estimator probabilities are outside [0, 1]."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    ):
        raise ValueError(
            "Class probabilities do not sum to one."
        )

    return probabilities[:, positive_index]


# =========================================================
# 5. FITTED MODEL EVALUATION
# =========================================================

def evaluate_model(
    estimator,
    X,
    y_true,
    threshold=DEFAULT_THRESHOLD,
):
    probabilities = get_positive_class_probability(
        estimator,
        X,
    )

    return evaluate_predictions(
        y_true,
        probabilities,
        threshold,
    )


# =========================================================
# 6. DEFAULT VS SELECTED THRESHOLD
# =========================================================

def compare_thresholds(
    y_true,
    y_probability,
    selected_threshold,
):
    """
    Compares the default threshold with a previously
    selected threshold.

    This function does not optimize thresholds.
    """

    return {
        "default": evaluate_predictions(
            y_true,
            y_probability,
            DEFAULT_THRESHOLD,
        ),

        "selected": evaluate_predictions(
            y_true,
            y_probability,
            selected_threshold,
        ),
    }


# =========================================================
# 7. TERMINAL REPORT
# =========================================================

def print_evaluation_report(
    results,
    title="EVALUATION RESULTS",
):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(f"Samples: {results['n_samples']:,}")
    print(f"Threshold: {results['threshold']:.6f}")

    print(
        f"Positive prevalence: "
        f"{results['positive_prevalence']:.4%}"
    )

    print("\nPERFORMANCE METRICS")
    print("-" * 70)

    for metric in METRICS:
        if metric not in ("tn", "fp", "fn", "tp"):
            print(
                f"{metric:<28}: "
                f"{results[metric]:.6f}"
            )

    print("\nCONFUSION MATRIX")
    print("-" * 70)

    print("                  Predicted 0   Predicted 1")

    print(
        f"Actual 0          "
        f"{results['tn']:>11,}   "
        f"{results['fp']:>11,}"
    )

    print(
        f"Actual 1          "
        f"{results['fn']:>11,}   "
        f"{results['tp']:>11,}"
    )


# =========================================================
# 8. SELF-TESTS
# =========================================================

def run_self_tests():
    print("=" * 70)
    print("SHARED EVALUATION INFRASTRUCTURE TEST")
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
    # Test 1: Known confusion matrix
    # -----------------------------------------------------

    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    probabilities = np.array([
        0.1, 0.2, 0.3, 0.8,
        0.4, 0.6, 0.7, 0.9,
    ])

    results = evaluate_predictions(
        y_true,
        probabilities,
        threshold=0.5,
    )

    print_evaluation_report(
        results,
        "KNOWN PREDICTION TEST",
    )

    print("\nMETRIC VALIDATION")
    print("-" * 70)

    check("True negatives correct", results["tn"] == 3)
    check("False positives correct", results["fp"] == 1)
    check("False negatives correct", results["fn"] == 1)
    check("True positives correct", results["tp"] == 3)

    for metric in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
    ):
        check(
            f"{metric} correct",
            np.isclose(results[metric], 0.75),
        )

    check(
        "False positive rate correct",
        np.isclose(
            results["false_positive_rate"],
            0.25,
        ),
    )

    check(
        "False negative rate correct",
        np.isclose(
            results["false_negative_rate"],
            0.25,
        ),
    )

    check(
        "Predicted positive rate correct",
        np.isclose(
            results["predicted_positive_rate"],
            0.50,
        ),
    )

    check(
        "Brier score correct",
        np.isclose(
            results["brier_score"],
            0.175,
        ),
    )

    check(
        "Average precision correct",
        np.isclose(
            results["average_precision"],
            (1 + 2/3 + 3/4 + 4/5) / 4,
        ),
    )

    check(
        "ROC-AUC correct",
        np.isclose(results["roc_auc"], 13/16),
    )

    check(
        "Confusion matrix total correct",
        sum(
            results[key]
            for key in ("tn", "fp", "fn", "tp")
        ) == len(y_true),
    )

    # -----------------------------------------------------
    # Test 2: Perfect predictions
    # -----------------------------------------------------

    perfect = evaluate_predictions(
        y_true,
        y_true.astype(float),
    )

    for metric in (
        "average_precision",
        "roc_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
    ):
        check(
            f"Perfect prediction: {metric}",
            np.isclose(perfect[metric], 1.0),
        )

    check(
        "Perfect prediction Brier score",
        np.isclose(perfect["brier_score"], 0.0),
    )

    # -----------------------------------------------------
    # Test 3: Constant probabilities
    # -----------------------------------------------------

    constant = evaluate_predictions(
        y_true,
        np.full(len(y_true), 0.1),
    )

    check(
        "Constant prediction AP equals prevalence",
        np.isclose(
            constant["average_precision"],
            y_true.mean(),
        ),
    )

    check(
        "Constant prediction ROC-AUC equals 0.5",
        np.isclose(constant["roc_auc"], 0.5),
    )

    check(
        "No positive predictions handled",
        constant["precision"] == 0
        and constant["recall"] == 0,
    )

    # -----------------------------------------------------
    # Test 4: Threshold comparison
    # -----------------------------------------------------

    comparison = compare_thresholds(
        y_true,
        probabilities,
        selected_threshold=0.3,
    )

    default = comparison["default"]
    selected = comparison["selected"]

    check(
        "AP independent of threshold",
        default["average_precision"]
        == selected["average_precision"],
    )

    check(
        "ROC-AUC independent of threshold",
        default["roc_auc"] == selected["roc_auc"],
    )

    check(
        "Brier score independent of threshold",
        default["brier_score"]
        == selected["brier_score"],
    )

    check(
        "Lower threshold increases or preserves recall",
        selected["recall"] >= default["recall"],
    )

    check(
        "Lower threshold increases positive predictions",
        selected["predicted_positive_rate"]
        > default["predicted_positive_rate"],
    )

    boundary = evaluate_predictions(
        np.array([0, 1]),
        np.array([0.5, 0.5]),
        threshold=0.5,
    )

    check(
        "Threshold equality predicts positive",
        boundary["fp"] == 1
        and boundary["tp"] == 1,
    )

    # -----------------------------------------------------
    # Test 5: Probability extraction without training
    # -----------------------------------------------------

    class MockEstimator:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.column_stack([
                probabilities,
                1 - probabilities,
            ])

    mock_X = np.zeros((len(y_true), 1))

    extracted = get_positive_class_probability(
        MockEstimator(),
        mock_X,
    )

    check(
        "Positive class column identified correctly",
        np.array_equal(extracted, probabilities),
    )

    mock_results = evaluate_model(
        MockEstimator(),
        mock_X,
        y_true,
    )

    check(
        "Model evaluation wrapper correct",
        mock_results == results,
    )

    # -----------------------------------------------------
    # Test 6: Invalid inputs
    # -----------------------------------------------------

    print("\nINVALID INPUT TESTS")
    print("-" * 70)

    expect_error(
        "Mismatched lengths rejected",
        lambda: evaluate_predictions(
            y_true,
            probabilities[:-1],
        ),
    )

    expect_error(
        "Empty arrays rejected",
        lambda: evaluate_predictions([], []),
    )

    expect_error(
        "Single-class target rejected",
        lambda: evaluate_predictions(
            np.zeros(8),
            probabilities,
        ),
    )

    expect_error(
        "Non-binary target rejected",
        lambda: evaluate_predictions(
            [0, 1, 2],
            [0.1, 0.5, 0.9],
        ),
    )

    expect_error(
        "NaN target rejected",
        lambda: evaluate_predictions(
            [0, 1, np.nan],
            [0.1, 0.5, 0.9],
        ),
    )

    expect_error(
        "NaN probability rejected",
        lambda: evaluate_predictions(
            [0, 1],
            [0.1, np.nan],
        ),
    )

    expect_error(
        "Infinite probability rejected",
        lambda: evaluate_predictions(
            [0, 1],
            [0.1, np.inf],
        ),
    )

    expect_error(
        "Negative probability rejected",
        lambda: evaluate_predictions(
            [0, 1],
            [-0.1, 0.8],
        ),
    )

    expect_error(
        "Probability above one rejected",
        lambda: evaluate_predictions(
            [0, 1],
            [0.1, 1.2],
        ),
    )

    expect_error(
        "Invalid threshold rejected",
        lambda: evaluate_predictions(
            y_true,
            probabilities,
            threshold=1.5,
        ),
    )

    expect_error(
        "NaN threshold rejected",
        lambda: evaluate_predictions(
            y_true,
            probabilities,
            threshold=np.nan,
        ),
    )

    expect_error(
        "Two-dimensional probability rejected",
        lambda: evaluate_predictions(
            y_true,
            probabilities.reshape(-1, 1),
        ),
    )

    expect_error(
        "Two-dimensional target rejected",
        lambda: evaluate_predictions(
            y_true.reshape(-1, 1),
            probabilities,
        ),
    )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    passed = sum(result for _, result in checks)
    failed = len(checks) - passed

    print("\n" + "=" * 70)
    print("EVALUATION TEST SUMMARY")
    print("=" * 70)

    print(f"Total checks: {len(checks)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print("Models trained: 0")
    print("Project datasets modified: 0")

    if failed:
        print("\nFailed checks:")

        for name, result in checks:
            if not result:
                print(f"- {name}")

        raise SystemExit(1)

    print("\nEVALUATION SELF-TEST COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    run_self_tests()
