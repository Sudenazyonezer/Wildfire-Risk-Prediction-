
"""
Shared sampling infrastructure for Wildfire Risk Prediction.

Sampling must only be applied to training data or CV training folds.
Validation and test distributions must remain unchanged.

Running this module performs synthetic-data tests only.
No project datasets are modified and no models are trained.
"""

from collections import Counter
from numbers import Real

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA

from imblearn.over_sampling import (
    RandomOverSampler,
    SMOTE,
    BorderlineSMOTE,
    ADASYN,
)
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

from model_config import (
    RANDOM_STATE,
    SAMPLING_METHODS,
    SAMPLING_RATIOS,
    DEFAULT_SAMPLING_RATIO,
    K_NEIGHBORS,
    M_NEIGHBORS,
    SYNTHETIC_SAMPLING_METHODS,
    SYNTHETIC_EXCLUDED_FEATURES,
    FORBIDDEN_FEATURES,
    SCALING_METHODS,
    PCA_VARIANCE_TARGETS,
)


# =========================================================
# 1. VALIDATION
# =========================================================

ALLOWED_TRAINING_SPLITS = (
    "train",
    "cv_train",
)


def validate_split(split):
    if split not in ALLOWED_TRAINING_SPLITS:
        raise ValueError(
            f"Sampling is not allowed for split: {split}. "
            "Only train and cv_train are supported."
        )


def validate_sampling_config(method, ratio):
    if method not in SAMPLING_METHODS:
        raise ValueError(
            f"Unknown sampling method: {method}"
        )

    if method == "none":
        return

    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, Real)
        or ratio not in SAMPLING_RATIOS
    ):
        raise ValueError(
            f"Invalid sampling ratio: {ratio}. "
            f"Allowed ratios: {SAMPLING_RATIOS}"
        )


def validate_target(y):
    y_array = np.asarray(y)

    if y_array.ndim != 1:
        raise ValueError("Target must be one-dimensional.")

    if len(y_array) == 0:
        raise ValueError("Target is empty.")

    if pd.isna(y_array).any():
        raise ValueError("Target contains missing values.")

    unique_classes = set(np.unique(y_array))

    if unique_classes != {0, 1}:
        raise ValueError(
            "Target must contain both binary classes: 0 and 1."
        )

    return y_array.astype(np.int8)


def validate_features(X, method="none"):
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "X must be a pandas DataFrame "
            "to preserve feature names."
        )

    if X.empty:
        raise ValueError("Feature matrix is empty.")

    if X.columns.duplicated().any():
        raise ValueError("Duplicate feature names detected.")

    forbidden = set(X.columns).intersection(
        FORBIDDEN_FEATURES
    )

    if forbidden:
        raise ValueError(
            f"Forbidden features detected: {sorted(forbidden)}"
        )

    if method in SYNTHETIC_SAMPLING_METHODS:
        excluded = set(X.columns).intersection(
            SYNTHETIC_EXCLUDED_FEATURES
        )

        if excluded:
            raise ValueError(
                "Synthetic sampling requires a dynamic-only "
                f"feature set. Excluded features: {sorted(excluded)}"
            )

    non_numeric = [
        column
        for column in X.columns
        if not pd.api.types.is_numeric_dtype(X[column])
    ]

    if non_numeric:
        raise ValueError(
            f"Non-numeric features: {non_numeric}"
        )

    values = X.to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError(
            "Features contain NaN or infinite values."
        )

    return X


def validate_training_data(X, y, method, split):
    validate_split(split)
    validate_features(X, method)

    y_array = validate_target(y)

    if len(X) != len(y_array):
        raise ValueError("X and y lengths do not match.")

    if isinstance(y, pd.Series):
        if not X.index.equals(y.index):
            raise ValueError(
                "X and y indexes are not aligned."
            )

    return X, y_array


# =========================================================
# 2. CLASS DISTRIBUTION
# =========================================================

def get_class_distribution(y):
    y_array = validate_target(y)
    counts = Counter(y_array)

    negative = int(counts[0])
    positive = int(counts[1])
    total = negative + positive

    return {
        "total_rows": total,
        "negative_count": negative,
        "positive_count": positive,
        "negative_percentage": 100 * negative / total,
        "positive_percentage": 100 * positive / total,
        "positive_negative_ratio": positive / negative,
        "imbalance_ratio": negative / positive,
    }


# =========================================================
# 3. SAMPLING STRATEGY
# =========================================================

class RatioStrategy:
    """
    Callable sampling strategy.

    Ratio means positive / negative after sampling.
    Class 1 is explicitly treated as the minority class.
    """

    def __init__(self, method, ratio):
        self.method = method
        self.ratio = ratio

    def __call__(self, y):
        distribution = get_class_distribution(y)

        negative = distribution["negative_count"]
        positive = distribution["positive_count"]

        if positive >= negative:
            raise ValueError(
                "Sampling expects class 1 to be the minority."
            )

        current_ratio = positive / negative

        if self.ratio <= current_ratio:
            raise ValueError(
                f"Requested ratio {self.ratio:.4f} "
                f"must exceed current ratio {current_ratio:.4f}."
            )

        if self.method == "rus":
            target_negative = int(
                np.floor(positive / self.ratio)
            )

            return {0: target_negative}

        target_positive = int(
            np.ceil(negative * self.ratio)
        )

        return {1: target_positive}


# =========================================================
# 4. SCALER FACTORY
# =========================================================

def get_scaler(method="standard"):
    if method not in SCALING_METHODS:
        raise ValueError(
            f"Unknown scaling method: {method}"
        )

    if method == "none":
        return None

    if method == "standard":
        return StandardScaler()

    if method == "robust":
        return RobustScaler()


# =========================================================
# 5. SAMPLER FACTORY
# =========================================================

def get_sampler(
    method="none",
    ratio=DEFAULT_SAMPLING_RATIO,
    random_state=RANDOM_STATE,
    y=None,
):
    validate_sampling_config(method, ratio)

    if method == "none":
        return None

    strategy = RatioStrategy(method, ratio)

    k_neighbors = K_NEIGHBORS
    m_neighbors = M_NEIGHBORS

    if y is not None:
        distribution = get_class_distribution(y)

        # Validate ratio and minority-class assumptions.
        strategy(y)

        if method in SYNTHETIC_SAMPLING_METHODS:
            positive = distribution["positive_count"]

            if positive < 2:
                raise ValueError(
                    "Synthetic sampling requires at least "
                    "two positive training samples."
                )

            k_neighbors = min(
                K_NEIGHBORS,
                positive - 1,
            )

            m_neighbors = min(
                M_NEIGHBORS,
                distribution["total_rows"] - 1,
            )

    common_params = {
        "sampling_strategy": strategy,
        "random_state": random_state,
    }

    if method == "ros":
        return RandomOverSampler(**common_params)

    if method == "rus":
        return RandomUnderSampler(**common_params)

    if method == "smote":
        return SMOTE(
            **common_params,
            k_neighbors=k_neighbors,
        )

    if method == "borderline_smote":
        return BorderlineSMOTE(
            **common_params,
            k_neighbors=k_neighbors,
            m_neighbors=m_neighbors,
            kind="borderline-1",
        )

    if method == "adasyn":
        return ADASYN(
            **common_params,
            n_neighbors=k_neighbors,
        )

    raise ValueError(f"Unsupported method: {method}")


# =========================================================
# 6. SAMPLING REPORT
# =========================================================

def build_sampling_report(
    before,
    after,
    method,
    ratio,
    scaler,
    split,
    random_state,
):
    return {
        "sampling_method": method,
        "requested_ratio": (
            None if method == "none" else ratio
        ),
        "actual_ratio": after["positive_negative_ratio"],
        "scaler": scaler,
        "split": split,
        "random_state": random_state,

        "rows_before": before["total_rows"],
        "rows_after": after["total_rows"],

        "negative_before": before["negative_count"],
        "negative_after": after["negative_count"],

        "positive_before": before["positive_count"],
        "positive_after": after["positive_count"],

        "positive_percentage_before": (
            before["positive_percentage"]
        ),
        "positive_percentage_after": (
            after["positive_percentage"]
        ),

        "imbalance_ratio_before": before["imbalance_ratio"],
        "imbalance_ratio_after": after["imbalance_ratio"],

        "rows_added": max(
            0,
            after["total_rows"] - before["total_rows"],
        ),

        "rows_removed": max(
            0,
            before["total_rows"] - after["total_rows"],
        ),

        "sampling_changed_distribution": (
            before["negative_count"] != after["negative_count"]
            or before["positive_count"] != after["positive_count"]
        ),
    }


# =========================================================
# 7. STANDALONE TRAINING RESAMPLING
# =========================================================

def resample_train(
    X,
    y,
    method="none",
    ratio=DEFAULT_SAMPLING_RATIO,
    scaler="standard",
    random_state=RANDOM_STATE,
    *,
    split,
):
    """
    Resample training data and return:

        X_resampled, y_resampled, report

    Synthetic sampling uses scaled feature space.
    Results are returned in the original feature scale.

    For actual model training, prefer a fold-safe pipeline.
    """

    validate_sampling_config(method, ratio)

    X, y_array = validate_training_data(
        X,
        y,
        method,
        split,
    )

    before = get_class_distribution(y_array)

    if method == "none":
        report = build_sampling_report(
            before,
            before,
            method,
            ratio,
            "none",
            split,
            random_state,
        )

        return (
            X.copy().reset_index(drop=True),
            pd.Series(y_array, name="fire_detected"),
            report,
        )

    sampler = get_sampler(
        method=method,
        ratio=ratio,
        random_state=random_state,
        y=y_array,
    )

    fitted_scaler = None
    actual_scaler = "none"

    if method in SYNTHETIC_SAMPLING_METHODS:
        if scaler == "none":
            raise ValueError(
                "Synthetic sampling requires scaling."
            )

        fitted_scaler = get_scaler(scaler)
        actual_scaler = scaler

        X_input = fitted_scaler.fit_transform(
            X.to_numpy(dtype=np.float32)
        )

    else:
        X_input = X

    X_resampled, y_resampled = sampler.fit_resample(
        X_input,
        y_array,
    )

    if fitted_scaler is not None:
        X_resampled = fitted_scaler.inverse_transform(
            X_resampled
        )

    X_resampled = pd.DataFrame(
        X_resampled,
        columns=X.columns,
    ).reset_index(drop=True)

    y_resampled = pd.Series(
        np.asarray(y_resampled, dtype=np.int8),
        name="fire_detected",
    )

    validate_features(X_resampled, method)

    after = get_class_distribution(y_resampled)

    report = build_sampling_report(
        before,
        after,
        method,
        ratio,
        actual_scaler,
        split,
        random_state,
    )

    if not report["sampling_changed_distribution"]:
        raise RuntimeError(
            f"{method} did not change the class distribution."
        )

    return X_resampled, y_resampled, report


# =========================================================
# 8. PIPELINE VALIDATION GUARD
# =========================================================

from sklearn.base import BaseEstimator, TransformerMixin


class TrainingFeatureGuard(
    BaseEstimator,
    TransformerMixin,
):
    def __init__(self, method="none"):
        self.method = method

    def fit(self, X, y=None):
        validate_features(X, self.method)

        if y is not None:
            validate_target(y)

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object,
        )

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):
        validate_features(X, self.method)

        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError(
                "Feature names or order changed."
            )

        return X


# =========================================================
# 9. LOGGED SAMPLER
# =========================================================

class LoggedSampler(BaseEstimator):
    """
    Pipeline-compatible sampler that records actual
    class counts from each fit_resample call.
    """

    def __init__(
        self,
        method="ros",
        ratio=DEFAULT_SAMPLING_RATIO,
        random_state=RANDOM_STATE,
        scaler="none",
    ):
        self.method = method
        self.ratio = ratio
        self.random_state = random_state
        self.scaler = scaler

    def fit_resample(self, X, y):
        before = get_class_distribution(y)

        self.sampler_ = get_sampler(
            method=self.method,
            ratio=self.ratio,
            random_state=self.random_state,
            y=y,
        )

        X_resampled, y_resampled = (
            self.sampler_.fit_resample(X, y)
        )

        after = get_class_distribution(y_resampled)

        self.sampling_report_ = build_sampling_report(
            before,
            after,
            self.method,
            self.ratio,
            self.scaler,
            "pipeline_fit",
            self.random_state,
        )

        if not self.sampling_report_[
            "sampling_changed_distribution"
        ]:
            raise RuntimeError(
                "Sampler did not change class distribution."
            )

        return X_resampled, y_resampled


# =========================================================
# 10. MODEL PIPELINE FACTORY
# =========================================================

def make_pipeline(
    estimator,
    method="none",
    ratio=DEFAULT_SAMPLING_RATIO,
    scaler="none",
    pca_variance=None,
    random_state=RANDOM_STATE,
    *,
    split,
):
    """
    Pipeline order:

        Feature validation
        -> Scaling
        -> Sampling
        -> PCA
        -> Estimator

    This function only constructs a pipeline.
    It does not fit or train anything.
    """

    validate_split(split)
    validate_sampling_config(method, ratio)

    if scaler not in SCALING_METHODS:
        raise ValueError(f"Invalid scaler: {scaler}")

    if method in SYNTHETIC_SAMPLING_METHODS:
        if scaler == "none":
            scaler = "standard"

    if pca_variance is not None:
        if pca_variance not in PCA_VARIANCE_TARGETS:
            raise ValueError(
                f"Invalid PCA variance: {pca_variance}"
            )

        if scaler == "none":
            scaler = "standard"

    steps = [
        ("feature_guard", TrainingFeatureGuard(method)),
    ]

    scaler_object = get_scaler(scaler)

    if scaler_object is not None:
        steps.append(("scaler", scaler_object))

    if method != "none":
        steps.append(
            (
                "sampler",
                LoggedSampler(
                    method=method,
                    ratio=ratio,
                    random_state=random_state,
                    scaler=scaler,
                ),
            )
        )

    if pca_variance is not None:
        steps.append(
            (
                "pca",
                PCA(
                    n_components=pca_variance,
                    svd_solver="full",
                    random_state=random_state,
                ),
            )
        )

    steps.append(("model", estimator))

    return Pipeline(steps)


# =========================================================
# 11. CLASS WEIGHT HELPERS
# =========================================================

def get_balanced_class_weights(y):
    distribution = get_class_distribution(y)

    total = distribution["total_rows"]
    negative = distribution["negative_count"]
    positive = distribution["positive_count"]

    return {
        0: total / (2 * negative),
        1: total / (2 * positive),
    }


def get_scale_pos_weight(y):
    distribution = get_class_distribution(y)

    return (
        distribution["negative_count"]
        / distribution["positive_count"]
    )


# =========================================================
# 12. SYNTHETIC DATA SELF-TEST
# =========================================================

def run_self_tests():
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression

    print("=" * 70)
    print("SHARED SAMPLING INFRASTRUCTURE TEST")
    print("=" * 70)

    X_array, y = make_classification(
        n_samples=3000,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        weights=[0.90, 0.10],
        class_sep=0.8,
        random_state=RANDOM_STATE,
    )

    X = pd.DataFrame(
        X_array,
        columns=[
            f"test_feature_{i}"
            for i in range(X_array.shape[1])
        ],
    )

    X_original = X.copy(deep=True)
    y_original = y.copy()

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

    print("\nORIGINAL CLASS DISTRIBUTION")
    print(get_class_distribution(y))

    print("\nSAMPLING METHOD TESTS")
    print("-" * 70)

    for method in SAMPLING_METHODS:

        ratios = (
            (DEFAULT_SAMPLING_RATIO,)
            if method == "none"
            else SAMPLING_RATIOS
        )

        for ratio in ratios:
            print(f"\nMethod: {method} | Ratio: {ratio}")

            try:
                X_res, y_res, report = resample_train(
                    X,
                    y,
                    method=method,
                    ratio=ratio,
                    split="train",
                )

                check(
                    "X and y lengths match",
                    len(X_res) == len(y_res),
                )

                check(
                    "Feature names preserved",
                    list(X_res.columns) == list(X.columns),
                )

                check(
                    "All values finite",
                    np.isfinite(X_res.to_numpy()).all(),
                )

                check(
                    "Binary target preserved",
                    set(y_res.unique()) == {0, 1},
                )

                before = get_class_distribution(y)
                after = get_class_distribution(y_res)

                if method == "none":
                    check(
                        "Original distribution preserved",
                        before == after,
                    )

                elif method == "rus":
                    check(
                        "Positive count preserved",
                        before["positive_count"]
                        == after["positive_count"],
                    )

                    check(
                        "Negative count reduced",
                        after["negative_count"]
                        < before["negative_count"],
                    )

                else:
                    check(
                        "Negative count preserved",
                        before["negative_count"]
                        == after["negative_count"],
                    )

                    check(
                        "Positive count increased",
                        after["positive_count"]
                        > before["positive_count"],
                    )

                if method not in ("none", "adasyn"):
                    check(
                        "Requested ratio achieved",
                        abs(
                            report["actual_ratio"] - ratio
                        ) <= 0.005,
                    )

                print(
                    f"Rows: {report['rows_before']} "
                    f"-> {report['rows_after']}"
                )

                print(
                    f"Negative: {report['negative_before']} "
                    f"-> {report['negative_after']}"
                )

                print(
                    f"Positive: {report['positive_before']} "
                    f"-> {report['positive_after']}"
                )

                print(
                    f"Actual ratio: "
                    f"{report['actual_ratio']:.6f}"
                )

            except Exception as error:
                check(
                    f"{method} ratio {ratio} completed",
                    False,
                )
                print(f"Error: {error}")

    print("\nSAFETY AND VALIDATION TESTS")
    print("-" * 70)

    expect_error(
        "Validation sampling rejected",
        lambda: resample_train(
            X, y,
            method="ros",
            split="validation",
        ),
    )

    expect_error(
        "Test sampling rejected",
        lambda: resample_train(
            X, y,
            method="ros",
            split="test",
        ),
    )

    expect_error(
        "Invalid ratio rejected",
        lambda: get_sampler("ros", ratio=1.5),
    )

    expect_error(
        "Invalid method rejected",
        lambda: get_sampler("unknown"),
    )

    expect_error(
        "Single-class target rejected",
        lambda: validate_target(np.zeros(len(y))),
    )

    expect_error(
        "Non-binary target rejected",
        lambda: validate_target(np.array([0, 1, 2])),
    )

    X_nan = X.copy()
    X_nan.iloc[0, 0] = np.nan

    expect_error(
        "NaN features rejected",
        lambda: validate_features(X_nan),
    )

    X_inf = X.copy()
    X_inf.iloc[0, 0] = np.inf

    expect_error(
        "Infinite features rejected",
        lambda: validate_features(X_inf),
    )

    X_calendar = X.assign(month=7)

    expect_error(
        "Calendar features rejected for SMOTE",
        lambda: validate_features(X_calendar, "smote"),
    )

    X_elevation = X.assign(elevation=500)

    expect_error(
        "Elevation rejected for ADASYN",
        lambda: validate_features(X_elevation, "adasyn"),
    )

    X_leakage = X.assign(fire_count=1)

    expect_error(
        "Direct leakage feature rejected",
        lambda: validate_features(X_leakage),
    )

    X_duplicate = X.copy()
    columns = list(X_duplicate.columns)
    columns[1] = columns[0]
    X_duplicate.columns = columns

    expect_error(
        "Duplicate feature names rejected",
        lambda: validate_features(X_duplicate),
    )

    expect_error(
        "Mismatched X and y lengths rejected",
        lambda: validate_training_data(
            X, y[:-1], "ros", "train"
        ),
    )

    print("\nPIPELINE CONSTRUCTION TESTS")
    print("-" * 70)

    # Estimator is instantiated but never fitted.
    estimator = LogisticRegression(
        random_state=RANDOM_STATE
    )

    pipeline = make_pipeline(
        estimator=estimator,
        method="smote",
        ratio=0.50,
        scaler="standard",
        pca_variance=0.95,
        split="train",
    )

    check(
        "Pipeline step order is correct",
        list(pipeline.named_steps) == [
            "feature_guard",
            "scaler",
            "sampler",
            "pca",
            "model",
        ],
    )

    expect_error(
        "Test pipeline construction rejected",
        lambda: make_pipeline(
            estimator=estimator,
            method="ros",
            split="test",
        ),
    )

    weights = get_balanced_class_weights(y)

    check(
        "Positive class receives higher weight",
        weights[1] > weights[0],
    )

    check(
        "Positive scale weight exceeds one",
        get_scale_pos_weight(y) > 1,
    )

    check(
        "Original X unchanged",
        X.equals(X_original),
    )

    check(
        "Original y unchanged",
        np.array_equal(y, y_original),
    )

    passed = sum(result for _, result in checks)
    failed = len(checks) - passed

    print("\n" + "=" * 70)
    print("SAMPLING TEST SUMMARY")
    print("=" * 70)

    print(f"Total checks: {len(checks)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print("Project datasets modified: 0")
    print("Models trained: 0")

    if failed:
        print("\nFailed checks:")

        for name, result in checks:
            if not result:
                print(f"- {name}")

        raise SystemExit(1)

    print("\nSAMPLING SELF-TEST COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    run_self_tests()
