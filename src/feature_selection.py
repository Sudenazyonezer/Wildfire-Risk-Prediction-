
"""
Train-only feature selection for wildfire risk prediction.

Fit on original training rows, before scaling,
sampling or PCA.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.utils.validation import check_is_fitted

from model_config import (
    CALENDAR_FEATURES,
    STATIC_FEATURES,
    FEATURE_SETS,
    FORBIDDEN_FEATURES,
    ROLLING_WINDOWS
)


# ============================================================
# CONFIGURATION
# ============================================================

PROTECTED = set(CALENDAR_FEATURES) | set(STATIC_FEATURES)

NEAR_CONSTANT_FEATURE = "precipitation_sum_roll_min_30"

NEAR_CONSTANT_THRESHOLD = 0.99

RTOL = 1e-6
ATOL = 1e-5


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_selection_inputs(X, y):

    if (
        not isinstance(X, pd.DataFrame)
        or X.empty
        or not X.columns.is_unique
    ):
        raise ValueError(
            "Expected nonempty DataFrame with unique columns"
        )

    if any(
        not isinstance(c, str)
        or c in FORBIDDEN_FEATURES
        for c in X.columns
    ):
        raise ValueError(
            "Invalid or forbidden feature"
        )

    if not all(
        pd.api.types.is_numeric_dtype(t)
        for t in X.dtypes
    ):
        raise ValueError(
            "Features must be numeric"
        )

    if not all(
        np.isfinite(
            X[c].to_numpy(dtype=np.float64)
        ).all()
        for c in X
    ):
        raise ValueError(
            "Nonfinite features"
        )

    if isinstance(y, pd.Series):

        if not X.index.equals(y.index):
            raise ValueError(
                "Target index mismatch"
            )

    y = np.asarray(y)

    if (
        y.ndim != 1
        or len(y) != len(X)
        or set(np.unique(y)) != {0, 1}
    ):
        raise ValueError(
            "Expected aligned binary target "
            "with both classes"
        )

    return y.astype(np.int8)


# ============================================================
# MATHEMATICAL REDUNDANCY
# ============================================================

def analyze_mathematical_redundancy(X):

    records = []

    for w in ROLLING_WINDOWS:

        mean = (
            f"evapotranspiration_et0"
            f"_roll_mean_{w}"
        )

        total = (
            f"evapotranspiration_et0"
            f"_roll_sum_{w}"
        )

        if mean not in X or total not in X:
            raise ValueError(
                f"Missing ET0 pair for window {w}"
            )

        match = np.isclose(
            X[total].to_numpy(dtype=np.float64),
            X[mean].to_numpy(dtype=np.float64) * w,
            rtol=RTOL,
            atol=ATOL
        )

        records.append({
            "feature": total,
            "retained_feature": mean,
            "window": w,
            "compared_rows": len(X),
            "mismatching_rows": int((~match).sum()),
            "verified": bool(match.all())
        })

    return pd.DataFrame(records)


# ============================================================
# NEAR-CONSTANT FEATURE ANALYSIS
# ============================================================

def analyze_near_constant(X):

    records = []

    for feature in X:

        counts = X[feature].value_counts()

        mode_frequency = float(
            counts.iloc[0] / len(X)
        )

        records.append({
            "feature": feature,
            "mode_frequency": mode_frequency
        })

    return pd.DataFrame(records)


# ============================================================
# TRAINING-ONLY FEATURE SCORES
# ============================================================

def calculate_feature_scores(X, y):

    records = []

    for feature in X:

        values = X[feature].to_numpy(
            dtype=np.float64
        )

        auc = float(
            roc_auc_score(y, values)
        )

        direction = 1 if auc >= 0.5 else -1

        average_precision = float(
            average_precision_score(
                y,
                direction * values
            )
        )

        records.append({
            "feature": feature,
            "raw_roc_auc": auc,
            "direction": direction,
            "average_precision": average_precision
        })

    return pd.DataFrame(
        records
    ).set_index("feature")


# ============================================================
# PEARSON CORRELATION
# ============================================================

def calculate_correlation(X):

    # Constant columns have undefined Pearson
    # correlation and are handled separately.

    values = X.to_numpy(
        dtype=np.float64,
        copy=True
    )

    values -= values.mean(axis=0)

    norms = np.sqrt(
        np.einsum(
            "ij,ij->j",
            values,
            values
        )
    )

    if (norms == 0).any():
        raise ValueError(
            "Constant feature in correlation candidates"
        )

    values /= norms

    matrix = np.clip(
        values.T @ values,
        -1,
        1
    )

    np.fill_diagonal(matrix, 1)

    return pd.DataFrame(
        matrix,
        index=X.columns,
        columns=X.columns
    )


# ============================================================
# GREEDY CORRELATION FEATURE SELECTION
# ============================================================

def select_correlation_features(
    candidates,
    correlation,
    scores,
    threshold
):

    dynamic = [
        feature
        for feature in candidates
        if feature not in PROTECTED
    ]

    selected = []
    records = []

    ordered = sorted(
        dynamic,
        key=lambda feature: (
            -scores.loc[
                feature,
                "average_precision"
            ],
            feature
        )
    )

    for feature in ordered:

        conflicts = [
            retained
            for retained in selected
            if abs(
                correlation.loc[
                    feature,
                    retained
                ]
            ) >= threshold
        ]

        if conflicts:

            representative = max(
                conflicts,
                key=lambda retained: abs(
                    correlation.loc[
                        feature,
                        retained
                    ]
                )
            )

            records.append({
                "feature": feature,
                "retained_feature": representative,
                "reason": "high_absolute_pearson",
                "absolute_correlation": float(
                    abs(
                        correlation.loc[
                            feature,
                            representative
                        ]
                    )
                )
            })

        else:

            selected.append(feature)

    retained_set = set(selected) | PROTECTED

    selected_features = [
        feature
        for feature in candidates
        if feature in retained_set
    ]

    return selected_features, records


# ============================================================
# BUILD FEATURE SETS
# ============================================================

def build_feature_sets(
    X,
    y,
    *,
    include_correlation=True
):

    y = validate_selection_inputs(X, y)

    features = list(X.columns)

    if (
        len(features) != 180
        or not PROTECTED.issubset(features)
    ):
        raise ValueError(
            "Selection requires original "
            "full 180-feature schema"
        )

    # --------------------------------------------------------
    # MATHEMATICAL REDUNDANCY
    # --------------------------------------------------------

    mathematical_report = (
        analyze_mathematical_redundancy(X)
    )

    if not mathematical_report["verified"].all():

        raise ValueError(
            "ET0 identity failed; "
            "investigate data before selection"
        )

    mathematical_remove = set(
        mathematical_report["feature"]
    )

    # --------------------------------------------------------
    # NEAR-CONSTANT ANALYSIS
    # --------------------------------------------------------

    near_constant_report = analyze_near_constant(X)

    mode = near_constant_report.set_index(
        "feature"
    )["mode_frequency"]

    if NEAR_CONSTANT_FEATURE not in mode:

        raise ValueError(
            "Missing precipitation feature"
        )

    near_constant_remove = set()

    if (
        mode[NEAR_CONSTANT_FEATURE]
        >= NEAR_CONSTANT_THRESHOLD
    ):

        near_constant_remove.add(
            NEAR_CONSTANT_FEATURE
        )

    basic_remove = (
        mathematical_remove
        | near_constant_remove
    )

    # --------------------------------------------------------
    # STRUCTURAL FEATURE SETS
    # --------------------------------------------------------

    dynamic = [
        feature
        for feature in features
        if feature not in PROTECTED
    ]

    feature_sets = {

        "full": features.copy(),

        "mathematical_reduced": [
            feature
            for feature in features
            if feature not in mathematical_remove
        ],

        "basic_reduced": [
            feature
            for feature in features
            if feature not in basic_remove
        ],

        "dynamic_only": dynamic,

        "dynamic_reduced": [
            feature
            for feature in dynamic
            if feature not in basic_remove
        ],

        "calendar_only": [
            feature
            for feature in features
            if feature in CALENDAR_FEATURES
        ],

        "elevation_only": [
            feature
            for feature in features
            if feature in STATIC_FEATURES
        ],

        "calendar_elevation": [
            feature
            for feature in features
            if feature in PROTECTED
        ],

        "without_elevation": [
            feature
            for feature in features
            if feature not in STATIC_FEATURES
        ]
    }

    # --------------------------------------------------------
    # CORRELATION-BASED FEATURE SETS
    # --------------------------------------------------------

    removal_logs = {}

    scores = pd.DataFrame()

    if include_correlation:

        candidates = feature_sets[
            "basic_reduced"
        ]

        constants = {
            feature
            for feature in candidates
            if feature not in PROTECTED
            and mode[feature] == 1
        }

        candidates = [
            feature
            for feature in candidates
            if feature not in constants
        ]

        dynamic_candidates = [
            feature
            for feature in candidates
            if feature not in PROTECTED
        ]

        scores = calculate_feature_scores(
            X[dynamic_candidates],
            y
        )

        correlation = calculate_correlation(
            X[dynamic_candidates]
        )

        for threshold in (0.95, 0.99):

            name = (
                f"correlation_reduced_"
                f"{round(threshold * 100)}"
            )

            selected, removal_log = (
                select_correlation_features(
                    candidates,
                    correlation,
                    scores,
                    threshold
                )
            )

            feature_sets[name] = selected

            removal_logs[name] = removal_log

            removal_logs[name].extend(
                {
                    "feature": feature,
                    "reason": "constant_in_training"
                }
                for feature in sorted(constants)
            )

    # --------------------------------------------------------
    # AUDIT INFORMATION
    # --------------------------------------------------------

    audit = {
        "mathematical": mathematical_report,
        "near_constant": near_constant_report,
        "scores": scores,
        "correlation_removals": removal_logs
    }

    return feature_sets, audit


# ============================================================
# SCIKIT-LEARN COMPATIBLE FEATURE SELECTOR
# ============================================================

class FoldFeatureSelector(
    TransformerMixin,
    BaseEstimator
):

    """
    Cloneable feature selector.

    Fit only on original, unsampled training
    or CV training data.
    """

    def __init__(
        self,
        feature_set="full",
        split="cv_train"
    ):

        self.feature_set = feature_set
        self.split = split

    # --------------------------------------------------------
    # FIT
    # --------------------------------------------------------

    def fit(self, X, y):

        if self.split not in (
            "train",
            "cv_train"
        ):

            raise ValueError(
                "Feature selection fit allowed "
                "only on training data"
            )

        if self.feature_set not in FEATURE_SETS:

            raise ValueError(
                "Unknown feature set"
            )

        feature_sets, audit = build_feature_sets(
            X,
            y,
            include_correlation=(
                self.feature_set.startswith(
                    "correlation_reduced_"
                )
            )
        )

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = len(X.columns)

        self.selected_features_ = feature_sets[
            self.feature_set
        ]

        self.removed_features_ = [
            feature
            for feature in X
            if feature not in self.selected_features_
        ]

        self.audit_ = audit

        return self

    # --------------------------------------------------------
    # TRANSFORM
    # --------------------------------------------------------

    def transform(self, X):

        check_is_fitted(
            self,
            "selected_features_"
        )

        if (
            not isinstance(X, pd.DataFrame)
            or list(X.columns)
            != list(self.feature_names_in_)
        ):

            raise ValueError(
                "Input schema differs "
                "from fitted schema"
            )

        return X.loc[
            :,
            self.selected_features_
        ].copy()

    # --------------------------------------------------------
    # GET SELECTED FEATURE NAMES
    # --------------------------------------------------------

    def get_feature_names_out(
        self,
        input_features=None
    ):

        check_is_fitted(
            self,
            "selected_features_"
        )

        if input_features is not None:

            if (
                list(input_features)
                != list(self.feature_names_in_)
            ):

                raise ValueError(
                    "Input schema mismatch"
                )

        return np.asarray(
            self.selected_features_,
            dtype=object
        )
