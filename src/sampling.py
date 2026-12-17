"""
sampling.py - shared resampling module for the whole team (A4 and every model pipeline)

RULES (agreed by the team)
  1. Sampling is applied to TRAIN data only.
  2. With cross-validation it is applied separately inside every training fold.
  3. Validation and test data are NEVER resampled (and never used to fit anything here).
  4. Everybody uses the same RANDOM_STATE and SAMPLING_RATIO so results are comparable.
  5. Distance-based methods (SMOTE, Borderline-SMOTE, ADASYN) scale the features first.

Install
    pip install imbalanced-learn scikit-learn
    (if numpy errors come back afterwards:  pip install "numpy==1.26.4")

Methods (use these names everywhere)
    "none"              no resampling
    "ros"               Random Oversampling
    "rus"               Random Undersampling
    "smote"             SMOTE
    "borderline_smote"  Borderline-SMOTE
    "adasyn"            ADASYN

SAMPLING_RATIO means: (number of fire rows) / (number of non-fire rows) AFTER resampling,
the same definition for every method.
  - oversamplers add fire rows until the ratio is reached
  - rus removes non-fire rows until the ratio is reached
  - if the data already has a ratio >= SAMPLING_RATIO nothing is changed
    (our train set is already at ~0.115, so use a value clearly above it, e.g. 0.5)
ADASYN and Borderline-SMOTE reach the target only approximately (this is how they work).

USAGE 1 - inside a model pipeline (recommended, also correct for cross-validation)
    from sampling import make_pipeline
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score
    from lightgbm import LGBMClassifier

    pipe = make_pipeline(LGBMClassifier(), method="smote")
    pipe.fit(X_train, y_train)                 # scaling + SMOTE happen on train only
    proba = pipe.predict_proba(X_val)[:, 1]    # validation / test are NOT resampled

    cv = TimeSeriesSplit(n_splits=5, gap=7)    # gap >= your prediction horizon
    cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision")
    # the pipeline re-fits scaler + sampler inside each training fold automatically

USAGE 2 - manual (when you need the resampled arrays themselves)
    from sampling import resample_train
    X_res, y_res = resample_train(X_train, y_train, method="adasyn")
    model.fit(X_res, y_res)
    # X_res is returned in ORIGINAL units (not scaled), so SHAP plots stay readable.

NOTES
  - SMOTE-type methods cannot handle NaN: impute first (fit the imputer on train only).
  - SMOTE-type methods interpolate between rows, so one-hot / binary columns can get
    fractional values. Prefer numeric / cyclic features, or round them after resampling.
  - Borderline-SMOTE and ADASYN search neighbours in the whole train set, so they are
    slow on very large data. Test on a sample first.
"""

from collections import Counter

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import RobustScaler, StandardScaler

# --------------------------------------------------------------------------
# Team-wide settings: change here ONLY if the whole team agrees
# --------------------------------------------------------------------------
RANDOM_STATE = 42
# fire rows / non-fire rows after resampling (team decision!).
# The real train ratio is ~0.115 (59,388 / 514,887), so this MUST be above 0.115,
# otherwise nothing is resampled. 0.5 = fire rows become one third of the data.
SAMPLING_RATIO = 0.5
K_NEIGHBORS = 5

METHODS = ("none", "ros", "rus", "smote", "borderline_smote", "adasyn")
DISTANCE_BASED = {"smote", "borderline_smote", "adasyn"}  # scaled before sampling


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def class_counts(y) -> dict:
    """Class counts, e.g. {0: 950000, 1: 12000}. Handy for logging."""
    return dict(sorted(Counter(np.asarray(y).tolist()).items()))


def scale_pos_weight(y) -> float:
    """n_negative / n_positive, for the class-weight experiments (XGBoost etc.)."""
    c = class_counts(y)
    return c[0] / c[1]


def _ratio_strategy(ratio: float, kind: str):
    """
    sampling_strategy callable giving every method the same meaning of `ratio`
    (minority / majority after resampling). Never asks for fewer minority rows
    (oversampling) or more majority rows (undersampling) than exist.
    """

    def strategy(y):
        counts = Counter(np.asarray(y).tolist())
        minority = min(counts, key=counts.get)
        majority = max(counts, key=counts.get)
        n_min, n_maj = counts[minority], counts[majority]
        if kind == "over":
            return {minority: max(n_min, int(round(ratio * n_maj)))}
        return {majority: min(n_maj, int(round(n_min / ratio)))}

    return strategy


def _check_method(method: str) -> str:
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose one of {METHODS}")
    return method


# --------------------------------------------------------------------------
# Sampler factory
# --------------------------------------------------------------------------
def get_sampler(method, ratio=None, random_state=None, k_neighbors=None, y=None):
    """
    Return an imbalanced-learn sampler (or None for "none").
    If `y` is given, k_neighbors is reduced automatically when there are very
    few fire rows (e.g. small CV folds).
    """
    method = _check_method(method)
    if method == "none":
        return None

    ratio = SAMPLING_RATIO if ratio is None else ratio
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    random_state = RANDOM_STATE if random_state is None else random_state
    k = K_NEIGHBORS if k_neighbors is None else k_neighbors

    if y is not None and method in DISTANCE_BASED:
        n_min = min(class_counts(y).values())
        if n_min < 2:
            raise ValueError(f"Only {n_min} minority rows, {method} needs at least 2.")
        k = min(k, n_min - 1)

    over = _ratio_strategy(ratio, "over")
    if method == "ros":
        return RandomOverSampler(sampling_strategy=over, random_state=random_state)
    if method == "rus":
        return RandomUnderSampler(
            sampling_strategy=_ratio_strategy(ratio, "under"), random_state=random_state
        )
    if method == "smote":
        return SMOTE(sampling_strategy=over, random_state=random_state, k_neighbors=k)
    if method == "borderline_smote":
        return BorderlineSMOTE(
            sampling_strategy=over, random_state=random_state, k_neighbors=k, m_neighbors=10
        )
    return ADASYN(sampling_strategy=over, random_state=random_state, n_neighbors=k)


def _make_scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    raise ValueError("scaler must be 'standard' or 'robust'")


# --------------------------------------------------------------------------
# USAGE 1: pipeline
# --------------------------------------------------------------------------
def make_pipeline(
    model,
    method="none",
    scale=None,
    scaler="standard",
    ratio=None,
    random_state=None,
    k_neighbors=None,
):
    """
    imblearn Pipeline:  [scaler] -> [sampler] -> model

    The sampler only acts during fit(), so predict / predict_proba / validation /
    test data are never resampled. In cross-validation the whole pipeline is
    re-fitted on each training fold.

    scale=None  -> scale only for SMOTE, Borderline-SMOTE and ADASYN.
    scale=True  -> always scale (use for Logistic Regression, SVM, MLP).
    scale=False -> never scale.
    The fitted model is available as pipe.named_steps["model"].
    """
    method = _check_method(method)
    if scale is None:
        scale = method in DISTANCE_BASED

    steps = []
    if scale:
        steps.append(("scaler", _make_scaler(scaler)))
    sampler = get_sampler(method, ratio, random_state, k_neighbors)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return Pipeline(steps)


# --------------------------------------------------------------------------
# USAGE 2: manual resampling of the training set
# --------------------------------------------------------------------------
def resample_train(
    X_train,
    y_train,
    method,
    scale=None,
    scaler="standard",
    ratio=None,
    random_state=None,
    k_neighbors=None,
):
    """
    Resample the TRAIN set only. Returns (X_res, y_res) in ORIGINAL units
    (the scaler is only used internally to find neighbours, then undone).
    A DataFrame in gives a DataFrame out (same columns).
    """
    method = _check_method(method)
    columns = X_train.columns if isinstance(X_train, pd.DataFrame) else None
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train)

    if method in DISTANCE_BASED and np.isnan(X).any():
        raise ValueError(f"{method} cannot handle NaN. Impute first (fit on train only).")

    sampler = get_sampler(method, ratio, random_state, k_neighbors, y=y)
    if sampler is None:
        return X_train, y_train

    if scale is None:
        scale = method in DISTANCE_BASED

    sc = None
    if scale:
        sc = _make_scaler(scaler)
        X = sc.fit_transform(X)

    X_res, y_res = sampler.fit_resample(X, y)
    if len(y_res) == len(y):
        warnings.warn(
            f"{method}: nothing was resampled. The sampling ratio "
            f"({SAMPLING_RATIO if ratio is None else ratio}) is not above the current "
            f"minority/majority ratio of the data."
        )

    if sc is not None:
        X_res = sc.inverse_transform(X_res)
    if columns is not None:
        X_res = pd.DataFrame(X_res, columns=columns)
    return X_res, y_res


# --------------------------------------------------------------------------
# Self-test:  python sampling.py
# --------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score

    X, y = make_classification(
        n_samples=30000, n_features=12, n_informative=6, weights=[0.98, 0.02],
        flip_y=0.01, random_state=0,
    )
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    X_tr, y_tr, X_va, y_va = X[:20000], y[:20000], X[20000:], y[20000:]
    print("train counts:", class_counts(y_tr), "| scale_pos_weight:", round(scale_pos_weight(y_tr), 1))

    for m in METHODS:
        X_res, y_res = resample_train(X_tr, y_tr, m)
        c = class_counts(y_res)
        print(f"{m:17s} -> {c}  ratio={c[1] / c[0]:.3f}  rows={len(y_res)}")

    print("\nPipeline checks (fit on train, evaluate on untouched validation):")
    for m in METHODS:
        pipe = make_pipeline(HistGradientBoostingClassifier(max_iter=30, random_state=0), m)
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_va)[:, 1]
        assert len(proba) == len(X_va), "validation must not be resampled"
        if "scaler" in pipe.named_steps:
            # scaler must be fitted on TRAIN only
            assert np.allclose(pipe.named_steps["scaler"].mean_, X_tr.mean().values)
        cv = TimeSeriesSplit(n_splits=3, gap=7)
        cvs = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="average_precision")
        print(f"{m:17s} val PR-AUC={average_precision_score(y_va, proba):.3f}  CV PR-AUC={cvs.mean():.3f}")
    print("\nAll checks passed.")
