
"""
Validate fold-specific feature selection.

- Five forecast horizons
- Four temporal folds per horizon
- Eleven feature sets
- Training-only feature selection
- No predictive model training
- No sampling, scaling or PCA
- No global validation or test access
"""

from pathlib import Path
import gc
import json
import time
import hashlib

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from model_config import (
    HORIZONS,
    FEATURE_SETS,
    CALENDAR_FEATURES,
    STATIC_FEATURES,
    FORBIDDEN_FEATURES,
    ROLLING_WINDOWS
)

from data_loader import load_dataset

from temporal_cv import (
    create_temporal_folds,
    validate_fold_targets
)

from feature_selection import (
    FoldFeatureSelector,
    build_feature_sets,
    validate_selection_inputs,
    NEAR_CONSTANT_FEATURE,
    NEAR_CONSTANT_THRESHOLD
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "Modeling"
    / "Pipeline_Validation"
    / "Feature_Selection_Validation"
)

FEATURE_SET_DIR = OUTPUT_DIR / "feature_sets"

PROTECTED = (
    set(CALENDAR_FEATURES)
    | set(STATIC_FEATURES)
)

DATA_DEPENDENT_SETS = (
    "basic_reduced",
    "dynamic_reduced",
    "correlation_reduced_95",
    "correlation_reduced_99"
)

EXPECTED_TRAIN_ROWS = {
    1: 99450,
    2: 218400,
    3: 337025,
    4: 455650
}

EXPECTED_VALIDATION_ROWS = {
    1: 109200,
    2: 108875,
    3: 108875,
    4: 108875
}

FIXED_COUNTS = {
    "full": 180,
    "mathematical_reduced": 176,
    "dynamic_only": 172,
    "calendar_only": 7,
    "elevation_only": 1,
    "calendar_elevation": 8,
    "without_elevation": 179
}

CHECKS = []
SUMMARIES = []
SELECTED_RECORDS = []
REMOVED_RECORDS = []
MATHEMATICAL_RECORDS = []
NEAR_CONSTANT_RECORDS = []
SCORE_RECORDS = []
PERFORMANCE_RECORDS = []


# ============================================================
# CHECK RECORDING
# ============================================================

def check(
    name,
    condition,
    *,
    horizon=None,
    fold_id=None,
    feature_set=None,
    details=""
):

    passed = bool(condition)

    CHECKS.append({
        "horizon": horizon,
        "fold_id": fold_id,
        "feature_set": feature_set,
        "check": name,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "details": str(details)
    })

    if not passed:

        print(
            f"[FAIL] H={horizon}, "
            f"Fold={fold_id}, "
            f"Set={feature_set}: "
            f"{name} | {details}"
        )

    return passed


def expect_error(name, function):

    try:

        function()

    except (ValueError, TypeError):

        check(name, True)

    else:

        check(
            name,
            False,
            details="Expected exception was not raised"
        )


# ============================================================
# DATA INTEGRITY
# ============================================================

def dataframe_hash(frame):

    hashed = pd.util.hash_pandas_object(
        frame,
        index=True
    ).to_numpy(dtype=np.uint64)

    digest = hashlib.sha256()

    digest.update(hashed.tobytes())

    digest.update(
        repr(list(frame.columns)).encode()
    )

    digest.update(
        repr(
            frame.dtypes.astype(str).tolist()
        ).encode()
    )

    return digest.hexdigest()


def series_hash(series):

    hashed = pd.util.hash_pandas_object(
        series,
        index=True
    ).to_numpy(dtype=np.uint64)

    return hashlib.sha256(
        hashed.tobytes()
    ).hexdigest()


# ============================================================
# SYNTHETIC INPUT VALIDATION
# ============================================================

def validate_invalid_inputs():

    print("\n" + "=" * 70)
    print("INVALID INPUT AND API VALIDATION")
    print("=" * 70)

    X = pd.DataFrame({
        "feature_a": [1.0, 2.0, 3.0, 4.0],
        "feature_b": [4.0, 3.0, 2.0, 1.0]
    })

    y = pd.Series([0, 1, 0, 1])

    check(
        "valid_binary_target",
        np.array_equal(
            validate_selection_inputs(X, y),
            y.to_numpy()
        )
    )

    expect_error(
        "reject_non_dataframe",
        lambda: validate_selection_inputs(
            X.to_numpy(),
            y
        )
    )

    expect_error(
        "reject_empty_dataframe",
        lambda: validate_selection_inputs(
            X.iloc[:0],
            y.iloc[:0]
        )
    )

    duplicate = X.copy()

    duplicate.columns = [
        "feature_a",
        "feature_a"
    ]

    expect_error(
        "reject_duplicate_columns",
        lambda: validate_selection_inputs(
            duplicate,
            y
        )
    )

    expect_error(
        "reject_target_length_mismatch",
        lambda: validate_selection_inputs(
            X,
            y.iloc[:3]
        )
    )

    expect_error(
        "reject_single_class_target",
        lambda: validate_selection_inputs(
            X,
            pd.Series([0, 0, 0, 0])
        )
    )

    expect_error(
        "reject_nonbinary_target",
        lambda: validate_selection_inputs(
            X,
            pd.Series([0, 1, 2, 0])
        )
    )

    expect_error(
        "reject_missing_target",
        lambda: validate_selection_inputs(
            X,
            pd.Series([0, 1, np.nan, 0])
        )
    )

    expect_error(
        "reject_two_dimensional_target",
        lambda: validate_selection_inputs(
            X,
            y.to_numpy().reshape(-1, 1)
        )
    )

    shifted_y = y.copy()

    shifted_y.index = [10, 11, 12, 13]

    expect_error(
        "reject_target_index_mismatch",
        lambda: validate_selection_inputs(
            X,
            shifted_y
        )
    )

    missing = X.copy()

    missing.iloc[0, 0] = np.nan

    expect_error(
        "reject_missing_feature",
        lambda: validate_selection_inputs(
            missing,
            y
        )
    )

    infinite = X.copy()

    infinite.iloc[0, 0] = np.inf

    expect_error(
        "reject_infinite_feature",
        lambda: validate_selection_inputs(
            infinite,
            y
        )
    )

    nonnumeric = X.copy()

    nonnumeric["feature_a"] = "invalid"

    expect_error(
        "reject_nonnumeric_feature",
        lambda: validate_selection_inputs(
            nonnumeric,
            y
        )
    )

    for forbidden in sorted(
        set(FORBIDDEN_FEATURES)
    ):

        bad = X.copy()

        bad[forbidden] = 1

        expect_error(
            f"reject_forbidden_{forbidden}",
            lambda bad=bad:
                validate_selection_inputs(bad, y)
        )

    for split in (
        "validation",
        "test",
        "cv_validation",
        "calibration",
        "threshold_validation"
    ):

        expect_error(
            f"reject_fit_on_{split}",
            lambda split=split:
                FoldFeatureSelector(
                    feature_set="full",
                    split=split
                ).fit(X, y)
        )

    expect_error(
        "reject_unknown_feature_set",
        lambda: FoldFeatureSelector(
            feature_set="unknown",
            split="cv_train"
        ).fit(X, y)
    )

    expect_error(
        "reject_incomplete_full_schema",
        lambda: build_feature_sets(X, y)
    )

    selector = FoldFeatureSelector(
        feature_set="basic_reduced",
        split="cv_train"
    )

    cloned = clone(selector)

    check(
        "sklearn_clone_compatible",
        cloned.get_params()
        == selector.get_params()
    )

    print("[DONE] Invalid input validation")


# ============================================================
# SYNTHETIC ALGORITHM VALIDATION
# ============================================================

def validate_synthetic_algorithms():

    from feature_selection import (
        calculate_feature_scores,
        calculate_correlation,
        select_correlation_features
    )

    print("\n" + "=" * 70)
    print("SYNTHETIC ALGORITHM VALIDATION")
    print("=" * 70)

    rng = np.random.default_rng(42)

    n = 1000

    y = np.tile([0, 1], n // 2)

    signal = y + rng.normal(
        0,
        0.15,
        n
    )

    X = pd.DataFrame({
        "signal": signal,
        "negative_signal": -signal,
        "duplicate_signal": signal.copy(),
        "independent": rng.normal(size=n)
    })

    scores = calculate_feature_scores(X, y)

    check(
        "positive_feature_direction",
        scores.loc["signal", "direction"] == 1
    )

    check(
        "negative_feature_direction",
        scores.loc[
            "negative_signal",
            "direction"
        ] == -1
    )

    check(
        "reversed_feature_same_ap",
        np.isclose(
            scores.loc[
                "signal",
                "average_precision"
            ],
            scores.loc[
                "negative_signal",
                "average_precision"
            ]
        )
    )

    correlation = calculate_correlation(X)

    check(
        "positive_perfect_correlation",
        np.isclose(
            correlation.loc[
                "signal",
                "duplicate_signal"
            ],
            1
        )
    )

    check(
        "negative_perfect_correlation",
        np.isclose(
            correlation.loc[
                "signal",
                "negative_signal"
            ],
            -1
        )
    )

    check(
        "correlation_matches_pandas",
        np.allclose(
            correlation.to_numpy(),
            X.corr().to_numpy(),
            atol=1e-10
        )
    )

    for threshold in (0.95, 0.99):

        selected, removed = (
            select_correlation_features(
                list(X.columns),
                correlation,
                scores,
                threshold
            )
        )

        check(
            f"remove_correlated_duplicates_{threshold}",
            len(selected) == 2
            and len(removed) == 2
        )

        check(
            f"retain_independent_feature_{threshold}",
            "independent" in selected
        )

        check(
            f"alphabetical_ap_tie_break_{threshold}",
            "duplicate_signal" in selected
        )

        check(
            f"preserve_original_order_{threshold}",
            selected == [
                c for c in X
                if c in selected
            ]
        )

    print("[DONE] Synthetic algorithm validation")


# ============================================================
# FEATURE SET MEMBERSHIP
# ============================================================

def validate_feature_membership(
    feature_sets,
    X_train,
    X_validation,
    horizon,
    fold_id
):

    original = list(X_train.columns)

    original_set = set(original)

    mathematical_remove = {
        f"evapotranspiration_et0_roll_sum_{w}"
        for w in ROLLING_WINDOWS
    }

    mode_frequency = (
        X_train[NEAR_CONSTANT_FEATURE]
        .value_counts()
        .iloc[0]
        / len(X_train)
    )

    basic_remove = mathematical_remove.copy()

    if mode_frequency >= NEAR_CONSTANT_THRESHOLD:

        basic_remove.add(
            NEAR_CONSTANT_FEATURE
        )

    expected_membership = {

        "full": original_set,

        "mathematical_reduced":
            original_set - mathematical_remove,

        "basic_reduced":
            original_set - basic_remove,

        "dynamic_only":
            original_set - PROTECTED,

        "dynamic_reduced":
            original_set - PROTECTED - basic_remove,

        "calendar_only":
            set(CALENDAR_FEATURES),

        "elevation_only":
            set(STATIC_FEATURES),

        "calendar_elevation":
            PROTECTED,

        "without_elevation":
            original_set - set(STATIC_FEATURES)
    }

    check(
        "all_feature_sets_present",
        set(feature_sets) == set(FEATURE_SETS),
        horizon=horizon,
        fold_id=fold_id
    )

    for name, selected in feature_sets.items():

        context = {
            "horizon": horizon,
            "fold_id": fold_id,
            "feature_set": name
        }

        selected_set = set(selected)

        check(
            "nonempty_feature_set",
            len(selected) > 0,
            **context
        )

        check(
            "unique_features",
            len(selected) == len(selected_set),
            **context
        )

        check(
            "subset_of_original_schema",
            selected_set.issubset(original_set),
            **context
        )

        check(
            "no_forbidden_features",
            not selected_set.intersection(
                FORBIDDEN_FEATURES
            ),
            **context
        )

        check(
            "original_column_order",
            selected == [
                c for c in original
                if c in selected_set
            ],
            **context
        )

        if name in FIXED_COUNTS:

            check(
                "expected_fixed_feature_count",
                len(selected)
                == FIXED_COUNTS[name],
                details=(
                    f"Actual={len(selected)}, "
                    f"Expected={FIXED_COUNTS[name]}"
                ),
                **context
            )

        if name in expected_membership:

            check(
                "exact_feature_membership",
                selected_set
                == expected_membership[name],
                **context
            )

        if name.startswith(
            "correlation_reduced_"
        ):

            check(
                "protected_features_retained",
                PROTECTED.issubset(selected_set),
                **context
            )

            check(
                "subset_of_basic_reduced",
                selected_set.issubset(
                    feature_sets["basic_reduced"]
                ),
                **context
            )

        # Apply the training-derived list without
        # fitting on validation rows.

        transformed = X_validation.loc[
            :,
            selected
        ]

        check(
            "validation_column_alignment",
            list(transformed.columns) == selected,
            **context
        )

        check(
            "validation_row_count_preserved",
            len(transformed) == len(X_validation),
            **context
        )

        check(
            "validation_index_preserved",
            transformed.index.equals(
                X_validation.index
            ),
            **context
        )

        check(
            "validation_values_preserved",
            transformed.equals(
                X_validation[selected]
            ),
            **context
        )

        del transformed


# ============================================================
# INDEPENDENT CORRELATION VERIFICATION
# ============================================================

def validate_correlation_sets(
    X_train,
    feature_sets,
    audit,
    horizon,
    fold_id
):

    candidates = [

        c for c in feature_sets["basic_reduced"]

        if c not in PROTECTED

        and X_train[c].nunique() > 1
    ]

    # Independent Pearson implementation.

    correlation = X_train[
        candidates
    ].corr().abs()

    scores = audit["scores"]

    check(
        "finite_feature_scores",
        np.isfinite(
            scores[
                [
                    "raw_roc_auc",
                    "average_precision"
                ]
            ].to_numpy()
        ).all(),
        horizon=horizon,
        fold_id=fold_id
    )

    check(
        "feature_score_range",
        (
            scores["average_precision"]
            .between(0, 1)
            .all()
        ),
        horizon=horizon,
        fold_id=fold_id
    )

    ordered = sorted(
        candidates,
        key=lambda c: (
            -scores.loc[c, "average_precision"],
            c
        )
    )

    for threshold in (0.95, 0.99):

        name = (
            f"correlation_reduced_"
            f"{round(threshold * 100)}"
        )

        selected = feature_sets[name]

        retained_dynamic = [
            c for c in selected
            if c not in PROTECTED
        ]

        context = {
            "horizon": horizon,
            "fold_id": fold_id,
            "feature_set": name
        }

        check(
            "no_constant_dynamic_features",
            all(
                X_train[c].nunique() > 1
                for c in retained_dynamic
            ),
            **context
        )

        matrix = correlation.loc[
            retained_dynamic,
            retained_dynamic
        ].to_numpy()

        upper = matrix[
            np.triu_indices(
                len(retained_dynamic),
                k=1
            )
        ]

        max_correlation = (
            float(upper.max())
            if len(upper)
            else 0.0
        )

        check(
            "retained_pairs_below_threshold",
            bool(
                np.all(upper < threshold)
            ),
            details=(
                f"Maximum={max_correlation:.8f}, "
                f"Threshold={threshold}"
            ),
            **context
        )

        # Independently reconstruct greedy selection.

        expected_dynamic = []

        for feature in ordered:

            conflict = any(
                correlation.loc[
                    feature,
                    retained
                ] >= threshold
                for retained in expected_dynamic
            )

            if not conflict:

                expected_dynamic.append(feature)

        expected = (
            set(expected_dynamic)
            | PROTECTED
        )

        check(
            "independent_greedy_reconstruction",
            set(selected) == expected,
            **context
        )

        # Every nonconstant removed candidate
        # must conflict with a retained feature.

        removed_dynamic = (
            set(candidates)
            - set(retained_dynamic)
        )

        check(
            "removed_features_have_conflict",
            all(
                any(
                    correlation.loc[
                        removed,
                        retained
                    ] >= threshold
                    for retained in retained_dynamic
                )
                for removed in removed_dynamic
            ),
            **context
        )

    del correlation


# ============================================================
# INDEPENDENT AP VERIFICATION
# ============================================================

def validate_feature_scores(
    X_train,
    y_train,
    audit,
    horizon,
    fold_id
):

    scores = audit["scores"]

    rng = np.random.default_rng(42)

    candidates = list(scores.index)

    sampled = rng.choice(
        candidates,
        size=min(10, len(candidates)),
        replace=False
    )

    for feature in sampled:

        values = X_train[
            feature
        ].to_numpy(dtype=np.float64)

        auc = roc_auc_score(
            y_train,
            values
        )

        direction = (
            1 if auc >= 0.5 else -1
        )

        expected_ap = (
            average_precision_score(
                y_train,
                values * direction
            )
        )

        check(
            f"ap_recalculation_{feature}",
            np.isclose(
                expected_ap,
                scores.loc[
                    feature,
                    "average_precision"
                ],
                rtol=1e-12,
                atol=1e-12
            ),
            horizon=horizon,
            fold_id=fold_id
        )

        check(
            f"direction_recalculation_{feature}",
            direction
            == scores.loc[
                feature,
                "direction"
            ],
            horizon=horizon,
            fold_id=fold_id
        )


# ============================================================
# SELECTOR FIT AND TRANSFORM API
# ============================================================

def validate_selector_api(
    X_train,
    y_train,
    X_validation,
    feature_sets,
    horizon,
    fold_id
):

    selector = FoldFeatureSelector(
        feature_set="basic_reduced",
        split="cv_train"
    )

    selector.fit(
        X_train,
        y_train
    )

    expected = feature_sets[
        "basic_reduced"
    ]

    context = {
        "horizon": horizon,
        "fold_id": fold_id,
        "feature_set": "basic_reduced"
    }

    check(
        "selector_fit_matches_feature_set",
        selector.selected_features_ == expected,
        **context
    )

    check(
        "get_feature_names_out",
        list(
            selector.get_feature_names_out()
        ) == expected,
        **context
    )

    before = list(
        selector.selected_features_
    )

    transformed = selector.transform(
        X_validation
    )

    check(
        "selector_transform_values",
        transformed.equals(
            X_validation[expected]
        ),
        **context
    )

    check(
        "selector_transform_does_not_refit",
        selector.selected_features_ == before,
        **context
    )

    check(
        "selector_preserves_index",
        transformed.index.equals(
            X_validation.index
        ),
        **context
    )

    del transformed

    # Change validation values and verify that
    # the fitted feature list remains unchanged.

    changed = X_validation.iloc[:100].copy()

    changed.iloc[:, 0] = (
        changed.iloc[:, 0] + 1000
    )

    changed_output = selector.transform(
        changed
    )

    check(
        "validation_values_cannot_change_selection",
        selector.selected_features_ == before,
        **context
    )

    check(
        "modified_validation_transform_correct",
        changed_output.equals(
            changed[expected]
        ),
        **context
    )

    try:

        selector.transform(
            X_validation.iloc[:10, ::-1]
        )

    except ValueError:

        rejected = True

    else:

        rejected = False

    check(
        "reject_changed_column_order",
        rejected,
        **context
    )

    del selector
    del changed
    del changed_output


# ============================================================
# SAVE FOLD FEATURE SETS
# ============================================================

def save_fold_feature_sets(
    feature_sets,
    audit,
    X_train,
    y_train,
    fold,
    horizon
):

    fold_id = int(fold.fold_id)

    folder = (
        FEATURE_SET_DIR
        / f"horizon_{horizon}d"
        / f"fold_{fold_id}"
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    original = list(X_train.columns)

    mathematical = audit[
        "mathematical"
    ].copy()

    mathematical["horizon"] = horizon
    mathematical["fold_id"] = fold_id

    MATHEMATICAL_RECORDS.extend(
        mathematical.to_dict("records")
    )

    near_constant = audit[
        "near_constant"
    ].copy()

    near_constant["horizon"] = horizon
    near_constant["fold_id"] = fold_id

    NEAR_CONSTANT_RECORDS.extend(
        near_constant.to_dict("records")
    )

    scores = audit[
        "scores"
    ].reset_index()

    scores["horizon"] = horizon
    scores["fold_id"] = fold_id

    SCORE_RECORDS.extend(
        scores.to_dict("records")
    )

    mathematical_remove = set(
        mathematical["feature"]
    )

    near_constant_frequency = float(
        near_constant.loc[
            near_constant["feature"]
            == NEAR_CONSTANT_FEATURE,
            "mode_frequency"
        ].iloc[0]
    )

    for name, selected in feature_sets.items():

        selected_set = set(selected)

        removed = [
            c for c in original
            if c not in selected_set
        ]

        record = {
            "horizon": int(horizon),
            "fold_id": fold_id,
            "feature_set": name,
            "feature_count": len(selected),
            "removed_feature_count": len(removed),
            "fit_split": "cv_train",
            "train_start": str(fold.train_start),
            "train_end": str(fold.train_end),
            "validation_start": str(
                fold.validation_start
            ),
            "validation_end": str(
                fold.validation_end
            ),
            "training_rows": len(X_train),
            "positive_rows": int(
                (y_train == 1).sum()
            ),
            "negative_rows": int(
                (y_train == 0).sum()
            ),
            "data_dependent": (
                name in DATA_DEPENDENT_SETS
            ),
            "features": selected,
            "removed_features": removed
        }

        path = folder / f"{name}.json"

        with path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                record,
                file,
                indent=2,
                ensure_ascii=False
            )

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            loaded = json.load(file)

        check(
            "json_round_trip",
            loaded == record,
            horizon=horizon,
            fold_id=fold_id,
            feature_set=name
        )

        SUMMARIES.append({
            key: value
            for key, value in record.items()
            if key not in (
                "features",
                "removed_features"
            )
        })

        for position, feature in enumerate(
            selected,
            start=1
        ):

            SELECTED_RECORDS.append({
                "horizon": horizon,
                "fold_id": fold_id,
                "feature_set": name,
                "position": position,
                "feature": feature
            })

        correlation_log = {

            item["feature"]: item

            for item in audit[
                "correlation_removals"
            ].get(name, [])
        }

        for feature in removed:

            reason = "structural_exclusion"

            retained_feature = None

            absolute_correlation = None

            if feature in correlation_log:

                info = correlation_log[feature]

                reason = info["reason"]

                retained_feature = info.get(
                    "retained_feature"
                )

                absolute_correlation = info.get(
                    "absolute_correlation"
                )

            elif (
                feature in mathematical_remove
                and name in (
                    "mathematical_reduced",
                    "basic_reduced",
                    "dynamic_reduced",
                    "correlation_reduced_95",
                    "correlation_reduced_99"
                )
            ):

                reason = "mathematical_redundancy"

            elif (
                feature == NEAR_CONSTANT_FEATURE
                and near_constant_frequency
                >= NEAR_CONSTANT_THRESHOLD
                and name in DATA_DEPENDENT_SETS
            ):

                reason = "near_constant"

            REMOVED_RECORDS.append({
                "horizon": horizon,
                "fold_id": fold_id,
                "feature_set": name,
                "feature": feature,
                "reason": reason,
                "retained_feature": retained_feature,
                "absolute_correlation":
                    absolute_correlation
            })


# ============================================================
# VALIDATE ONE TEMPORAL FOLD
# ============================================================

def validate_one_fold(
    dataset,
    fold,
    horizon
):

    start = time.perf_counter()

    fold_id = int(fold.fold_id)

    print("\n" + "-" * 70)

    print(
        f"HORIZON {horizon}d | "
        f"FOLD {fold_id}"
    )

    print("-" * 70)

    X_train = dataset.X.iloc[
        fold.train_indices
    ]

    y_train = dataset.y.iloc[
        fold.train_indices
    ]

    X_validation = dataset.X.iloc[
        fold.validation_indices
    ]

    train_metadata = dataset.metadata.iloc[
        fold.train_indices
    ]

    validation_metadata = dataset.metadata.iloc[
        fold.validation_indices
    ]

    context = {
        "horizon": horizon,
        "fold_id": fold_id
    }

    check(
        "expected_fold_train_rows",
        len(X_train)
        == EXPECTED_TRAIN_ROWS[fold_id],
        **context
    )

    check(
        "expected_fold_validation_rows",
        len(X_validation)
        == EXPECTED_VALIDATION_ROWS[fold_id],
        **context
    )

    check(
        "training_target_index_alignment",
        X_train.index.equals(y_train.index),
        **context
    )

    check(
        "train_validation_disjoint",
        len(
            np.intersect1d(
                fold.train_indices,
                fold.validation_indices
            )
        ) == 0,
        **context
    )

    check(
        "strict_forecast_origin",
        pd.to_datetime(
            train_metadata["date"]
        ).max()
        <
        pd.to_datetime(
            validation_metadata[
                "forecast_origin"
            ]
        ).min(),
        **context
    )

    check(
        "both_training_classes_present",
        set(y_train.unique()) == {0, 1},
        **context
    )

    print(
        f"Training rows: {len(X_train):,}"
    )

    print(
        f"Validation rows: {len(X_validation):,}"
    )

    print(
        f"Positive prevalence: "
        f"{y_train.mean() * 100:.4f}%"
    )

    print(
        "[RUNNING] Training-only feature selection..."
    )

    # Only X_train and y_train enter selection.

    selection_start = time.perf_counter()

    feature_sets, audit = build_feature_sets(
        X_train,
        y_train,
        include_correlation=True
    )

    selection_seconds = (
        time.perf_counter()
        - selection_start
    )

    check(
        "mathematical_relationships_verified",
        audit["mathematical"][
            "verified"
        ].all(),
        **context
    )

    check(
        "four_mathematical_relationships",
        len(audit["mathematical"]) == 4,
        **context
    )

    validate_feature_membership(
        feature_sets,
        X_train,
        X_validation,
        horizon,
        fold_id
    )

    validate_feature_scores(
        X_train,
        y_train,
        audit,
        horizon,
        fold_id
    )

    validate_correlation_sets(
        X_train,
        feature_sets,
        audit,
        horizon,
        fold_id
    )

    validate_selector_api(
        X_train,
        y_train,
        X_validation,
        feature_sets,
        horizon,
        fold_id
    )

    save_fold_feature_sets(
        feature_sets,
        audit,
        X_train,
        y_train,
        fold,
        horizon
    )

    elapsed = (
        time.perf_counter() - start
    )

    PERFORMANCE_RECORDS.append({
        "horizon": horizon,
        "fold_id": fold_id,
        "training_rows": len(X_train),
        "selection_seconds": selection_seconds,
        "total_seconds": elapsed
    })

    print("\nFEATURE SET COUNTS")

    for name, features in feature_sets.items():

        print(
            f"{name:30s}: "
            f"{len(features):3d}"
        )

    print(
        f"\nSelection time: "
        f"{selection_seconds:.2f} seconds"
    )

    print(
        f"Fold validation time: "
        f"{elapsed:.2f} seconds"
    )

    del X_train
    del y_train
    del X_validation
    del train_metadata
    del validation_metadata
    del feature_sets
    del audit

    gc.collect()


# ============================================================
# VALIDATE ONE HORIZON
# ============================================================

def validate_horizon(horizon):

    print("\n" + "=" * 70)

    print(
        f"VALIDATING HORIZON: {horizon} DAYS"
    )

    print("=" * 70)

    dataset = load_dataset(
        horizon,
        "train",
        feature_set="full",
        for_cv=True
    )

    check(
        "original_full_schema",
        dataset.X.shape[1] == 180,
        horizon=horizon
    )

    check(
        "expected_full_training_rows",
        len(dataset.X) == 574275,
        horizon=horizon
    )

    original_x_hash = dataframe_hash(
        dataset.X
    )

    original_y_hash = series_hash(
        dataset.y
    )

    original_metadata_hash = (
        dataframe_hash(dataset.metadata)
    )

    folds = create_temporal_folds(
        dataset.metadata,
        horizon
    )

    validate_fold_targets(
        folds,
        dataset.y,
        dataset.metadata
    )

    check(
        "four_temporal_folds",
        len(folds) == 4,
        horizon=horizon
    )

    for fold in folds:

        validate_one_fold(
            dataset,
            fold,
            horizon
        )

    check(
        "original_features_unchanged",
        dataframe_hash(dataset.X)
        == original_x_hash,
        horizon=horizon
    )

    check(
        "original_target_unchanged",
        series_hash(dataset.y)
        == original_y_hash,
        horizon=horizon
    )

    check(
        "original_metadata_unchanged",
        dataframe_hash(dataset.metadata)
        == original_metadata_hash,
        horizon=horizon
    )

    del dataset
    del folds

    gc.collect()

    print(
        f"\n[DONE] Horizon {horizon}d"
    )


# ============================================================
# SAVE FINAL REPORTS
# ============================================================

def save_reports(elapsed):

    checks = pd.DataFrame(CHECKS)

    summaries = pd.DataFrame(SUMMARIES)

    failed = checks.loc[
        ~checks["passed"]
    ].copy()

    checks.to_csv(
        OUTPUT_DIR
        / "feature_selection_checks.csv",
        index=False
    )

    failed.to_csv(
        OUTPUT_DIR
        / "failed_checks.csv",
        index=False
    )

    summaries.to_csv(
        OUTPUT_DIR
        / "fold_feature_summary.csv",
        index=False
    )

    pd.DataFrame(
        SELECTED_RECORDS
    ).to_csv(
        OUTPUT_DIR
        / "selected_features.csv",
        index=False
    )

    pd.DataFrame(
        REMOVED_RECORDS
    ).to_csv(
        OUTPUT_DIR
        / "removed_features.csv",
        index=False
    )

    pd.DataFrame(
        MATHEMATICAL_RECORDS
    ).to_csv(
        OUTPUT_DIR
        / "mathematical_redundancy_checks.csv",
        index=False
    )

    pd.DataFrame(
        NEAR_CONSTANT_RECORDS
    ).to_csv(
        OUTPUT_DIR
        / "near_constant_summary.csv",
        index=False
    )

    pd.DataFrame(
        SCORE_RECORDS
    ).to_csv(
        OUTPUT_DIR
        / "feature_ap_scores.csv",
        index=False
    )

    pd.DataFrame(
        PERFORMANCE_RECORDS
    ).to_csv(
        OUTPUT_DIR
        / "performance_summary.csv",
        index=False
    )

    dependent_count = int(
        summaries["data_dependent"].sum()
    )

    summary = {
        "total_checks": len(checks),
        "passed_checks": int(
            checks["passed"].sum()
        ),
        "failed_checks": len(failed),
        "horizons": len(HORIZONS),
        "horizon_fold_combinations": len(
            PERFORMANCE_RECORDS
        ),
        "feature_sets_validated": len(summaries),
        "data_dependent_feature_sets":
            dependent_count,
        "predictive_models_trained": 0,
        "sampling_operations": 0,
        "pca_operations": 0,
        "global_validation_datasets_loaded": 0,
        "test_datasets_loaded": 0,
        "elapsed_seconds": elapsed,
        "status": (
            "PASS"
            if failed.empty
            else "FAIL"
        )
    }

    with (
        OUTPUT_DIR
        / "validation_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FEATURE_SET_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("FOLD-SPECIFIC FEATURE SELECTION VALIDATION")
    print("=" * 70)

    print("Dataset access: TRAIN ONLY")
    print("Feature selection: CV TRAIN ONLY")
    print("Predictive model training: DISABLED")
    print("Sampling: DISABLED")
    print("Scaling: DISABLED")
    print("PCA: DISABLED")

    try:

        validate_invalid_inputs()

        validate_synthetic_algorithms()

        for horizon in HORIZONS:

            validate_horizon(horizon)

        check(
            "expected_horizon_fold_combinations",
            len(PERFORMANCE_RECORDS) == 20
        )

        check(
            "expected_total_feature_sets",
            len(SUMMARIES) == 220
        )

        check(
            "expected_data_dependent_feature_sets",
            sum(
                row["data_dependent"]
                for row in SUMMARIES
            ) == 80
        )

        check(
            "unique_feature_set_records",
            not pd.DataFrame(
                SUMMARIES
            ).duplicated(
                [
                    "horizon",
                    "fold_id",
                    "feature_set"
                ]
            ).any()
        )

    except Exception as error:

        check(
            "unexpected_runtime_error",
            False,
            details=repr(error)
        )

        pd.DataFrame(CHECKS).to_csv(
            OUTPUT_DIR
            / "feature_selection_checks.csv",
            index=False
        )

        pd.DataFrame(
            [
                row for row in CHECKS
                if not row["passed"]
            ]
        ).to_csv(
            OUTPUT_DIR
            / "failed_checks.csv",
            index=False
        )

        raise

    elapsed = (
        time.perf_counter() - start
    )

    summary = save_reports(elapsed)

    print("\n" + "=" * 70)

    print(
        "FINAL FEATURE SELECTION "
        "VALIDATION SUMMARY"
    )

    print("=" * 70)

    print(
        f"Total checks          : "
        f"{summary['total_checks']}"
    )

    print(
        f"Passed                : "
        f"{summary['passed_checks']}"
    )

    print(
        f"Failed                : "
        f"{summary['failed_checks']}"
    )

    print(
        f"Horizons              : "
        f"{summary['horizons']}"
    )

    print(
        f"Horizon-fold pairs    : "
        f"{summary['horizon_fold_combinations']}"
    )

    print(
        f"Feature sets          : "
        f"{summary['feature_sets_validated']}"
    )

    print(
        f"Data-dependent sets   : "
        f"{summary['data_dependent_feature_sets']}"
    )

    print("Models trained        : 0")
    print("Sampling operations   : 0")
    print("PCA operations        : 0")
    print("Test datasets loaded  : 0")

    print(
        f"Elapsed time          : "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        f"\nReports saved to:\n{OUTPUT_DIR}"
    )

    if summary["failed_checks"] > 0:

        raise SystemExit(
            "\nFEATURE SELECTION VALIDATION FAILED"
        )

    print(
        "\nFEATURE SELECTION VALIDATION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":

    main()
