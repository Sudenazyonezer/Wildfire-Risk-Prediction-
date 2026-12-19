"""
Synthetic functional validation of the shared model pipeline.

No real wildfire datasets are loaded.
No final test dataset is accessed.
No production models are trained.
"""

import json
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from model_config import (
    MODELING_DIR,
    DYNAMIC_VARIABLES,
    CALENDAR_FEATURES,
    ROLLING_WINDOWS,
    RANDOM_STATE,
)

from data_loader import load_feature_set

from model_pipeline import (
    ExperimentConfig,
    validate_experiment_config,
    fit_shared_model,
    predict_shared_model,
    require_training_authorization,
    require_test_authorization,
)

from evaluation import evaluate_predictions

from model_persistence import (
    calculate_file_hash,
    load_final_model,
)

from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch


# ============================================================
# SETTINGS
# ============================================================

HORIZON = 7

OUTPUT_DIR = (
    MODELING_DIR
    / "Pipeline_Validation"
    / "Model_Pipeline_Validation"
)

RNG = np.random.default_rng(RANDOM_STATE)

RESULTS = []

EXPERIMENT_RESULTS = []

SYNTHETIC_MODELS_FITTED = 0


# ============================================================
# CHECK UTILITIES
# ============================================================

def check(name, condition, detail=""):

    passed = bool(condition)

    RESULTS.append({
        "check": name,
        "passed": passed,
        "detail": str(detail),
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    return passed


def expect_error(name, function, error_type):

    try:

        function()

    except error_type:

        return check(name, True)

    except Exception as error:

        return check(
            name,
            False,
            f"Unexpected error: {error}",
        )

    return check(
        name,
        False,
        "Expected exception was not raised.",
    )


def forbidden_dataset_access(*args, **kwargs):

    raise RuntimeError(
        "Real dataset access is forbidden "
        "during synthetic validation."
    )


# ============================================================
# SYNTHETIC DATA
# ============================================================

def create_synthetic_data(n_rows):

    feature_names = load_feature_set(
        HORIZON,
        "full",
    )

    if len(feature_names) != 180:

        raise ValueError(
            "Expected 180 shared features."
        )

    X = pd.DataFrame(
        RNG.normal(
            size=(n_rows, len(feature_names))
        ).astype(np.float32),
        columns=feature_names,
    )

    # Preserve mathematical ET0 relationships.

    for window in ROLLING_WINDOWS:

        mean_column = (
            f"evapotranspiration_et0"
            f"_roll_mean_{window}"
        )

        sum_column = (
            f"evapotranspiration_et0"
            f"_roll_sum_{window}"
        )

        if (
            mean_column in X.columns
            and sum_column in X.columns
        ):

            X[mean_column] = RNG.uniform(
                0.1,
                6.0,
                n_rows,
            ).astype(np.float32)

            X[sum_column] = (
                X[mean_column] * window
            ).astype(np.float32)

    precipitation_column = (
        "precipitation_sum_roll_min_30"
    )

    if precipitation_column in X.columns:

        X[precipitation_column] = np.zeros(
            n_rows,
            dtype=np.float32,
        )

    # Generate valid calendar values.

    dates = pd.date_range(
        "2020-01-01",
        periods=n_rows,
        freq="D",
    )

    month = dates.month.to_numpy()

    day = dates.dayofyear.to_numpy()

    year_length = np.where(
        dates.is_leap_year,
        366,
        365,
    )

    calendar_values = {
        "month": month,
        "day_of_year": day,
        "season": (month % 12) // 3,

        "month_sin": np.sin(
            2 * np.pi * month / 12
        ),

        "month_cos": np.cos(
            2 * np.pi * month / 12
        ),

        "day_of_year_sin": np.sin(
            2 * np.pi * day / year_length
        ),

        "day_of_year_cos": np.cos(
            2 * np.pi * day / year_length
        ),
    }

    for column, values in (
        calendar_values.items()
    ):

        if column in X.columns:

            X[column] = np.asarray(
                values,
                dtype=np.float32,
            )

    if "elevation" in X.columns:

        X["elevation"] = RNG.uniform(
            0,
            2500,
            n_rows,
        ).astype(np.float32)

    # Generate overlapping classes with
    # approximately 10% positive examples.

    scores = (
        0.8 * X.iloc[:, 0].to_numpy()
        + 0.4 * X.iloc[:, 1].to_numpy()
        + RNG.normal(0, 2, n_rows)
    )

    cutoff = np.quantile(
        scores,
        0.90,
    )

    y = pd.Series(
        (scores >= cutoff).astype(np.int8),
        index=X.index,
        name="fire_detected",
    )

    return X, y


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

def make_config(
    name,
    sampling_method="none",
    imbalance_strategy="none",
    feature_set="full",
    scaler="standard",
    pca_variance=None,
    class_weight_mode=None,
):

    return ExperimentConfig(
        model_name=name,
        horizon=HORIZON,
        experiment_group="Pipeline_Validation",
        feature_set=feature_set,
        sampling_method=sampling_method,
        sampling_ratio=0.5,
        imbalance_strategy=imbalance_strategy,
        scaler=scaler,
        pca_variance=pca_variance,
        class_weight_mode=class_weight_mode,
        random_state=RANDOM_STATE,
    )


def make_estimator():

    return LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
    )


# ============================================================
# AUTHORIZATION TESTS
# ============================================================

def validate_authorization(X, y):

    print("\nAUTHORIZATION VALIDATION")
    print("-" * 70)

    expect_error(
        "Training disabled by default",
        lambda: require_training_authorization(
            False
        ),
        PermissionError,
    )

    expect_error(
        "Test disabled by default",
        lambda: require_test_authorization(
            False
        ),
        PermissionError,
    )

    expect_error(
        "Integer authorization rejected",
        lambda: require_training_authorization(
            1
        ),
        PermissionError,
    )

    expect_error(
        "Unauthorized model fitting rejected",
        lambda: fit_shared_model(
            make_estimator(),
            make_config("Unauthorized"),
            X,
            y,
            split="train",
        ),
        PermissionError,
    )

    expect_error(
        "Validation fitting rejected",
        lambda: fit_shared_model(
            make_estimator(),
            make_config("InvalidSplit"),
            X,
            y,
            split="validation",
            allow_training=True,
        ),
        ValueError,
    )

    expect_error(
        "Untrusted artifact loading rejected",
        lambda: load_final_model(
            "synthetic_invalid_artifact",
            trusted_artifact=False,
        ),
        PermissionError,
    )


# ============================================================
# CONFIGURATION TESTS
# ============================================================

def validate_configurations():

    print("\nCONFIGURATION VALIDATION")
    print("-" * 70)

    check(
        "Baseline configuration accepted",
        validate_experiment_config(
            make_config("Baseline")
        ),
    )

    expect_error(
        "SMOTE with calendar features rejected",
        lambda: validate_experiment_config(
            make_config(
                "InvalidSMOTE",
                sampling_method="smote",
                imbalance_strategy="smote",
                feature_set="full",
            )
        ),
        ValueError,
    )

    expect_error(
        "Mismatched sampling strategy rejected",
        lambda: validate_experiment_config(
            make_config(
                "InvalidROS",
                sampling_method="ros",
                imbalance_strategy="none",
            )
        ),
        ValueError,
    )

    expect_error(
        "Missing class weight mode rejected",
        lambda: validate_experiment_config(
            make_config(
                "InvalidCW",
                imbalance_strategy="class_weight",
            )
        ),
        ValueError,
    )

    expect_error(
        "Sampling and class weight combination rejected",
        lambda: validate_experiment_config(
            make_config(
                "InvalidCombination",
                sampling_method="ros",
                imbalance_strategy="ros",
                class_weight_mode="balanced",
            )
        ),
        ValueError,
    )


# ============================================================
# EXPERIMENT MATRIX
# ============================================================

def build_experiment_matrix():

    return [

        make_config(
            "Synthetic_Baseline",
            scaler="none",
        ),

        make_config(
            "Synthetic_Standard",
        ),

        make_config(
            "Synthetic_Robust",
            scaler="robust",
        ),

        make_config(
            "Synthetic_ClassWeight",
            imbalance_strategy="class_weight",
            class_weight_mode="balanced",
        ),

        make_config(
            "Synthetic_ROS",
            sampling_method="ros",
            imbalance_strategy="ros",
        ),

        make_config(
            "Synthetic_RUS",
            sampling_method="rus",
            imbalance_strategy="rus",
        ),

        make_config(
            "Synthetic_DynamicBaseline",
            feature_set="dynamic_only",
        ),

        make_config(
            "Synthetic_SMOTE",
            sampling_method="smote",
            imbalance_strategy="smote",
            feature_set="dynamic_only",
        ),

        make_config(
            "Synthetic_BorderlineSMOTE",
            sampling_method="borderline_smote",
            imbalance_strategy="borderline_smote",
            feature_set="dynamic_only",
        ),

        make_config(
            "Synthetic_ADASYN",
            sampling_method="adasyn",
            imbalance_strategy="adasyn",
            feature_set="dynamic_only",
        ),

        make_config(
            "Synthetic_PCA",
            pca_variance=0.95,
        ),

        make_config(
            "Synthetic_ROS_PCA",
            sampling_method="ros",
            imbalance_strategy="ros",
            pca_variance=0.95,
        ),

        make_config(
            "Synthetic_SMOTE_PCA",
            sampling_method="smote",
            imbalance_strategy="smote",
            feature_set="dynamic_only",
            pca_variance=0.95,
        ),

    ]


# ============================================================
# PIPELINE VALIDATION
# ============================================================

def validate_pipeline(
    config,
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    global SYNTHETIC_MODELS_FITTED

    name = config.model_name

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    X_train_original = X_train.copy(
        deep=True
    )

    y_train_original = y_train.copy(
        deep=True
    )

    X_validation_original = (
        X_validation.copy(deep=True)
    )

    y_validation_original = (
        y_validation.copy(deep=True)
    )

    try:

        fitted = fit_shared_model(
            make_estimator(),
            config,
            X_train,
            y_train,
            split="cv_train",
            allow_training=True,
        )

        SYNTHETIC_MODELS_FITTED += 1

        check(
            f"{name}: model fitting",
            True,
        )

        probability, inference_time = (
            predict_shared_model(
                fitted,
                X_validation,
            )
        )

        check(
            f"{name}: prediction length",
            len(probability)
            == len(y_validation),
        )

        check(
            f"{name}: prediction index",
            probability.index.equals(
                y_validation.index
            ),
        )

        check(
            f"{name}: finite probabilities",
            np.isfinite(
                probability.to_numpy()
            ).all(),
        )

        check(
            f"{name}: probability bounds",
            probability.between(0, 1).all(),
        )

        before = fitted.class_counts_before

        after = fitted.class_counts_after

        check(
            f"{name}: original row count",
            before["total_rows"]
            == len(X_train),
        )

        check(
            f"{name}: original positive count",
            before["positive_count"]
            == int(y_train.sum()),
        )

        method = config.sampling_method

        if method == "none":

            check(
                f"{name}: no sampling changes",
                before["total_rows"]
                == after["total_rows"]
                and before["positive_count"]
                == after["positive_count"]
                and before["negative_count"]
                == after["negative_count"],
            )

        elif method == "rus":

            check(
                f"{name}: majority reduced",
                after["negative_count"]
                < before["negative_count"],
            )

            check(
                f"{name}: minority preserved",
                after["positive_count"]
                == before["positive_count"],
            )

        else:

            check(
                f"{name}: minority increased",
                after["positive_count"]
                > before["positive_count"],
            )

            check(
                f"{name}: majority preserved",
                after["negative_count"]
                == before["negative_count"],
            )

        actual_ratio = (
            after["positive_count"]
            / after["negative_count"]
        )

        if method != "none":

            # ADASYN may produce an approximate
            # requested sampling ratio.

            tolerance = (
                0.05
                if method == "adasyn"
                else 0.005
            )

            check(
                f"{name}: sampling ratio",
                abs(
                    actual_ratio
                    - config.sampling_ratio
                ) <= tolerance,
                actual_ratio,
            )

        if config.imbalance_strategy == (
            "class_weight"
        ):

            check(
                f"{name}: class weights recorded",
                fitted.class_weights is not None,
            )

        if config.feature_set == "dynamic_only":

            check(
                f"{name}: 172 dynamic features",
                len(fitted.selected_features)
                == 172,
            )

            check(
                f"{name}: calendar features excluded",
                not set(
                    CALENDAR_FEATURES
                ).intersection(
                    fitted.selected_features
                ),
            )

            check(
                f"{name}: elevation excluded",
                "elevation"
                not in fitted.selected_features,
            )

        steps = list(
            fitted.pipeline.named_steps
        )

        check(
            f"{name}: model is final step",
            steps[-1] == "model",
            steps,
        )

        if (
            "scaler" in steps
            and "sampler" in steps
        ):

            check(
                f"{name}: scaling before sampling",
                steps.index("scaler")
                < steps.index("sampler"),
            )

        if config.pca_variance is not None:

            check(
                f"{name}: PCA available",
                "pca" in steps,
            )

            check(
                f"{name}: valid PCA dimensions",
                fitted.pca_n_components
                is not None
                and 0 < fitted.pca_n_components
                <= len(
                    fitted.selected_features
                ),
            )

            if "sampler" in steps:

                check(
                    f"{name}: sampling before PCA",
                    steps.index("sampler")
                    < steps.index("pca"),
                )

            if "scaler" in steps:

                check(
                    f"{name}: scaling before PCA",
                    steps.index("scaler")
                    < steps.index("pca"),
                )

        if "scaler" in steps:

            scaler = (
                fitted.pipeline
                .named_steps["scaler"]
            )

            selected_train = (
                fitted.selector.transform(
                    X_train
                )
            )

            if hasattr(scaler, "mean_"):

                expected = (
                    selected_train
                    .to_numpy(dtype=np.float64)
                    .mean(axis=0)
                )

                check(
                    f"{name}: scaler train mean",
                    np.allclose(
                        scaler.mean_,
                        expected,
                        rtol=1e-6,
                        atol=1e-6,
                    ),
                )

            if hasattr(scaler, "center_"):

                expected = np.median(
                    selected_train.to_numpy(),
                    axis=0,
                )

                check(
                    f"{name}: robust train median",
                    np.allclose(
                        scaler.center_,
                        expected,
                        rtol=1e-6,
                        atol=1e-6,
                    ),
                )

        metrics = evaluate_predictions(
            y_validation,
            probability,
            threshold=0.5,
        )

        check(
            f"{name}: valid average precision",
            0 <= metrics[
                "average_precision"
            ] <= 1,
        )

        check(
            f"{name}: confusion matrix total",
            sum(
                metrics[key]
                for key in (
                    "tn",
                    "fp",
                    "fn",
                    "tp",
                )
            ) == len(y_validation),
        )

        # Repeat prediction without refitting.

        repeated_probability, _ = (
            predict_shared_model(
                fitted,
                X_validation,
            )
        )

        check(
            f"{name}: repeated prediction equality",
            np.array_equal(
                probability.to_numpy(),
                repeated_probability.to_numpy(),
            ),
        )

        # Validate that inputs were not modified.

        check(
            f"{name}: training features unchanged",
            X_train.equals(
                X_train_original
            ),
        )

        check(
            f"{name}: training labels unchanged",
            y_train.equals(
                y_train_original
            ),
        )

        check(
            f"{name}: validation features unchanged",
            X_validation.equals(
                X_validation_original
            ),
        )

        check(
            f"{name}: validation labels unchanged",
            y_validation.equals(
                y_validation_original
            ),
        )

        EXPERIMENT_RESULTS.append({
            "experiment": name,
            "sampling_method": method,
            "feature_set": config.feature_set,
            "feature_count": len(
                fitted.selected_features
            ),
            "scaler": fitted.effective_scaler,
            "pca_components":
                fitted.pca_n_components,
            "rows_before":
                before["total_rows"],
            "rows_after":
                after["total_rows"],
            "negative_before":
                before["negative_count"],
            "negative_after":
                after["negative_count"],
            "positive_before":
                before["positive_count"],
            "positive_after":
                after["positive_count"],
            "actual_ratio": actual_ratio,
            "average_precision":
                metrics["average_precision"],
            "f2": metrics["f2"],
            "fit_time_seconds":
                fitted.fit_time_seconds,
            "inference_time_seconds":
                inference_time,
            "status": "completed",
            "synthetic_only": True,
        })

    except Exception as error:

        check(
            f"{name}: pipeline execution",
            False,
            str(error),
        )

        EXPERIMENT_RESULTS.append({
            "experiment": name,
            "status": "failed",
            "error": str(error),
            "synthetic_only": True,
        })

        traceback.print_exc()


# ============================================================
# HASH VALIDATION
# ============================================================

def validate_hashing():

    print("\nSHA-256 UTILITY VALIDATION")
    print("-" * 70)

    with TemporaryDirectory() as directory:

        path = (
            Path(directory)
            / "synthetic_artifact.txt"
        )

        path.write_text(
            "original synthetic artifact",
            encoding="utf-8",
        )

        first_hash = calculate_file_hash(
            path
        )

        second_hash = calculate_file_hash(
            path
        )

        check(
            "SHA-256 deterministic",
            first_hash == second_hash,
        )

        check(
            "SHA-256 digest length",
            len(first_hash) == 64,
        )

        path.write_text(
            "modified synthetic artifact",
            encoding="utf-8",
        )

        modified_hash = (
            calculate_file_hash(path)
        )

        check(
            "SHA-256 detects modification",
            first_hash != modified_hash,
        )


# ============================================================
# REPORTS
# ============================================================

def save_reports():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checks = pd.DataFrame(
        RESULTS
    )

    experiments = pd.DataFrame(
        EXPERIMENT_RESULTS
    )

    passed = int(
        checks["passed"].sum()
    )

    failed = len(checks) - passed

    summary = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation_scope":
            "synthetic_pipeline_core",

        "total_checks": len(checks),

        "passed_checks": passed,

        "failed_checks": failed,

        "synthetic_experiments":
            len(experiments),

        "synthetic_models_fitted":
            SYNTHETIC_MODELS_FITTED,

        "production_models_trained": 0,

        "real_datasets_loaded": 0,

        "real_test_datasets_loaded": 0,

        "full_persistence_validated": False,

        "full_logger_validated": False,

        "full_temporal_cv_validated": False,

        "full_calibration_validated": False,

        "status": (
            "PASS"
            if failed == 0
            else "FAIL"
        ),
    }

    checks.to_csv(
        OUTPUT_DIR
        / "pipeline_validation_checks.csv",
        index=False,
    )

    experiments.to_csv(
        OUTPUT_DIR
        / "synthetic_experiments.csv",
        index=False,
    )

    checks.loc[
        ~checks["passed"]
    ].to_csv(
        OUTPUT_DIR
        / "failed_checks.csv",
        index=False,
    )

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
            indent=4,
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "SYNTHETIC MODEL PIPELINE VALIDATION"
    )

    print("=" * 70)

    print("Real dataset access: BLOCKED")

    print("Production training: DISABLED")

    print("Final test access: BLOCKED")

    # Block the real dataset loader used by
    # the shared pipeline during validation.

    with patch(
        "model_pipeline.load_dataset",
        side_effect=forbidden_dataset_access,
    ), patch(
        "data_loader.load_dataset",
        side_effect=forbidden_dataset_access,
    ):

        X_train, y_train = (
            create_synthetic_data(2000)
        )

        X_validation, y_validation = (
            create_synthetic_data(500)
        )

        X_validation.index = pd.RangeIndex(
            10000,
            10000 + len(X_validation),
        )

        y_validation.index = (
            X_validation.index
        )

        print(
            "\nSynthetic training shape:",
            X_train.shape,
        )

        print(
            "Synthetic validation shape:",
            X_validation.shape,
        )

        print(
            "Training class counts:",
            y_train.value_counts().to_dict(),
        )

        print(
            "Validation class counts:",
            y_validation.value_counts().to_dict(),
        )

        validate_authorization(
            X_train,
            y_train,
        )

        validate_configurations()

        matrix = build_experiment_matrix()

        for config in matrix:

            validate_pipeline(
                config,
                X_train,
                y_train,
                X_validation,
                y_validation,
            )

        validate_hashing()

    summary = save_reports()

    print("\n" + "=" * 70)

    print("VALIDATION SUMMARY")

    print("=" * 70)

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nReports:", OUTPUT_DIR)

    if summary["failed_checks"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()