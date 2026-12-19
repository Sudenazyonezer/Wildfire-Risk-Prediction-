"""
Shared model pipeline for Wildfire Risk Prediction.

Stages:
    1. Temporal cross-validation
    2. Final training and Protocol C calibration
    3. Explicitly authorized final test evaluation

Importing this module does not load datasets or train models.
"""

from dataclasses import dataclass
from typing import Optional
import time

import numpy as np
import pandas as pd

from sklearn.base import clone

from model_config import (
    RANDOM_STATE,
    FEATURE_SETS,
    SAMPLING_METHODS,
    SAMPLING_RATIOS,
    SYNTHETIC_SAMPLING_METHODS,
    SYNTHETIC_EXCLUDED_FEATURES,
    SCALING_METHODS,
    PCA_VARIANCE_TARGETS,
    MODELING_SUBDIRECTORIES,
    DEFAULT_THRESHOLD,
    validate_horizon,
)

from data_loader import load_dataset

from temporal_cv import (
    create_temporal_folds,
    validate_fold_targets,
)

from feature_selection import FoldFeatureSelector

from sampling import (
    make_pipeline,
    get_class_distribution,
    get_balanced_class_weights,
    get_scale_pos_weight,
)

from evaluation import (
    evaluate_predictions,
    get_positive_class_probability,
)

from calibration import (
    run_calibration_protocol,
    evaluate_calibration,
)

from experiment_logger import (
    log_experiment,
    save_predictions,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ExperimentConfig:

    model_name: str
    horizon: int
    experiment_group: str

    feature_set: str = "full"

    sampling_method: str = "none"
    sampling_ratio: float = 0.5

    imbalance_strategy: str = "none"

    scaler: str = "none"

    pca_variance: Optional[float] = None

    class_weight_mode: Optional[str] = None

    random_state: int = RANDOM_STATE


@dataclass
class FittedModel:

    config: ExperimentConfig

    selector: object
    pipeline: object

    selected_features: list

    class_counts_before: dict
    class_counts_after: dict

    class_weights: Optional[dict]

    sampling_report: Optional[dict]

    effective_scaler: str

    pca_n_components: Optional[int]

    fit_time_seconds: float


@dataclass
class CVResult:

    config: ExperimentConfig

    fold_results: pd.DataFrame
    summary: dict

    estimator_parameters: dict
    output_directory: Optional[object] = None


@dataclass
class FinalModel:

    config: ExperimentConfig

    fitted_model: FittedModel

    calibration_result: dict

    selected_calibrator: object
    selected_method: str
    selected_threshold: float

    cv_summary: dict

    test_evaluated: bool = False
    artifact_info: Optional[dict] = None


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

def validate_experiment_config(config):

    if not isinstance(config, ExperimentConfig):
        raise TypeError(
            "Expected ExperimentConfig."
        )

    validate_horizon(config.horizon)

    if (
        not isinstance(config.model_name, str)
        or not config.model_name.strip()
    ):
        raise ValueError("Invalid model name.")

    if (
        config.experiment_group
        not in MODELING_SUBDIRECTORIES
    ):
        raise ValueError(
            "Invalid experiment group."
        )

    if config.feature_set not in FEATURE_SETS:
        raise ValueError("Invalid feature set.")

    if config.sampling_method not in SAMPLING_METHODS:
        raise ValueError("Invalid sampling method.")

    if config.scaler not in SCALING_METHODS:
        raise ValueError("Invalid scaler.")

    if config.sampling_method != "none":

        if (
            isinstance(config.sampling_ratio, bool)
            or config.sampling_ratio
            not in SAMPLING_RATIOS
        ):
            raise ValueError(
                "Invalid sampling ratio."
            )

    if config.pca_variance is not None:

        if (
            config.pca_variance
            not in PCA_VARIANCE_TARGETS
        ):
            raise ValueError(
                "Invalid PCA variance."
            )

    allowed_strategies = (
        "none",
        "class_weight",
        "built_in",
        *SAMPLING_METHODS[1:],
    )

    if (
        config.imbalance_strategy
        not in allowed_strategies
    ):
        raise ValueError(
            "Invalid imbalance strategy."
        )

    if config.sampling_method != "none":

        if (
            config.imbalance_strategy
            != config.sampling_method
        ):
            raise ValueError(
                "Sampling and imbalance strategy "
                "must match."
            )

    elif config.imbalance_strategy in SAMPLING_METHODS[1:]:

        raise ValueError(
            "Sampling strategy requires a sampler."
        )

    if config.class_weight_mode not in (
        None,
        "balanced",
        "balanced_dict",
        "scale_pos_weight",
        "catboost_class_weights",
    ):
        raise ValueError(
            "Invalid class weight mode."
        )

    if config.imbalance_strategy == "class_weight":

        if config.class_weight_mode is None:
            raise ValueError(
                "Class weight mode is required."
            )

    elif config.class_weight_mode is not None:

        raise ValueError(
            "Class weighting cannot be combined "
            "with another imbalance strategy."
        )

    if (
        config.sampling_method
        in SYNTHETIC_SAMPLING_METHODS
    ):

        if config.feature_set not in (
            "dynamic_only",
            "dynamic_reduced",
        ):
            raise ValueError(
                "Synthetic sampling requires "
                "dynamic_only or dynamic_reduced."
            )

    if (
        isinstance(config.random_state, bool)
        or config.random_state != RANDOM_STATE
    ):
        raise ValueError(
            "Use the shared random state."
        )

    return True


# ============================================================
# 3. TRAINING AUTHORIZATION
# ============================================================

def require_training_authorization(allow_training):

    if allow_training is not True:

        raise PermissionError(
            "Predictive model training is disabled. "
            "Explicit team authorization is required."
        )


def require_test_authorization(allow_test):

    if allow_test is not True:

        raise PermissionError(
            "Final test evaluation is disabled. "
            "All model decisions must be frozen first."
        )


# ============================================================
# 4. ESTIMATOR PREPARATION
# ============================================================

def prepare_estimator(estimator, config, y_train):

    validate_experiment_config(config)

    model = clone(estimator)

    parameters = model.get_params(deep=False)

    if not callable(
        getattr(model, "predict_proba", None)
    ):
        raise TypeError(
            "Estimator must implement predict_proba."
        )

    if "random_state" in parameters:

        model.set_params(
            random_state=config.random_state
        )

    elif "random_seed" in parameters:

        model.set_params(
            random_seed=config.random_state
        )

    # Reject known hidden imbalance settings.
    # Custom estimators still require manual review.

    if config.imbalance_strategy != "built_in":

        for name in (
            "class_weight",
            "class_weights",
            "auto_class_weights",
        ):

            value = parameters.get(name)

            if value is not None:

                raise ValueError(
                    f"Unexpected estimator setting: "
                    f"{name}={value}. "
                    "Use shared imbalance configuration."
                )

        scale_weight = parameters.get(
            "scale_pos_weight"
        )

        if scale_weight not in (None, 1, 1.0):

            raise ValueError(
                "Unexpected scale_pos_weight."
            )

        if parameters.get("is_unbalance"):

            raise ValueError(
                "Unexpected is_unbalance setting."
            )

    class_weights = None

    if config.imbalance_strategy == "class_weight":

        weights = get_balanced_class_weights(
            y_train
        )

        mode = config.class_weight_mode

        if mode == "balanced":

            if "class_weight" not in parameters:
                raise ValueError(
                    "Estimator does not expose "
                    "class_weight."
                )

            model.set_params(
                class_weight="balanced"
            )

            class_weights = weights

        elif mode == "balanced_dict":

            if "class_weight" not in parameters:
                raise ValueError(
                    "Estimator does not expose "
                    "class_weight."
                )

            model.set_params(
                class_weight=weights
            )

            class_weights = weights

        elif mode == "scale_pos_weight":

            weight = get_scale_pos_weight(
                y_train
            )

            model.set_params(
                scale_pos_weight=weight
            )

            class_weights = {
                0: 1.0,
                1: float(weight),
            }

        elif mode == "catboost_class_weights":

            model.set_params(
                class_weights=[
                    weights[0],
                    weights[1],
                ]
            )

            class_weights = weights

    return model, class_weights


# ============================================================
# 5. TRAINING DATA VALIDATION
# ============================================================

def validate_training_alignment(X, y):

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "X must be a pandas DataFrame."
        )

    if not isinstance(y, pd.Series):
        raise TypeError(
            "y must be a pandas Series."
        )

    if len(X) != len(y):
        raise ValueError(
            "Feature and target lengths differ."
        )

    if not X.index.equals(y.index):
        raise ValueError(
            "Feature and target indices differ."
        )

    if not X.index.is_unique:
        raise ValueError(
            "Duplicate training indices."
        )

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Both target classes are required."
        )

    if y.isna().any():
        raise ValueError(
            "Missing target values."
        )


# ============================================================
# 6. FIT SHARED MODEL
# ============================================================

def fit_shared_model(
    estimator,
    config,
    X_train,
    y_train,
    *,
    split,
    allow_training=False,
):

    require_training_authorization(
        allow_training
    )

    validate_experiment_config(config)

    if split not in ("train", "cv_train"):

        raise ValueError(
            "Model fitting is allowed only "
            "on training data."
        )

    validate_training_alignment(
        X_train,
        y_train,
    )

    start = time.perf_counter()

    # Feature selection must precede sampling.

    selector = FoldFeatureSelector(
        feature_set=config.feature_set,
        split=split,
    )

    selector.fit(
        X_train,
        y_train,
    )

    selected_X = selector.transform(
        X_train
    )

    selected_features = list(
        selected_X.columns
    )

    if (
        config.sampling_method
        in SYNTHETIC_SAMPLING_METHODS
    ):

        excluded = set(
            selected_features
        ).intersection(
            SYNTHETIC_EXCLUDED_FEATURES
        )

        if excluded:

            raise ValueError(
                f"Invalid synthetic sampling "
                f"features: {sorted(excluded)}"
            )

    model, class_weights = prepare_estimator(
        estimator,
        config,
        y_train,
    )

    pipeline = make_pipeline(
        estimator=model,
        method=config.sampling_method,
        ratio=config.sampling_ratio,
        scaler=config.scaler,
        pca_variance=config.pca_variance,
        random_state=config.random_state,
        split=split,
    )

    distribution_before = (
        get_class_distribution(y_train)
    )

    pipeline.fit(
        selected_X,
        y_train,
    )

    elapsed = (
        time.perf_counter() - start
    )

    sampling_report = None

    distribution_after = {
        "total_rows": distribution_before[
            "total_rows"
        ],
        "negative_count": distribution_before[
            "negative_count"
        ],
        "positive_count": distribution_before[
            "positive_count"
        ],
    }

    if "sampler" in pipeline.named_steps:

        sampler = pipeline.named_steps[
            "sampler"
        ]

        sampling_report = dict(
            sampler.sampling_report_
        )

        distribution_after = {
            "total_rows": int(
                sampling_report["rows_after"]
            ),
            "negative_count": int(
                sampling_report["negative_after"]
            ),
            "positive_count": int(
                sampling_report["positive_after"]
            ),
        }

    effective_scaler = config.scaler

    if "scaler" in pipeline.named_steps:

        if effective_scaler == "none":
            effective_scaler = "standard"

    pca_n_components = None

    if "pca" in pipeline.named_steps:

        pca_n_components = int(
            pipeline.named_steps[
                "pca"
            ].n_components_
        )

    return FittedModel(
        config=config,
        selector=selector,
        pipeline=pipeline,
        selected_features=selected_features,
        class_counts_before=distribution_before,
        class_counts_after=distribution_after,
        class_weights=class_weights,
        sampling_report=sampling_report,
        effective_scaler=effective_scaler,
        pca_n_components=pca_n_components,
        fit_time_seconds=elapsed,
    )


# ============================================================
# 7. SHARED PREDICTION
# ============================================================

def predict_shared_model(
    fitted_model,
    X,
):

    if not isinstance(
        fitted_model,
        FittedModel,
    ):
        raise TypeError(
            "Expected FittedModel."
        )

    start = time.perf_counter()

    selected_X = (
        fitted_model.selector.transform(X)
    )

    probability = (
        get_positive_class_probability(
            fitted_model.pipeline,
            selected_X,
        )
    )

    elapsed = (
        time.perf_counter() - start
    )

    probability = pd.Series(
        probability,
        index=X.index,
        name="y_probability",
        dtype=np.float64,
    )

    return probability, elapsed


# ============================================================
# 8. EXPERIMENT LOGGING
# ============================================================

def build_date_range(metadata):

    dates = pd.to_datetime(
        metadata["date"]
    )

    return [
        dates.min().strftime("%Y-%m-%d"),
        dates.max().strftime("%Y-%m-%d"),
    ]


def build_experiment_record(
    fitted_model,
    metrics,
    train_metadata,
    validation_metadata,
    inference_seconds,
    *,
    fold_id=None,
    threshold=DEFAULT_THRESHOLD,
    threshold_selection_split=None,
    threshold_selection_metric=None,
):

    config = fitted_model.config

    after = fitted_model.class_counts_after

    actual_ratio = (
        after["positive_count"]
        / after["negative_count"]
    )

    record = {
        "experiment_group":
            config.experiment_group,

        "model_name":
            config.model_name,

        "horizon":
            config.horizon,

        "feature_set":
            config.feature_set,

        "feature_count":
            len(fitted_model.selected_features),

        "selected_features":
            fitted_model.selected_features.copy(),

        "imbalance_strategy":
            config.imbalance_strategy,

        "sampling_method":
            config.sampling_method,

        "requested_ratio": (
            config.sampling_ratio
            if config.sampling_method != "none"
            else None
        ),

        "actual_ratio":
            float(actual_ratio),

        "class_counts_before":
            fitted_model.class_counts_before,

        "class_counts_after":
            fitted_model.class_counts_after,

        "class_weights":
            fitted_model.class_weights,

        "scaler":
            fitted_model.effective_scaler,

        "pca_variance":
            config.pca_variance,

        "pca_n_components":
            fitted_model.pca_n_components,

        "hyperparameters":
            fitted_model.pipeline.named_steps[
                "model"
            ].get_params(deep=False),

        "random_state":
            config.random_state,

        "fold_id":
            fold_id,

        "train_date_range":
            build_date_range(train_metadata),

        "validation_date_range":
            build_date_range(
                validation_metadata
            ),

        "threshold":
            float(threshold),

        "threshold_selection_metric":
            threshold_selection_metric,

        "threshold_selection_split":
            threshold_selection_split,

        "fit_time_seconds":
            fitted_model.fit_time_seconds,

        "inference_time_seconds":
            inference_seconds,

        "metrics":
            metrics,

        "status":
            "completed",
    }

    return record


# ============================================================
# 9. TEMPORAL CROSS-VALIDATION
# ============================================================

def run_temporal_cv(
    estimator,
    config,
    *,
    allow_training=False,
    save_results=True,
):

    require_training_authorization(
        allow_training
    )

    validate_experiment_config(config)

    dataset = load_dataset(
        config.horizon,
        "train",
        feature_set="full",
        for_cv=True,
    )

    folds = create_temporal_folds(
        dataset.metadata,
        config.horizon,
    )

    validate_fold_targets(
        folds,
        dataset.y,
        dataset.metadata,
    )

    rows = []

    for fold in folds:

        train_indices = fold.train_indices

        validation_indices = (
            fold.validation_indices
        )

        X_train = dataset.X.iloc[
            train_indices
        ]

        y_train = dataset.y.iloc[
            train_indices
        ]

        X_validation = dataset.X.iloc[
            validation_indices
        ]

        y_validation = dataset.y.iloc[
            validation_indices
        ]

        train_metadata = dataset.metadata.iloc[
            train_indices
        ]

        validation_metadata = (
            dataset.metadata.iloc[
                validation_indices
            ]
        )

        fitted = fit_shared_model(
            estimator,
            config,
            X_train,
            y_train,
            split="cv_train",
            allow_training=allow_training,
        )

        probability, inference_seconds = (
            predict_shared_model(
                fitted,
                X_validation,
            )
        )

        metrics = evaluate_predictions(
            y_validation,
            probability,
            threshold=DEFAULT_THRESHOLD,
        )

        experiment_id = None

        if save_results:

            record = build_experiment_record(
                fitted,
                {
                    "cv_validation": metrics
                },
                train_metadata,
                validation_metadata,
                inference_seconds,
                fold_id=fold.fold_id,
            )

            logged = log_experiment(
                record
            )

            experiment_id = logged[
                "experiment_id"
            ]

            save_predictions(
                experiment_id,
                config.experiment_group,
                "cv_validation",
                validation_metadata,
                y_validation,
                probability,
                config.horizon,
                threshold=DEFAULT_THRESHOLD,
                fold_id=fold.fold_id,
                probability_type="raw",
            )

        rows.append({
            "fold_id": fold.fold_id,
            "experiment_id": experiment_id,
            "horizon": config.horizon,
            "model_name": config.model_name,
            "feature_set": config.feature_set,
            "feature_count": len(
                fitted.selected_features
            ),
            "training_rows": len(y_train),
            "validation_rows": len(
                y_validation
            ),
            "fit_time_seconds":
                fitted.fit_time_seconds,
            "inference_time_seconds":
                inference_seconds,
            **metrics,
        })

        print(
            f"H{config.horizon:02d} | "
            f"{config.model_name} | "
            f"Fold {fold.fold_id} | "
            f"AP={metrics['average_precision']:.6f} | "
            f"F2={metrics['f2']:.6f}"
        )

    results = pd.DataFrame(rows)

    if len(results) != len(folds):
        raise RuntimeError(
            "Incomplete temporal CV."
        )

    summary = {
        "model_name": config.model_name,
        "horizon": config.horizon,
        "feature_set": config.feature_set,
        "fold_count": len(results),

        "mean_average_precision": float(
            results[
                "average_precision"
            ].mean()
        ),

        "std_average_precision": float(
            results[
                "average_precision"
            ].std(ddof=0)
        ),

        "mean_roc_auc": float(
            results["roc_auc"].mean()
        ),

        "mean_f2": float(
            results["f2"].mean()
        ),

        "mean_recall": float(
            results["recall"].mean()
        ),

        "mean_precision": float(
            results["precision"].mean()
        ),

        "total_fit_time_seconds": float(
            results[
                "fit_time_seconds"
            ].sum()
        ),
    }

    cv_result = CVResult(
        config=config,
        fold_results=results,
        summary=summary,
        estimator_parameters=(
            estimator.get_params(deep=False)
        ),
    )

    if save_results:
        from model_persistence import save_cv_results, create_artifact_id
        from model_config import MODELING_DIR
        directory = MODELING_DIR / "CV_Results" / create_artifact_id(config)
        save_cv_results(cv_result, directory)
        cv_result.output_directory = directory
    return cv_result


# ============================================================
# 10. SELECT CV CONFIGURATION
# ============================================================

def select_best_cv_result(results):

    results = list(results)

    if not results:
        raise ValueError(
            "No CV results supplied."
        )

    if not all(
        isinstance(result, CVResult)
        for result in results
    ):
        raise TypeError(
            "Expected CVResult objects."
        )

    horizons = {
        result.config.horizon
        for result in results
    }

    if len(horizons) != 1:
        raise ValueError(
            "Compare configurations within "
            "the same horizon."
        )

    for result in results:

        if (
            result.summary["fold_count"] != 4
            or set(
                result.fold_results["fold_id"]
            ) != {1, 2, 3, 4}
        ):
            raise ValueError(
                "Incomplete CV result."
            )

        values = [
            result.summary[
                "mean_average_precision"
            ],
            result.summary["mean_f2"],
            result.summary[
                "std_average_precision"
            ],
        ]

        if not np.isfinite(values).all():
            raise ValueError(
                "Non-finite CV metrics."
            )

    ranked = sorted(
        results,
        key=lambda result: (
            -result.summary[
                "mean_average_precision"
            ],
            -result.summary["mean_f2"],
            result.summary[
                "std_average_precision"
            ],
        ),
    )

    return ranked[0]


# ============================================================
# 11. FINAL TRAINING AND CALIBRATION
# ============================================================

def fit_final_model(
    estimator,
    config,
    cv_result,
    *,
    allow_training=False,
):

    require_training_authorization(
        allow_training
    )

    validate_experiment_config(config)

    if not isinstance(cv_result, CVResult):
        raise TypeError(
            "A completed CVResult is required."
        )

    if cv_result.config != config:
        raise ValueError(
            "Final configuration differs "
            "from CV configuration."
        )

    from model_persistence import validate_cv_result
    validate_cv_result(cv_result)

    if cv_result.summary["fold_count"] != 4:
        raise ValueError(
            "Incomplete temporal CV."
        )

    if (
        estimator.get_params(deep=False)
        != cv_result.estimator_parameters
    ):
        raise ValueError(
            "Estimator parameters differ "
            "from CV parameters."
        )

    train = load_dataset(
        config.horizon,
        "train",
        feature_set="full",
    )

    validation = load_dataset(
        config.horizon,
        "validation",
        feature_set="full",
    )

    fitted = fit_shared_model(
        estimator,
        config,
        train.X,
        train.y,
        split="train",
        allow_training=allow_training,
    )

    raw_probability, inference_seconds = (
        predict_shared_model(
            fitted,
            validation.X,
        )
    )

    calibration_result = (
        run_calibration_protocol(
            validation.metadata,
            validation.y,
            raw_probability,
            config.horizon,
            source_split="validation",
            random_state=config.random_state,
        )
    )

    calibration_result[
        "validation_inference_seconds"
    ] = inference_seconds

    final_model = FinalModel(
        config=config,
        fitted_model=fitted,

        calibration_result=calibration_result,

        selected_calibrator=calibration_result[
            "selected_calibrator"
        ],

        selected_method=calibration_result[
            "selected_method"
        ],

        selected_threshold=float(
            calibration_result[
                "selected_threshold"
            ]
        ),

        cv_summary=cv_result.summary.copy(),
    )

    from model_persistence import save_final_model
    final_model.artifact_info = save_final_model(final_model, cv_result)
    return final_model


# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================

def _evaluate_final_test(
    final_model,
    *,
    allow_test=False,
):

    require_test_authorization(
        allow_test
    )

    if not isinstance(
        final_model,
        FinalModel,
    ):
        raise TypeError(
            "Expected FinalModel."
        )

    if final_model.test_evaluated:

        raise RuntimeError(
            "This model has already been "
            "evaluated on the final test."
        )

    config = final_model.config

    test = load_dataset(
        config.horizon,
        "test",
        feature_set="full",
    )

    raw_probability, inference_seconds = (
        predict_shared_model(
            final_model.fitted_model,
            test.X,
        )
    )

    calibrated_probability = (
        final_model.selected_calibrator.predict(
            raw_probability,
            split="test",
        )
    )

    calibrated_probability = pd.Series(
        calibrated_probability,
        index=test.y.index,
        name="y_probability",
    )

    threshold = (
        final_model.selected_threshold
    )

    raw_metrics = evaluate_predictions(
        test.y,
        raw_probability,
        threshold=DEFAULT_THRESHOLD,
    )

    calibrated_default_metrics = (
        evaluate_predictions(
            test.y,
            calibrated_probability,
            threshold=DEFAULT_THRESHOLD,
        )
    )

    optimized_metrics = (
        evaluate_predictions(
            test.y,
            calibrated_probability,
            threshold=threshold,
        )
    )

    raw_calibration_metrics = (
        evaluate_calibration(
            test.y,
            raw_probability,
        )
    )

    calibrated_metrics = (
        evaluate_calibration(
            test.y,
            calibrated_probability,
        )
    )

    final_model.test_evaluated = True

    return {
        "horizon": config.horizon,

        "model_name": config.model_name,

        "selected_method":
            final_model.selected_method,

        "selected_threshold":
            threshold,

        "raw_default_metrics":
            raw_metrics,

        "calibrated_default_metrics":
            calibrated_default_metrics,

        "calibrated_optimized_metrics":
            optimized_metrics,

        "raw_calibration_metrics":
            raw_calibration_metrics,

        "calibrated_metrics":
            calibrated_metrics,

        "metadata":
            test.metadata.copy(),

        "y_true":
            test.y.copy(),

        "raw_probability":
            raw_probability,

        "calibrated_probability":
            calibrated_probability,

        "inference_time_seconds":
            inference_seconds,

        "model_refitted": False,

        "calibrator_refitted": False,

        "threshold_reoptimized": False,
    }


def evaluate_final_test(artifact_id, *, allow_test=False, trusted_artifact=False):
    """Public test entry point; use a registered artifact ID."""
    require_test_authorization(allow_test)
    from model_persistence import evaluate_saved_model
    return evaluate_saved_model(artifact_id, allow_test=allow_test,
                                trusted_artifact=trusted_artifact)


# ============================================================
# 13. CONSOLE REPORTS
# ============================================================

def print_cv_summary(result):

    print("\n" + "=" * 70)

    print("TEMPORAL CV SUMMARY")

    print("=" * 70)

    for key, value in result.summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")


def print_final_model_summary(final_model):

    print("\n" + "=" * 70)

    print("FINAL MODEL AND CALIBRATION")

    print("=" * 70)

    print(
        "Model:",
        final_model.config.model_name,
    )

    print(
        "Horizon:",
        final_model.config.horizon,
    )

    print(
        "Feature count:",
        len(
            final_model.fitted_model
            .selected_features
        ),
    )

    print(
        "Calibration method:",
        final_model.selected_method,
    )

    print(
        "Selected threshold:",
        final_model.selected_threshold,
    )

    print(
        "Final test evaluated:",
        final_model.test_evaluated,
    )


# ============================================================
# 14. IMPORT SMOKE CHECK
# ============================================================

def main():

    print("=" * 70)

    print("SHARED MODEL PIPELINE")

    print("=" * 70)

    print(
        "Module imported successfully."
    )

    print(
        "Temporal CV: AVAILABLE"
    )

    print(
        "Fold-safe feature selection: AVAILABLE"
    )

    print(
        "Shared sampling pipeline: AVAILABLE"
    )

    print(
        "Protocol C calibration: AVAILABLE"
    )

    print(
        "Experiment logging: AVAILABLE"
    )

    print(
        "Predictive model training: "
        "DISABLED BY DEFAULT"
    )

    print(
        "Final test access: "
        "DISABLED BY DEFAULT"
    )

    print("\nPredictive models trained: 0")

    print("Calibration models fitted: 0")

    print("Datasets loaded: 0")

    print("Datasets modified: 0")

    print(
        "\nFunctional integration validation "
        "is required before real experiments."
    )


if __name__ == "__main__":

    main()