
"""
Shared configuration for Wildfire Risk Prediction.

This module defines common settings for all team members.
It does not train models, modify datasets or apply sampling.
"""

from datetime import date, timedelta

from pathlib import Path

# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_READY_DIR = PROCESSED_DIR / "model_ready"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

POST_FE_EDA_DIR = (
    OUTPUT_DIR / "EDA" / "Post_Feature_Engineering"
)

FEATURE_REDUNDANCY_DIR = (
    POST_FE_EDA_DIR / "Feature_Redundancy"
)

MODELING_DIR = OUTPUT_DIR / "Modeling"

# =========================================================
# 2. GENERAL SETTINGS
# =========================================================

RANDOM_STATE = 42

HORIZONS = (1, 3, 7, 14, 30)
ROLLING_WINDOWS = (3, 7, 14, 30)

PILOT_HORIZON = 7

TARGET_COLUMN = "fire_detected"

NEGATIVE_CLASS = 0
POSITIVE_CLASS = 1

METADATA_COLUMNS = (
    "cell_id",
    "date",
    "latitude",
    "longitude",
    "province",
    "block_id",
)

FORBIDDEN_FEATURES = (
    "fire_count",
    "frp_max",
    "forecast_origin",
    TARGET_COLUMN,
    *METADATA_COLUMNS,
)

# =========================================================
# 3. TEMPORAL SPLIT SETTINGS
# =========================================================

SPLITS = ("train", "validation", "test")

SPLIT_DATES = {
    "train": {
        "start": "2019-03-01",
        "end": "2023-12-31",
    },
    "validation": {
        "start": "2024-01-31",
        "end": "2024-12-31",
    },
    "test": {
        "start": "2025-01-31",
        "end": "2025-12-31",
    },
}

EXPECTED_SPLIT_ROWS = {
    "train": 574275,
    "validation": 109200,
    "test": 108875,
}

EXPECTED_POSITIVE_COUNTS = {
    "train": 59388,
    "validation": 14773,
    "test": 12067,
}

EXPECTED_CELL_COUNT = 325
EXPECTED_FEATURE_COUNT = 180
EXPECTED_TOTAL_COLUMNS = 187

STRICT_FORECAST_ORIGIN = True

# Agreed expanding-window CV dates; shared across horizons.
CV_FOLDS = (
    {
        "fold_id": 1,
        "train_start": "2019-03-01",
        "train_end": "2019-12-31",
        "validation_start": "2020-01-31",
        "validation_end": "2020-12-31",
    },
    {
        "fold_id": 2,
        "train_start": "2019-03-01",
        "train_end": "2020-12-31",
        "validation_start": "2021-01-31",
        "validation_end": "2021-12-31",
    },
    {
        "fold_id": 3,
        "train_start": "2019-03-01",
        "train_end": "2021-12-31",
        "validation_start": "2022-01-31",
        "validation_end": "2022-12-31",
    },
    {
        "fold_id": 4,
        "train_start": "2019-03-01",
        "train_end": "2022-12-31",
        "validation_start": "2023-01-31",
        "validation_end": "2023-12-31",
    },
)

# Calibration protocol is not finalized yet.
CALIBRATION_CONFIG = None

# =========================================================
# 4. FEATURE SETTINGS
# =========================================================

DYNAMIC_VARIABLES = (
    "temp_max",
    "temp_mean",
    "humidity_mean",
    "dew_point_mean",
    "precipitation_sum",
    "wind_speed_max",
    "wind_gusts_max",
    "evapotranspiration_et0",
    "soil_moisture_surface",
    "soil_moisture_root_zone",
    "soil_temperature",
    "vpd_max",
)

CALENDAR_FEATURES = (
    "month",
    "day_of_year",
    "season",
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos",
)

STATIC_FEATURES = ("elevation",)

DEFAULT_FEATURE_SET = "full"

FEATURE_SETS = (
    "full",
    "mathematical_reduced",
    "basic_reduced",
    "dynamic_only",
    "dynamic_reduced",
    "calendar_only",
    "without_elevation",
    "elevation_only",
    "calendar_elevation",
    "correlation_reduced_95",
    "correlation_reduced_99",
)

# Counts refer to final training feature lists; data-dependent CV counts may vary.
FIXED_FEATURE_COUNTS = {
    "full": 180,
    "mathematical_reduced": 176,
    "basic_reduced": 175,
    "dynamic_only": 172,
    "dynamic_reduced": 167,
    "calendar_only": 7,
    "without_elevation": 179,
    "elevation_only": 1,
    "calendar_elevation": 8,
}

VIRTUAL_FEATURE_SETS = (
    "calendar_elevation",
)

# These supervised feature sets must be recomputed
# inside each training fold when used in CV.
SUPERVISED_FEATURE_SETS = (
    "correlation_reduced_95",
    "correlation_reduced_99",
)

DATA_DEPENDENT_FEATURE_SETS = (
    "basic_reduced",
    "dynamic_reduced",
    "correlation_reduced_95",
    "correlation_reduced_99",
)

# =========================================================
# 5. SAMPLING SETTINGS
# =========================================================

SAMPLING_METHODS = (
    "none",
    "ros",
    "rus",
    "smote",
    "borderline_smote",
    "adasyn",
)

SAMPLING_RATIOS = (0.25, 0.50, 1.00)

DEFAULT_SAMPLING_RATIO = 0.50

K_NEIGHBORS = 5
M_NEIGHBORS = 10

SYNTHETIC_SAMPLING_METHODS = (
    "smote",
    "borderline_smote",
    "adasyn",
)

# Synthetic interpolation should not be applied
# to calendar or static elevation features.
SYNTHETIC_EXCLUDED_FEATURES = (
    *CALENDAR_FEATURES,
    *STATIC_FEATURES,
)

# Class weighting and built-in balancing are
# separate from external resampling methods.
IMBALANCE_STRATEGIES = (
    "none",
    "class_weight",
    "built_in",
    *SAMPLING_METHODS[1:],
)

# =========================================================
# 6. SCALING AND PCA SETTINGS
# =========================================================

SCALING_METHODS = (
    "none",
    "standard",
    "robust",
)

DEFAULT_SCALER = "standard"

PCA_VARIANCE_TARGETS = (
    0.90,
    0.95,
    0.99,
)

DEFAULT_PCA_VARIANCE = 0.95

# =========================================================
# 7. EVALUATION SETTINGS
# =========================================================

PRIMARY_METRIC = "average_precision"
SECONDARY_METRIC = "f2"

F_BETA = 2.0

METRICS = (
    "average_precision",
    "roc_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "f2",
    "false_positive_rate",
    "false_negative_rate",
    "predicted_positive_rate",
    "brier_score",
    "tn",
    "fp",
    "fn",
    "tp",
)

DEFAULT_THRESHOLD = 0.50
THRESHOLD_METRIC = "f2"

THRESHOLD_MIN = 0.0
THRESHOLD_MAX = 1.0

ZERO_DIVISION = 0

# =========================================================
# 8. MODELING OUTPUT DIRECTORIES
# =========================================================

MODELING_SUBDIRECTORIES = (
    "Pipeline_Validation",
    "Baselines",
    "Sampling_Experiments",
    "Sude_Experiments",
    "Seyma_Experiments",
    "Deniz_Experiments",
    "PCA_Experiments",
    "Feature_Reduction",
    "Calibration",
    "SHAP",
    "Ensemble",
    "Final_Comparison",
)

EXPERIMENT_SUBDIRECTORIES = (
    "tables",
    "figures",
    "parameters",
    "predictions",
)

# =========================================================
# 9. PATH HELPER FUNCTIONS
# =========================================================

def validate_horizon(horizon):
    if horizon not in HORIZONS:
        raise ValueError(
            f"Invalid horizon: {horizon}. "
            f"Allowed horizons: {HORIZONS}"
        )


def get_dataset_path(horizon, split):
    validate_horizon(horizon)

    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split}")

    return (
        MODEL_READY_DIR
        / f"horizon_{horizon}d"
        / f"{split}.parquet"
    )


def get_feature_set_path(horizon, feature_set):
    validate_horizon(horizon)

    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set: {feature_set}"
        )

    if feature_set in VIRTUAL_FEATURE_SETS:
        raise ValueError(
            f"{feature_set} is a virtual feature set "
            "and does not have a physical JSON file."
        )

    return (
        FEATURE_REDUNDANCY_DIR
        / f"horizon_{horizon}d"
        / "feature_sets"
        / f"{feature_set}.json"
    )


def get_experiment_dir(experiment_group):
    if experiment_group not in MODELING_SUBDIRECTORIES:
        raise ValueError(
            f"Unknown experiment group: {experiment_group}"
        )

    return MODELING_DIR / experiment_group


def create_output_directories():
    for group in MODELING_SUBDIRECTORIES:
        group_dir = MODELING_DIR / group

        for subdirectory in EXPERIMENT_SUBDIRECTORIES:
            (group_dir / subdirectory).mkdir(
                parents=True,
                exist_ok=True,
            )

# =========================================================
# 10. CONFIGURATION VALIDATION
# =========================================================

def validate_config():
    checks = []

    def check(name, condition):
        passed = bool(condition)
        checks.append((name, passed))

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    print("=" * 70)
    print("SHARED MODEL CONFIGURATION VALIDATION")
    print("=" * 70)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Model-ready data: {MODEL_READY_DIR}")
    print(f"Modeling outputs: {MODELING_DIR}")
    print()

    check(
        "Project root exists",
        PROJECT_ROOT.is_dir(),
    )

    check(
        "Model-ready directory exists",
        MODEL_READY_DIR.is_dir(),
    )

    check(
        "Feature redundancy directory exists",
        FEATURE_REDUNDANCY_DIR.is_dir(),
    )

    print("\nDATASET FILE CHECKS")
    print("-" * 70)

    for horizon in HORIZONS:
        for split in SPLITS:
            path = get_dataset_path(horizon, split)

            check(
                f"Horizon {horizon}d - {split}",
                path.is_file(),
            )

    print("\nFEATURE SET FILE CHECKS")
    print("-" * 70)

    for horizon in HORIZONS:
        for feature_set in FEATURE_SETS:

            if feature_set in VIRTUAL_FEATURE_SETS:
                continue

            path = get_feature_set_path(
                horizon,
                feature_set,
            )

            check(
                f"Horizon {horizon}d - {feature_set}",
                path.is_file(),
            )

    print("\nCONFIGURATION CHECKS")
    print("-" * 70)

    check(
        "Five unique horizons",
        len(set(HORIZONS)) == 5,
    )

    check(
        "Four unique rolling windows",
        len(set(ROLLING_WINDOWS)) == 4,
    )

    check(
        "Twelve dynamic variables",
        len(DYNAMIC_VARIABLES) == 12,
    )

    check(
        "Seven calendar features",
        len(CALENDAR_FEATURES) == 7,
    )

    check(
        "Six metadata columns",
        len(METADATA_COLUMNS) == 6,
    )

    check(
        "Expected total column count",
        EXPECTED_FEATURE_COUNT
        + len(METADATA_COLUMNS)
        + 1
        == EXPECTED_TOTAL_COLUMNS,
    )

    check(
        "Common split row count",
        sum(EXPECTED_SPLIT_ROWS.values()) == 792350,
    )

    check(
        "Positive counts are valid",
        all(
            0 < EXPECTED_POSITIVE_COUNTS[split]
            < EXPECTED_SPLIT_ROWS[split]
            for split in SPLITS
        ),
    )

    check(
        "Sampling ratios are valid",
        all(0 < ratio <= 1 for ratio in SAMPLING_RATIOS),
    )

    check(
        "Default sampling ratio is supported",
        DEFAULT_SAMPLING_RATIO in SAMPLING_RATIOS,
    )

    check(
        "PCA variance targets are valid",
        all(0 < value < 1 for value in PCA_VARIANCE_TARGETS),
    )

    check(
        "Default threshold is valid",
        0 <= DEFAULT_THRESHOLD <= 1,
    )

    check(
        "Primary metric is supported",
        PRIMARY_METRIC in METRICS,
    )

    check(
        "Threshold metric is supported",
        THRESHOLD_METRIC in METRICS,
    )

    check(
        "Target excluded from input features",
        TARGET_COLUMN in FORBIDDEN_FEATURES,
    )

    check(
        "Direct leakage features excluded",
        {"fire_count", "frp_max"}.issubset(
            FORBIDDEN_FEATURES
        ),
    )


    # =====================================================
    # EXTENDED FEATURE SET VALIDATION
    # =====================================================

    print("\nEXTENDED FEATURE SET CHECKS")
    print("-" * 70)

    check(
        "Eleven unique feature sets",
        len(FEATURE_SETS) == 11
        and len(set(FEATURE_SETS)) == 11,
    )

    check(
        "Virtual feature sets are registered",
        set(VIRTUAL_FEATURE_SETS).issubset(
            FEATURE_SETS
        ),
    )

    check(
        "Calendar elevation is a virtual feature set",
        "calendar_elevation" in VIRTUAL_FEATURE_SETS,
    )

    check(
        "Exactly ten physical feature sets",
        len(
            set(FEATURE_SETS)
            - set(VIRTUAL_FEATURE_SETS)
        ) == 10,
    )

    calendar_elevation_features = (
        *CALENDAR_FEATURES,
        *STATIC_FEATURES,
    )

    check(
        "Calendar elevation contains eight features",
        len(calendar_elevation_features) == 8,
    )

    check(
        "Calendar elevation features are unique",
        len(set(calendar_elevation_features)) == 8,
    )

    check(
        "Calendar elevation feature count matches config",
        FIXED_FEATURE_COUNTS.get("calendar_elevation")
        == len(calendar_elevation_features),
    )

    check(
        "Calendar elevation excludes forbidden features",
        not set(calendar_elevation_features).intersection(
            FORBIDDEN_FEATURES
        ),
    )

    check(
        "Fixed feature count names are registered",
        set(FIXED_FEATURE_COUNTS).issubset(
            FEATURE_SETS
        ),
    )

    check(
        "Fixed feature counts are valid",
        all(
            isinstance(count, int)
            and 0 < count <= EXPECTED_FEATURE_COUNT
            for count in FIXED_FEATURE_COUNTS.values()
        ),
    )

    check(
        "Data-dependent feature sets are registered",
        set(DATA_DEPENDENT_FEATURE_SETS).issubset(
            FEATURE_SETS
        ),
    )

    check(
        "Four unique data-dependent feature sets",
        len(DATA_DEPENDENT_FEATURE_SETS) == 4
        and len(set(DATA_DEPENDENT_FEATURE_SETS)) == 4,
    )

    check(
        "Expected data-dependent feature sets",
        set(DATA_DEPENDENT_FEATURE_SETS) == {
            "basic_reduced",
            "dynamic_reduced",
            "correlation_reduced_95",
            "correlation_reduced_99",
        },
    )

    check(
        "Supervised feature sets are data-dependent",
        set(SUPERVISED_FEATURE_SETS).issubset(
            DATA_DEPENDENT_FEATURE_SETS
        ),
    )

    check(
        "Expected supervised feature sets",
        set(SUPERVISED_FEATURE_SETS) == {
            "correlation_reduced_95",
            "correlation_reduced_99",
        },
    )

    check(
        "Virtual feature sets are not data-dependent",
        not set(VIRTUAL_FEATURE_SETS).intersection(
            DATA_DEPENDENT_FEATURE_SETS
        ),
    )

    check(
        "Forecast origin excluded from input features",
        "forecast_origin" in FORBIDDEN_FEATURES,
    )

    check(
        "Forecast origin is not a physical metadata column",
        "forecast_origin" not in METADATA_COLUMNS,
    )

    check(
        "All metadata excluded from model features",
        set(METADATA_COLUMNS).issubset(
            FORBIDDEN_FEATURES
        ),
    )

    check(
        "Synthetic sampling exclusions are correct",
        set(SYNTHETIC_EXCLUDED_FEATURES)
        == set(calendar_elevation_features),
    )

    # =====================================================
    # TEMPORAL CROSS-VALIDATION CONFIGURATION
    # =====================================================

    print("\nTEMPORAL CV CONFIGURATION CHECKS")
    print("-" * 70)

    check(
        "CV folds are defined as a tuple",
        isinstance(CV_FOLDS, tuple),
    )

    check(
        "Exactly four CV folds",
        isinstance(CV_FOLDS, tuple)
        and len(CV_FOLDS) == 4,
    )

    check(
        "Strict forecast origin enabled",
        STRICT_FORECAST_ORIGIN is True,
    )

    required_fold_keys = {
        "fold_id",
        "train_start",
        "train_end",
        "validation_start",
        "validation_end",
    }

    valid_fold_structure = (
        isinstance(CV_FOLDS, tuple)
        and len(CV_FOLDS) == 4
        and all(
            isinstance(fold, dict)
            and required_fold_keys.issubset(fold)
            and type(fold["fold_id"]) is int
            and 1 <= fold["fold_id"] <= 4
            for fold in CV_FOLDS
        )
    )

    check(
        "All folds contain required configuration fields",
        valid_fold_structure,
    )

    if valid_fold_structure:

        fold_ids = [
            fold["fold_id"]
            for fold in CV_FOLDS
        ]

        check(
            "Fold IDs are unique",
            len(set(fold_ids)) == 4,
        )

        check(
            "Fold IDs are sequential",
            fold_ids == [1, 2, 3, 4],
        )

        global_train_start = date.fromisoformat(
            SPLIT_DATES["train"]["start"]
        )

        global_train_end = date.fromisoformat(
            SPLIT_DATES["train"]["end"]
        )

        global_validation_start = date.fromisoformat(
            SPLIT_DATES["validation"]["start"]
        )

        global_test_start = date.fromisoformat(
            SPLIT_DATES["test"]["start"]
        )

        previous_train_end = None
        previous_validation_end = None

        for fold in CV_FOLDS:

            fold_id = fold["fold_id"]

            print(f"\nFOLD {fold_id}")
            print("-" * 40)

            try:

                train_start = date.fromisoformat(
                    fold["train_start"]
                )

                train_end = date.fromisoformat(
                    fold["train_end"]
                )

                validation_start = date.fromisoformat(
                    fold["validation_start"]
                )

                validation_end = date.fromisoformat(
                    fold["validation_end"]
                )

            except (ValueError, TypeError) as error:

                check(
                    f"Fold {fold_id}: valid date format",
                    False,
                )

                print(f"Date parsing error: {error}")
                continue

            check(
                f"Fold {fold_id}: valid date format",
                True,
            )

            check(
                f"Fold {fold_id}: valid training dates",
                train_start <= train_end,
            )

            check(
                f"Fold {fold_id}: valid validation dates",
                validation_start <= validation_end,
            )

            check(
                f"Fold {fold_id}: train and validation do not overlap",
                train_end < validation_start,
            )

            check(
                f"Fold {fold_id}: common training start",
                train_start == global_train_start,
            )

            check(
                f"Fold {fold_id}: within global training period",
                global_train_start
                <= train_start
                <= train_end
                < validation_start
                <= validation_end
                <= global_train_end,
            )

            check(
                f"Fold {fold_id}: excludes global validation period",
                validation_end < global_validation_start,
            )

            check(
                f"Fold {fold_id}: excludes global test period",
                validation_end < global_test_start,
            )

            check(
                f"Fold {fold_id}: validation starts on January 31",
                validation_start.month == 1
                and validation_start.day == 31,
            )

            check(
                f"Fold {fold_id}: validation ends on December 31",
                validation_end.month == 12
                and validation_end.day == 31,
            )

            check(
                f"Fold {fold_id}: validation covers expected year",
                validation_start.year
                == validation_end.year
                == 2019 + fold_id,
            )

            check(
                f"Fold {fold_id}: training ends in previous year",
                train_end == date(
                    2018 + fold_id,
                    12,
                    31,
                ),
            )

            check(
                f"Fold {fold_id}: common 30-day boundary",
                validation_start - train_end
                == timedelta(days=max(HORIZONS) + 1),
            )

            if previous_train_end is not None:

                check(
                    f"Fold {fold_id}: expanding training window",
                    train_end > previous_train_end,
                )

            if previous_validation_end is not None:

                check(
                    f"Fold {fold_id}: previous validation period included",
                    train_end == previous_validation_end,
                )

                check(
                    f"Fold {fold_id}: validation periods do not overlap",
                    validation_start > previous_validation_end,
                )

            # Validate forecast origin for every horizon.

            for horizon in HORIZONS:

                first_forecast_origin = (
                    validation_start
                    - timedelta(days=horizon)
                )

                check(
                    f"Fold {fold_id}: H{horizon} strict forecast origin",
                    train_end < first_forecast_origin,
                )

                print(
                    f"  H{horizon:02d} | "
                    f"Train end: {train_end} | "
                    f"First validation origin: "
                    f"{first_forecast_origin}"
                )

            previous_train_end = train_end
            previous_validation_end = validation_end

    # =====================================================
    # VIRTUAL FEATURE SET PATH PROTECTION
    # =====================================================

    print("\nVIRTUAL FEATURE SET PATH CHECKS")
    print("-" * 70)

    for horizon in HORIZONS:

        for feature_set in VIRTUAL_FEATURE_SETS:

            try:

                get_feature_set_path(
                    horizon,
                    feature_set,
                )

            except ValueError:

                check(
                    f"H{horizon}: virtual JSON path rejected",
                    True,
                )

            else:

                check(
                    f"H{horizon}: virtual JSON path rejected",
                    False,
                )

    check(
        "Calibration protocol remains pending",
        CALIBRATION_CONFIG is None,
    )


    passed = sum(result for _, result in checks)
    failed = len(checks) - passed

    print("\n" + "=" * 70)
    print("CONFIGURATION SUMMARY")
    print("=" * 70)

    physical_feature_sets = [
        feature_set
        for feature_set in FEATURE_SETS
        if feature_set not in VIRTUAL_FEATURE_SETS
    ]

    print(f"Horizons: {len(HORIZONS)}")

    print(
        f"Dataset files expected: "
        f"{len(HORIZONS) * len(SPLITS)}"
    )

    print(f"Feature sets: {len(FEATURE_SETS)}")

    print(
        f"Physical feature set files expected: "
        f"{len(HORIZONS) * len(physical_feature_sets)}"
    )

    print(
        f"Virtual feature set configurations: "
        f"{len(HORIZONS) * len(VIRTUAL_FEATURE_SETS)}"
    )

    print(f"Temporal CV folds: {len(CV_FOLDS) if isinstance(CV_FOLDS, tuple) else 0}")

    print(
        f"Data-dependent feature sets: "
        f"{len(DATA_DEPENDENT_FEATURE_SETS)}"
    )

    print(
        f"Supervised feature sets: "
        f"{len(SUPERVISED_FEATURE_SETS)}"
    )

    print(f"Total checks: {len(checks)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print("\nConfirmed team decisions:")
    print("- Four expanding-window temporal CV folds")
    print("- Common validation dates across horizons")
    print("- Strict forecast origin policy")
    print("- Virtual calendar_elevation feature set")
    print("- Fold-specific data-dependent feature selection")
    print("\nPending team decisions:")
    print("- Calibration protocol")

    print("\nModels trained: 0")
    print("Sampling applied: 0")
    print("Datasets modified: 0")

    if failed:
        print("\nCONFIGURATION VALIDATION FAILED")
        raise SystemExit(1)

    create_output_directories()

    print("\nModeling output directories created.")
    print("CONFIGURATION VALIDATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    validate_config()
