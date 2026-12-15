
import os
import pandas as pd

# ============================================================
# MULTI-HORIZON DATA LEAKAGE ANALYSIS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "final_cleaned",
    "final_cleaned_master_table.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "Data_Leakage",
    "Multi_Horizon"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

HORIZONS = [1, 3, 7, 14, 30]

ROLLING_WINDOWS = [3, 7, 14, 30]

MAX_WINDOW = max(ROLLING_WINDOWS)

TRAIN_START = pd.Timestamp("2019-01-01")
TRAIN_END = pd.Timestamp("2023-12-31")

VALIDATION_START = pd.Timestamp("2024-01-01")
VALIDATION_END = pd.Timestamp("2024-12-31")

TEST_START = pd.Timestamp("2025-01-01")
TEST_END = pd.Timestamp("2025-12-31")

print("=" * 75)
print("MULTI-HORIZON DATA LEAKAGE ANALYSIS")
print("=" * 75)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "cell_id",
        "date",
        "fire_detected"
    ]
)

df["date"] = pd.to_datetime(
    df["date"],
    errors="raise"
)

df = df.sort_values(
    ["cell_id", "date"]
).reset_index(drop=True)

print("\n1. DATASET OVERVIEW")
print("-" * 75)

print(f"Rows: {len(df):,}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

print(f"Prediction horizons: {HORIZONS}")
print(f"Rolling windows: {ROLLING_WINDOWS}")

print(
    f"Total horizon-window combinations: "
    f"{len(HORIZONS) * len(ROLLING_WINDOWS)}"
)

# ------------------------------------------------------------
# 2. BASIC DATA VALIDATION
# ------------------------------------------------------------

print("\n2. BASIC DATA VALIDATION")
print("-" * 75)

duplicate_count = int(
    df.duplicated(
        ["cell_id", "date"]
    ).sum()
)

missing_count = int(
    df.isna().sum().sum()
)

invalid_target_count = int(
    (~df["fire_detected"].isin([0, 1])).sum()
)

grouped = df.groupby(
    "cell_id",
    sort=False
)

previous_date = grouped["date"].shift(1)

date_difference = (
    df["date"] - previous_date
).dt.days

nonconsecutive_count = int(
    (
        previous_date.notna()
        & (date_difference != 1)
    ).sum()
)

print(f"Duplicate cell-date records: {duplicate_count}")
print(f"Missing values: {missing_count}")
print(f"Invalid targets: {invalid_target_count}")
print(f"Nonconsecutive records: {nonconsecutive_count}")

if (
    duplicate_count > 0
    or missing_count > 0
    or invalid_target_count > 0
    or nonconsecutive_count > 0
):

    raise ValueError(
        "Dataset integrity check failed."
    )

# ------------------------------------------------------------
# 3. TEMPORAL SPLIT MASKS
# ------------------------------------------------------------

split_masks = {
    "train": df["date"].between(
        TRAIN_START,
        TRAIN_END
    ),

    "validation": df["date"].between(
        VALIDATION_START,
        VALIDATION_END
    ),

    "test": df["date"].between(
        TEST_START,
        TEST_END
    )
}

if sum(
    int(mask.sum())
    for mask in split_masks.values()
) != len(df):

    raise ValueError(
        "Some records are outside the expected split dates."
    )

# ------------------------------------------------------------
# 4. HORIZON-WINDOW FEASIBILITY
# ------------------------------------------------------------

print("\n3. HORIZON-WINDOW FEASIBILITY")
print("-" * 75)

available_history = grouped.cumcount()

combination_results = []

for horizon in HORIZONS:

    latest_source_date = grouped["date"].shift(
        horizon
    )

    for window in ROLLING_WINDOWS:

        required_history = horizon + window - 1

        earliest_source_date = grouped["date"].shift(
            required_history
        )

        latest_date_correct = (
            (df["date"] - latest_source_date).dt.days
            == horizon
        )

        earliest_date_correct = (
            (df["date"] - earliest_source_date).dt.days
            == required_history
        )

        valid_history = (
            (available_history >= required_history)
            & latest_date_correct
            & earliest_date_correct
        )

        temporal_violation = (
            latest_source_date.notna()
            & (
                latest_source_date
                > df["date"] - pd.to_timedelta(
                    horizon,
                    unit="D"
                )
            )
        )

        print(
            f"\nHorizon={horizon} days | "
            f"Window={window} days | "
            f"Required history={required_history} days"
        )

        for split_name, split_mask in split_masks.items():

            usable_mask = (
                split_mask
                & valid_history
            )

            total_rows = int(split_mask.sum())

            usable_rows = int(usable_mask.sum())

            insufficient_rows = (
                total_rows - usable_rows
            )

            positive_rows = int(
                df.loc[
                    usable_mask,
                    "fire_detected"
                ].sum()
            )

            negative_rows = (
                usable_rows - positive_rows
            )

            violations = int(
                (
                    split_mask
                    & temporal_violation
                ).sum()
            )

            combination_results.append({
                "prediction_horizon": horizon,
                "rolling_window": window,
                "required_history_days": required_history,
                "split": split_name,
                "total_rows": total_rows,
                "usable_rows": usable_rows,
                "insufficient_history_rows": insufficient_rows,
                "positive_rows": positive_rows,
                "negative_rows": negative_rows,
                "positive_rate_percent": (
                    positive_rows / usable_rows * 100
                    if usable_rows else 0
                ),
                "source_date_violations": violations,
                "passed": violations == 0
            })

            print(
                f"{split_name.upper()}: "
                f"Usable={usable_rows:,}, "
                f"Insufficient={insufficient_rows:,}, "
                f"Violations={violations}"
            )

combination_df = pd.DataFrame(
    combination_results
)

combination_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "horizon_window_feasibility.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 5. FORECAST DATE ALIGNMENT EXAMPLES
# ------------------------------------------------------------

print("\n4. FORECAST DATE ALIGNMENT")
print("-" * 75)

example_target_date = pd.Timestamp(
    "2025-07-31"
)

alignment_results = []

for horizon in HORIZONS:

    forecast_origin = (
        example_target_date
        - pd.Timedelta(days=horizon)
    )

    for window in ROLLING_WINDOWS:

        earliest_observation = (
            forecast_origin
            - pd.Timedelta(days=window - 1)
        )

        alignment_results.append({
            "target_date": example_target_date,
            "prediction_horizon": horizon,
            "rolling_window": window,
            "forecast_origin": forecast_origin,
            "earliest_observation": earliest_observation,
            "latest_observation": forecast_origin,
            "observation_window_days": window,
            "target_day_weather_used": False
        })

alignment_df = pd.DataFrame(
    alignment_results
)

print(
    alignment_df.to_string(index=False)
)

alignment_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "forecast_date_alignment.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 6. HORIZON-SPECIFIC DATA AVAILABILITY
# ------------------------------------------------------------

print("\n5. HORIZON-SPECIFIC DATA AVAILABILITY")
print("-" * 75)

# Every horizon will use all rolling windows.
# Therefore, the longest window determines
# the initial historical warm-up requirement.

horizon_results = []

for horizon in HORIZONS:

    required_history = (
        horizon + MAX_WINDOW - 1
    )

    source_start = grouped["date"].shift(
        required_history
    )

    valid_history = (
        (available_history >= required_history)
        & (
            (df["date"] - source_start).dt.days
            == required_history
        )
    )

    for split_name, split_mask in split_masks.items():

        usable_mask = (
            split_mask
            & valid_history
        )

        usable_data = df.loc[
            usable_mask
        ]

        total_rows = int(split_mask.sum())

        usable_rows = len(usable_data)

        positive_rows = int(
            usable_data["fire_detected"].sum()
        )

        horizon_results.append({
            "prediction_horizon": horizon,
            "maximum_rolling_window": MAX_WINDOW,
            "required_history_days": required_history,
            "split": split_name,
            "first_usable_target_date": (
                usable_data["date"].min()
            ),
            "last_usable_target_date": (
                usable_data["date"].max()
            ),
            "original_rows": total_rows,
            "usable_rows": usable_rows,
            "warmup_rows": total_rows - usable_rows,
            "positive_rows": positive_rows,
            "negative_rows": usable_rows - positive_rows,
            "positive_rate_percent": (
                positive_rows / usable_rows * 100
                if usable_rows else 0
            )
        })

horizon_df = pd.DataFrame(
    horizon_results
)

print(
    horizon_df[
        [
            "prediction_horizon",
            "split",
            "required_history_days",
            "usable_rows",
            "warmup_rows"
        ]
    ].to_string(index=False)
)

horizon_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "horizon_specific_data_availability.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 7. FEATURE HISTORY AT SPLIT BOUNDARIES
# ------------------------------------------------------------

print("\n6. FEATURE HISTORY AT SPLIT BOUNDARIES")
print("-" * 75)

boundary_dates = [
    TRAIN_START,
    VALIDATION_START,
    TEST_START
]

boundary_results = []

for boundary_date in boundary_dates:

    boundary_mask = (
        df["date"] == boundary_date
    )

    total_cells = int(
        boundary_mask.sum()
    )

    for horizon in HORIZONS:

        required_history = (
            horizon + MAX_WINDOW - 1
        )

        earliest_source_date = grouped["date"].shift(
            required_history
        )

        valid_history = (
            (available_history >= required_history)
            & (
                (df["date"] - earliest_source_date).dt.days
                == required_history
            )
        )

        available_cells = int(
            (
                boundary_mask
                & valid_history
            ).sum()
        )

        boundary_results.append({
            "target_boundary_date": boundary_date,
            "prediction_horizon": horizon,
            "rolling_window": MAX_WINDOW,
            "required_history_days": required_history,
            "total_cells": total_cells,
            "cells_with_complete_history": available_cells,
            "cells_without_complete_history": (
                total_cells - available_cells
            )
        })

boundary_df = pd.DataFrame(
    boundary_results
)

print(
    boundary_df.to_string(index=False)
)

boundary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "multi_horizon_boundary_history.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 8. LABEL AVAILABILITY AT FORECAST TIME
# ------------------------------------------------------------

print("\n7. LABEL AVAILABILITY AT FORECAST TIME")
print("-" * 75)

# Conservative fixed-model protocol:
#
# Training uses labels through 2023-12-31.
# Validation-based tuning uses labels through 2024-12-31.
#
# Forecasts must be issued AFTER the corresponding
# label cutoff date.
#
# This assumes daily observations and labels are
# available by the end of their recorded date.
# Actual source publication delays must be reviewed.

evaluation_cutoffs = {
    "validation": TRAIN_END,
    "test": VALIDATION_END
}

label_results = []

for horizon in HORIZONS:

    forecast_origin = (
        df["date"]
        - pd.to_timedelta(
            horizon,
            unit="D"
        )
    )

    required_history = (
        horizon + MAX_WINDOW - 1
    )

    source_start = grouped["date"].shift(
        required_history
    )

    valid_history = (
        (available_history >= required_history)
        & (
            (df["date"] - source_start).dt.days
            == required_history
        )
    )

    for split_name, label_cutoff in evaluation_cutoffs.items():

        split_mask = split_masks[split_name]

        history_ready = (
            split_mask
            & valid_history
        )

        safe_origin = (
            forecast_origin > label_cutoff
        )

        safe_evaluation_mask = (
            history_ready
            & safe_origin
        )

        unsafe_evaluation_mask = (
            history_ready
            & ~safe_origin
        )

        safe_rows = int(
            safe_evaluation_mask.sum()
        )

        excluded_rows = int(
            unsafe_evaluation_mask.sum()
        )

        positive_rows = int(
            df.loc[
                safe_evaluation_mask,
                "fire_detected"
            ].sum()
        )

        label_results.append({
            "prediction_horizon": horizon,
            "split": split_name,
            "label_cutoff_date": label_cutoff,
            "original_split_rows": int(split_mask.sum()),
            "history_ready_rows": int(history_ready.sum()),
            "rows_excluded_due_to_label_cutoff": excluded_rows,
            "safe_evaluation_rows": safe_rows,
            "safe_positive_rows": positive_rows,
            "safe_negative_rows": safe_rows - positive_rows,
            "safe_positive_rate_percent": (
                positive_rows / safe_rows * 100
                if safe_rows else 0
            ),
            "first_safe_target_date": df.loc[
                safe_evaluation_mask,
                "date"
            ].min(),
            "first_safe_forecast_origin": forecast_origin.loc[
                safe_evaluation_mask
            ].min()
        })

        print(
            f"Horizon={horizon} | "
            f"Split={split_name} | "
            f"Excluded={excluded_rows:,} | "
            f"Safe rows={safe_rows:,}"
        )

label_df = pd.DataFrame(
    label_results
)

label_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "forecast_origin_label_availability.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 9. COMMON EVALUATION PERIOD
# ------------------------------------------------------------

print("\n8. COMMON EVALUATION PERIOD")
print("-" * 75)

# Use the same target dates for all horizons
# when comparing their performance.

max_horizon = max(HORIZONS)

max_required_history = (
    max_horizon + MAX_WINDOW - 1
)

longest_source_start = grouped["date"].shift(
    max_required_history
)

common_history_mask = (
    (available_history >= max_required_history)
    & (
        (df["date"] - longest_source_start).dt.days
        == max_required_history
    )
)

longest_forecast_origin = (
    df["date"]
    - pd.Timedelta(days=max_horizon)
)

common_results = []

for split_name, split_mask in split_masks.items():

    common_mask = (
        split_mask
        & common_history_mask
    )

    if split_name in evaluation_cutoffs:

        common_mask = (
            common_mask
            & (
                longest_forecast_origin
                > evaluation_cutoffs[split_name]
            )
        )

    common_data = df.loc[
        common_mask
    ]

    total_rows = len(common_data)

    positive_rows = int(
        common_data["fire_detected"].sum()
    )

    common_results.append({
        "split": split_name,
        "maximum_horizon": max_horizon,
        "maximum_rolling_window": MAX_WINDOW,
        "common_start_date": common_data["date"].min(),
        "common_end_date": common_data["date"].max(),
        "original_rows": int(split_mask.sum()),
        "common_rows": total_rows,
        "excluded_rows": (
            int(split_mask.sum()) - total_rows
        ),
        "positive_rows": positive_rows,
        "negative_rows": total_rows - positive_rows,
        "positive_rate_percent": (
            positive_rows / total_rows * 100
            if total_rows else 0
        ),
        "unique_cells": common_data["cell_id"].nunique()
    })

common_df = pd.DataFrame(
    common_results
)

print(
    common_df.to_string(index=False)
)

common_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "common_horizon_evaluation_period.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 10. MULTI-HORIZON LEAKAGE RULES
# ------------------------------------------------------------

print("\n9. MULTI-HORIZON LEAKAGE RULES")
print("-" * 75)

rules = [
    (
        "Prediction target",
        "Predict fire_detected on the exact target date t."
    ),
    (
        "Forecast origin",
        "Forecast origin equals target date minus horizon."
    ),
    (
        "Lag features",
        "Use dynamic observations dated t-H or earlier."
    ),
    (
        "Rolling features",
        "Use trailing windows from t-H-W+1 through t-H."
    ),
    (
        "Cell grouping",
        "Compute lag and rolling features separately per cell."
    ),
    (
        "Calendar features",
        "Target date calendar features are allowed."
    ),
    (
        "Target leakage",
        "Exclude fire_count, frp_max and target from X."
    ),
    (
        "Historical fire features",
        "Exclude from initial experiments."
    ),
    (
        "Spatial metadata",
        "Exclude location identifiers from initial X."
    ),
    (
        "Split assignment",
        "Assign rows using chronological target dates."
    ),
    (
        "Boundary feature history",
        "Earlier observations may cross split boundaries."
    ),
    (
        "Label availability",
        "Model fitting and tuning labels must precede forecast origin."
    ),
    (
        "Training preprocessing",
        "Fit scaling, PCA and learned transformations on training only."
    ),
    (
        "Resampling",
        "Apply resampling only to training data or training folds."
    ),
    (
        "Common evaluation",
        "Compare horizons using identical eligible target dates."
    ),
    (
        "Source availability",
        "Verify observation publication delays before operational claims."
    ),
    (
        "Final test",
        "Do not use test results for model selection or tuning."
    )
]

rules_df = pd.DataFrame(
    rules,
    columns=[
        "operation",
        "leakage_prevention_rule"
    ]
)

for operation, rule in rules:

    print(f"{operation}: {rule}")

rules_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "multi_horizon_leakage_rules.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 11. FINAL VALIDATION
# ------------------------------------------------------------

print("\n10. FINAL VALIDATION")
print("-" * 75)

expected_combinations = (
    len(HORIZONS)
    * len(ROLLING_WINDOWS)
    * len(split_masks)
)

total_violations = int(
    combination_df[
        "source_date_violations"
    ].sum()
)

checks = {
    "No duplicate records":
        duplicate_count == 0,

    "No missing values in analyzed columns":
        missing_count == 0,

    "No invalid targets":
        invalid_target_count == 0,

    "No nonconsecutive records":
        nonconsecutive_count == 0,

    "All horizon-window-split combinations analyzed":
        len(combination_df) == expected_combinations,

    "No hypothetical source date violations":
        total_violations == 0,

    "All horizon-window checks passed":
        combination_df["passed"].all(),

    "Common evaluation periods available":
        (common_df["common_rows"] > 0).all(),

    "All cells retained in common periods":
        (
            common_df["unique_cells"]
            == df["cell_id"].nunique()
        ).all()
}

validation_df = pd.DataFrame([
    {
        "check": name,
        "passed": bool(passed)
    }
    for name, passed in checks.items()
])

for name, passed in checks.items():

    print(f"{name}: {passed}")

validation_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "multi_horizon_validation_checks.csv"
    ),
    index=False
)

all_checks_passed = bool(
    validation_df["passed"].all()
)

print("\n11. FINAL SUMMARY")
print("-" * 75)

print(f"Prediction horizons: {HORIZONS}")
print(f"Rolling windows: {ROLLING_WINDOWS}")

print(
    f"Horizon-window combinations: "
    f"{len(HORIZONS) * len(ROLLING_WINDOWS)}"
)

print(
    f"Horizon-window-split combinations: "
    f"{len(combination_df)}"
)

print(
    f"Maximum required history: "
    f"{max_required_history} days"
)

print(f"Source date violations: {total_violations}")
print(f"All analysis checks passed: {all_checks_passed}")

print("\nIMPORTANT NOTES")
print("-" * 75)

print("- No actual lag features were generated.")
print("- No actual rolling features were generated.")
print("- No rows were physically removed.")
print("- No master or split files were modified.")
print("- Label cutoff exclusions are analysis only.")
print("- Common evaluation dates are proposed, not applied.")
print("- Daily source availability is assumed, not verified.")
print("- Actual feature pipelines require further validation.")

print("\n" + "=" * 75)

if all_checks_passed:

    print(
        "MULTI-HORIZON LEAKAGE ANALYSIS "
        "COMPLETED SUCCESSFULLY"
    )

else:

    print(
        "MULTI-HORIZON LEAKAGE ANALYSIS "
        "REQUIRES MANUAL REVIEW"
    )

print("=" * 75)

print(f"\nReports saved to:\n{OUTPUT_DIR}")
