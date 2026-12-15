
import os
import pandas as pd
import numpy as np

# ============================================================
# DATA LEAKAGE ANALYSIS
# Read-only analysis before feature engineering.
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
    "Data_Leakage"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("DATA LEAKAGE ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD FINAL CLEANED DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["cell_id", "date"]
).reset_index(drop=True)

print("\n1. DATASET OVERVIEW")
print("-" * 70)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

print("\nAvailable columns:")

for column in df.columns:
    print(f"- {column}")

# ------------------------------------------------------------
# 2. DEFINE FORECASTING SCENARIO
# ------------------------------------------------------------

print("\n2. FORECASTING SCENARIO")
print("-" * 70)

print("Prediction horizon: 1 day")
print("Target: fire_detected on day t")
print("Dynamic features: observations through day t-1")
print("Same-day observed weather: excluded")
print("Future observations: excluded")
print("Past fire history: excluded from initial models")

# ------------------------------------------------------------
# 3. FEATURE CLASSIFICATION
# ------------------------------------------------------------

weather_columns = [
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
    "vpd_max"
]

direct_leakage_columns = [
    "fire_count",
    "frp_max",
    "frp_mean",
    "frp_sum"
]

location_columns = [
    "cell_id",
    "province",
    "block_id",
    "lat",
    "lon",
    "latitude",
    "longitude",
    "center_lat",
    "center_lon",
    "cell_lat",
    "cell_lon",
    "lat_center",
    "lon_center"
]

static_columns = [
    "elevation"
]

feature_rows = []

for column in df.columns:

    if column == "fire_detected":

        category = "Target"
        action = "Target only"
        risk = "Target leakage"
        reason = "Prediction label; never included in X."

    elif column in direct_leakage_columns:

        category = "Direct leakage"
        action = "Exclude from model features"
        risk = "Direct target leakage"
        reason = (
            "Contains fire information from the target day."
        )

    elif column in weather_columns:

        category = "Dynamic environmental feature"
        action = "Lag by at least 1 day"
        risk = "Temporal leakage"
        reason = (
            "Observed daily value is not fully available "
            "before the target day."
        )

    elif column in static_columns:

        category = "Static environmental feature"
        action = "Keep after source review"
        risk = "Low temporal leakage risk"
        reason = (
            "Static physical feature; verify that it does "
            "not encode future information."
        )

    elif column == "date":

        category = "Temporal metadata"
        action = "Use for splitting and calendar features"
        risk = "Low if used correctly"
        reason = (
            "Target date is known before prediction. "
            "Calendar features can be derived from it."
        )

    elif column in location_columns:

        category = "Spatial metadata"
        action = "Exclude from initial model features"
        risk = "Spatial memorization"
        reason = (
            "Useful for grouping and spatial evaluation, "
            "but may encourage location memorization."
        )

    else:

        category = "Unclassified"
        action = "Manual review required"
        risk = "Unknown"
        reason = (
            "Column must be reviewed before model inclusion."
        )

    feature_rows.append({
        "column": column,
        "category": category,
        "recommended_action": action,
        "risk": risk,
        "reason": reason
    })

feature_review_df = pd.DataFrame(feature_rows)

feature_review_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_leakage_classification.csv"
    ),
    index=False
)

print("\n3. FEATURE CLASSIFICATION")
print("-" * 70)

print(
    feature_review_df[
        [
            "column",
            "category",
            "recommended_action"
        ]
    ].to_string(index=False)
)

# ------------------------------------------------------------
# 4. DIRECT TARGET LEAKAGE CHECK
# ------------------------------------------------------------

print("\n4. DIRECT TARGET LEAKAGE CHECK")
print("-" * 70)

fire_count_target = (
    df["fire_count"] > 0
).astype(int)

fire_count_matches = (
    fire_count_target == df["fire_detected"]
)

fire_count_match_percent = (
    fire_count_matches.mean() * 100
)

print(
    f"fire_count > 0 matches target: "
    f"{fire_count_match_percent:.4f}%"
)

direct_leakage_results = [{
    "column": "fire_count",
    "check": "fire_count > 0 equals fire_detected",
    "match_percent": fire_count_match_percent,
    "action": "Exclude from X"
}]

if "frp_max" in df.columns:

    frp_presence = (
        df["frp_max"].notna()
    ).astype(int)

    frp_match_percent = (
        (frp_presence == df["fire_detected"]).mean()
        * 100
    )

    print(
        f"FRP presence matches target: "
        f"{frp_match_percent:.4f}%"
    )

    direct_leakage_results.append({
        "column": "frp_max",
        "check": "FRP presence equals fire_detected",
        "match_percent": frp_match_percent,
        "action": "Exclude from X"
    })

direct_leakage_df = pd.DataFrame(
    direct_leakage_results
)

direct_leakage_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "direct_target_leakage_checks.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 5. FRP MISSINGNESS ANALYSIS
# ------------------------------------------------------------

print("\n5. FRP MISSINGNESS ANALYSIS")
print("-" * 70)

if "frp_max" in df.columns:

    frp_missingness = (
        df.assign(
            frp_missing=df["frp_max"].isna()
        )
        .groupby("fire_detected")["frp_missing"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    frp_missingness.columns = [
        "fire_detected",
        "total_records",
        "missing_frp_records",
        "missing_frp_ratio"
    ]

    frp_missingness["missing_frp_percent"] = (
        frp_missingness["missing_frp_ratio"] * 100
    )

    print(
        frp_missingness.to_string(index=False)
    )

    frp_missingness.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "frp_missingness_by_target.csv"
        ),
        index=False
    )

# ------------------------------------------------------------
# 6. TEMPORAL CONTINUITY CHECK
# ------------------------------------------------------------

print("\n6. TEMPORAL CONTINUITY CHECK")
print("-" * 70)

previous_date = (
    df.groupby("cell_id")["date"]
    .shift(1)
)

date_difference = (
    df["date"] - previous_date
).dt.days

first_records = int(
    previous_date.isna().sum()
)

consecutive_records = int(
    (date_difference == 1).sum()
)

nonconsecutive_records = int(
    (
        previous_date.notna()
        & (date_difference != 1)
    ).sum()
)

print(f"First records per cell: {first_records:,}")
print(f"Consecutive daily records: {consecutive_records:,}")
print(f"Nonconsecutive records: {nonconsecutive_records:,}")

temporal_continuity_df = pd.DataFrame([{
    "total_rows": len(df),
    "first_records": first_records,
    "consecutive_records": consecutive_records,
    "nonconsecutive_records": nonconsecutive_records
}])

temporal_continuity_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "temporal_continuity_check.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 7. LAG AND ROLLING WINDOW FEASIBILITY
# ------------------------------------------------------------

print("\n7. LAG AND ROLLING WINDOW FEASIBILITY")
print("-" * 70)

# Only inspect historical availability.
# No actual feature columns are generated.

grouped = df.groupby("cell_id", sort=False)

available_history = grouped.cumcount()

windows = [1, 3, 7, 14, 30]

split_masks = {
    "train": df["date"].dt.year.between(2019, 2023),
    "validation": df["date"].dt.year == 2024,
    "test": df["date"].dt.year == 2025
}

history_results = []

for window in windows:

    source_start_date = grouped["date"].shift(window)

    valid_history = (
        (available_history >= window)
        & (
            (df["date"] - source_start_date).dt.days
            == window
        )
    )

    print(f"\nRequired historical days: {window}")

    for split_name, split_mask in split_masks.items():

        total = int(split_mask.sum())

        usable = int(
            (split_mask & valid_history).sum()
        )

        insufficient = total - usable

        history_results.append({
            "history_days": window,
            "split": split_name,
            "total_rows": total,
            "usable_rows": usable,
            "insufficient_history_rows": insufficient
        })

        print(
            f"{split_name.upper()}: "
            f"Usable={usable:,}, "
            f"Insufficient history={insufficient:,}"
        )

history_results_df = pd.DataFrame(
    history_results
)

history_results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "historical_window_feasibility.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 8. TEMPORAL SPLIT BOUNDARY CHECK
# ------------------------------------------------------------

print("\n8. TEMPORAL SPLIT BOUNDARY CHECK")
print("-" * 70)

boundary_dates = [
    "2019-01-01",
    "2024-01-01",
    "2025-01-01"
]

boundary_results = []

for boundary in boundary_dates:

    boundary_date = pd.Timestamp(boundary)

    boundary_mask = (
        df["date"] == boundary_date
    )

    total = int(boundary_mask.sum())

    valid_previous_day = (
        boundary_mask
        & (date_difference == 1)
    )

    available = int(
        valid_previous_day.sum()
    )

    missing = total - available

    boundary_results.append({
        "boundary_date": boundary_date,
        "total_cells": total,
        "previous_day_available": available,
        "previous_day_unavailable": missing
    })

    print(f"\nBoundary date: {boundary}")
    print(f"Total cells: {total}")
    print(f"Previous day available: {available}")
    print(f"Previous day unavailable: {missing}")

boundary_results_df = pd.DataFrame(
    boundary_results
)

boundary_results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "temporal_boundary_history_check.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 9. STATIC FEATURE CONSISTENCY
# ------------------------------------------------------------

print("\n9. STATIC FEATURE CONSISTENCY")
print("-" * 70)

static_results = []

for column in static_columns:

    if column not in df.columns:
        continue

    unique_per_cell = (
        df.groupby("cell_id")[column]
        .nunique(dropna=False)
    )

    inconsistent_cells = int(
        (unique_per_cell > 1).sum()
    )

    static_results.append({
        "column": column,
        "cells_checked": len(unique_per_cell),
        "inconsistent_cells": inconsistent_cells,
        "constant_within_cell": inconsistent_cells == 0
    })

    print(
        f"{column}: "
        f"Inconsistent cells={inconsistent_cells}"
    )

static_results_df = pd.DataFrame(
    static_results
)

static_results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "static_feature_consistency.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 10. SPATIAL MEMORIZATION RISK
# ------------------------------------------------------------

print("\n10. SPATIAL MEMORIZATION RISK")
print("-" * 70)

# Use training data only to characterize cell-level fire rates.

train_df = df.loc[
    split_masks["train"]
].copy()

cell_fire_rates = (
    train_df.groupby("cell_id")["fire_detected"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

cell_fire_rates.columns = [
    "cell_id",
    "total_days",
    "fire_days",
    "fire_rate"
]

cell_fire_rates["fire_rate_percent"] = (
    cell_fire_rates["fire_rate"] * 100
)

cell_fire_rates = cell_fire_rates.sort_values(
    "fire_rate",
    ascending=False
)

print(
    f"Minimum training cell fire rate: "
    f"{cell_fire_rates['fire_rate_percent'].min():.4f}%"
)

print(
    f"Maximum training cell fire rate: "
    f"{cell_fire_rates['fire_rate_percent'].max():.4f}%"
)

print(
    f"Median training cell fire rate: "
    f"{cell_fire_rates['fire_rate_percent'].median():.4f}%"
)

print("\nTop 10 training cells by fire rate:")

print(
    cell_fire_rates.head(10).to_string(index=False)
)

cell_fire_rates.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "training_cell_fire_rates.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 11. PREPROCESSING LEAKAGE RULES
# ------------------------------------------------------------

print("\n11. PREPROCESSING LEAKAGE RULES")
print("-" * 70)

preprocessing_rules = [
    (
        "Temporal split",
        "Use chronological target dates; never random split."
    ),
    (
        "Lag features",
        "Group by cell and use observations through t-1."
    ),
    (
        "Rolling features",
        "Use trailing windows ending no later than t-1."
    ),
    (
        "Boundary history",
        "Allow earlier observations across split boundaries."
    ),
    (
        "Missing value imputation",
        "Fit learned imputation parameters on training only."
    ),
    (
        "Scaling",
        "Fit scaler on training only."
    ),
    (
        "PCA",
        "Fit PCA on training only."
    ),
    (
        "SMOTE and oversampling",
        "Apply only to training data or training folds."
    ),
    (
        "Undersampling",
        "Apply only to training data or training folds."
    ),
    (
        "Feature selection",
        "Use training data and appropriate validation."
    ),
    (
        "Hyperparameter tuning",
        "Use validation or chronological training folds."
    ),
    (
        "Threshold selection",
        "Select threshold using validation data."
    ),
    (
        "Final test",
        "Do not use test results to tune the model."
    )
]

preprocessing_df = pd.DataFrame(
    preprocessing_rules,
    columns=["operation", "leakage_prevention_rule"]
)

preprocessing_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "preprocessing_leakage_rules.csv"
    ),
    index=False
)

for operation, rule in preprocessing_rules:
    print(f"{operation}: {rule}")

# ------------------------------------------------------------
# 12. FINAL ANALYSIS SUMMARY
# ------------------------------------------------------------

print("\n12. FINAL LEAKAGE ANALYSIS SUMMARY")
print("-" * 70)

unclassified_columns = feature_review_df.loc[
    feature_review_df["category"] == "Unclassified",
    "column"
].tolist()

missing_weather_columns = [
    column for column in weather_columns
    if column not in df.columns
]

print(
    f"Direct leakage columns detected: "
    f"{feature_review_df['category'].eq('Direct leakage').sum()}"
)

print(
    f"Dynamic features requiring lagging: "
    f"{feature_review_df['category'].eq('Dynamic environmental feature').sum()}"
)

print(
    f"Spatial metadata columns: "
    f"{feature_review_df['category'].eq('Spatial metadata').sum()}"
)

print(f"Unclassified columns: {unclassified_columns}")
print(f"Missing expected weather columns: {missing_weather_columns}")
print(f"Nonconsecutive records: {nonconsecutive_records}")

review_required = (
    bool(unclassified_columns)
    or bool(missing_weather_columns)
    or nonconsecutive_records > 0
    or any(
        row["inconsistent_cells"] > 0
        for row in static_results
    )
)

print("\nIMPORTANT NOTES")
print("-" * 70)

print("- No actual lag features were generated.")
print("- No actual rolling features were generated.")
print("- No columns were removed from the dataset.")
print("- No scaling or resampling was applied.")
print("- No master or temporal split files were modified.")
print("- Leakage prevention must be verified again after feature engineering.")

print("\n" + "=" * 70)

if review_required:

    print("DATA LEAKAGE ANALYSIS: MANUAL REVIEW REQUIRED")

else:

    print("DATA LEAKAGE ANALYSIS COMPLETED SUCCESSFULLY")

print("=" * 70)

print(f"\nReports saved to:\n{OUTPUT_DIR}")
