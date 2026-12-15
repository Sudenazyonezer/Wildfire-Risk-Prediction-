
import os
import pandas as pd
import numpy as np

# ============================================================
# FINAL DATA CLEANING
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "cleaned_master_table.csv"
)

CLEAN_DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "final_cleaned"
)

SPLIT_DIR = os.path.join(
    CLEAN_DATA_DIR,
    "temporal_splits"
)

REPORT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "Final_Data_Quality",
    "Cleaning"
)

os.makedirs(CLEAN_DATA_DIR, exist_ok=True)
os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 70)
print("FINAL DATA CLEANING")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD ORIGINAL DATA
# ------------------------------------------------------------

original_df = pd.read_csv(INPUT_PATH)

original_df["date"] = pd.to_datetime(
    original_df["date"]
)

df = original_df.copy()

print("\n1. ORIGINAL DATASET OVERVIEW")
print("-" * 70)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

# ------------------------------------------------------------
# 2. IDENTIFY APPROVED CORRECTION
# ------------------------------------------------------------

print("\n2. APPROVED CORRECTION")
print("-" * 70)

column = "soil_moisture_root_zone"

negative_mask = df[column] < 0

approved_mask = (
    (df["cell_id"] == "r05_c014")
    & (df["date"] == pd.Timestamp("2023-03-11"))
    & np.isclose(
        df[column],
        -0.001,
        rtol=0,
        atol=1e-9
    )
)

negative_count = int(negative_mask.sum())
approved_count = int(approved_mask.sum())

print(f"Negative root-zone moisture values: {negative_count}")
print(f"Approved correction records: {approved_count}")

# Stop if the dataset differs from the reviewed dataset.

if negative_count != 1 or approved_count != 1:

    raise ValueError(
        "Unexpected soil moisture records found. "
        "Manual review required before cleaning."
    )

# ------------------------------------------------------------
# 3. CREATE CLEANING LOG
# ------------------------------------------------------------

cleaning_log = df.loc[
    approved_mask,
    ["cell_id", "province", "date", column]
].copy()

cleaning_log = cleaning_log.rename(
    columns={column: "old_value"}
)

cleaning_log["variable"] = column
cleaning_log["new_value"] = 0.0

cleaning_log["cleaning_method"] = (
    "Physical lower-bound clipping"
)

cleaning_log["reason"] = (
    "Small negative volumetric soil moisture value. "
    "Corrected to the physical lower bound after "
    "temporal neighborhood evaluation."
)

cleaning_log["source_verified"] = False

cleaning_log["source_value_preserved"] = True

# ------------------------------------------------------------
# 4. APPLY APPROVED CORRECTION
# ------------------------------------------------------------

print("\n3. APPLYING CORRECTION")
print("-" * 70)

df.loc[approved_mask, column] = 0.0

print(cleaning_log.to_string(index=False))

print("\nCorrection applied successfully.")

# ------------------------------------------------------------
# 5. VERIFY ALL OTHER VALUES ARE UNCHANGED
# ------------------------------------------------------------

print("\n4. UNINTENDED CHANGE CHECK")
print("-" * 70)

expected_df = original_df.copy()

expected_df.loc[approved_mask, column] = 0.0

only_approved_change = df.equals(expected_df)

unchanged_other_columns = (
    df.drop(columns=[column]).equals(
        original_df.drop(columns=[column])
    )
)

unchanged_other_records = (
    df.loc[~approved_mask].equals(
        original_df.loc[~approved_mask]
    )
)

print(f"Only approved change applied: {only_approved_change}")
print(f"Other columns unchanged: {unchanged_other_columns}")
print(f"Other records unchanged: {unchanged_other_records}")

# ------------------------------------------------------------
# 6. POST-CLEANING PHYSICAL CONSISTENCY
# ------------------------------------------------------------

print("\n5. POST-CLEANING PHYSICAL CONSISTENCY")
print("-" * 70)

physical_rules = {
    "Maximum temperature below mean temperature":
        df["temp_max"] < df["temp_mean"],

    "Humidity below 0":
        df["humidity_mean"] < 0,

    "Humidity above 100":
        df["humidity_mean"] > 100,

    "Negative precipitation":
        df["precipitation_sum"] < 0,

    "Negative wind speed":
        df["wind_speed_max"] < 0,

    "Negative wind gust":
        df["wind_gusts_max"] < 0,

    "Wind gust below wind speed":
        df["wind_gusts_max"] < df["wind_speed_max"],

    "Negative evapotranspiration":
        df["evapotranspiration_et0"] < 0,

    "Negative surface soil moisture":
        df["soil_moisture_surface"] < 0,

    "Surface soil moisture above 1":
        df["soil_moisture_surface"] > 1,

    "Negative root-zone soil moisture":
        df["soil_moisture_root_zone"] < 0,

    "Root-zone soil moisture above 1":
        df["soil_moisture_root_zone"] > 1,

    "Negative VPD":
        df["vpd_max"] < 0,

    "Dew point above mean temperature":
        df["dew_point_mean"] > df["temp_mean"]
}

physical_results = []

for check, mask in physical_rules.items():

    count = int(mask.sum())

    physical_results.append({
        "check": check,
        "flagged_records": count,
        "passed": count == 0
    })

    print(f"{check}: {count}")

physical_results_df = pd.DataFrame(
    physical_results
)

# ------------------------------------------------------------
# 7. STRUCTURAL AND TARGET INTEGRITY
# ------------------------------------------------------------

print("\n6. STRUCTURAL AND TARGET INTEGRITY")
print("-" * 70)

duplicate_count = int(
    df.duplicated(
        subset=["cell_id", "date"]
    ).sum()
)

missing_target = int(
    df["fire_detected"].isna().sum()
)

invalid_target = int(
    (~df["fire_detected"].isin([0, 1])).sum()
)

target_mismatch = int(
    (
        (df["fire_count"] > 0)
        != (df["fire_detected"] == 1)
    ).sum()
)

expected_days = 2557

cell_day_counts = df.groupby(
    "cell_id"
)["date"].nunique()

unexpected_cell_counts = int(
    (cell_day_counts != expected_days).sum()
)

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
    "vpd_max",
    "elevation"
]

missing_weather = int(
    df[weather_columns].isna().sum().sum()
)

nonfinite_weather = int(
    (~np.isfinite(
        df[weather_columns].to_numpy(dtype=float)
    )).sum()
)

integrity_checks = {
    "Row count preserved":
        len(df) == len(original_df),

    "Column count preserved":
        len(df.columns) == len(original_df.columns),

    "Column names preserved":
        df.columns.equals(original_df.columns),

    "Expected total rows":
        len(df) == 831025,

    "Expected cell count":
        df["cell_id"].nunique() == 325,

    "Expected date range":
        df["date"].min() == pd.Timestamp("2019-01-01")
        and df["date"].max() == pd.Timestamp("2025-12-31"),

    "No duplicate cell-date records":
        duplicate_count == 0,

    "No missing cell IDs":
        df["cell_id"].notna().all(),

    "No missing dates":
        df["date"].notna().all(),

    "Expected days per cell":
        unexpected_cell_counts == 0,

    "No missing target":
        missing_target == 0,

    "No invalid target":
        invalid_target == 0,

    "No target-fire_count mismatch":
        target_mismatch == 0,

    "No missing fire_count":
        df["fire_count"].notna().all(),

    "No negative fire_count":
        (df["fire_count"] >= 0).all(),

    "No missing weather values":
        missing_weather == 0,

    "No infinite weather values":
        nonfinite_weather == 0,

    "Target distribution preserved":
        df["fire_detected"].equals(
            original_df["fire_detected"]
        ),

    "Only approved correction applied":
        only_approved_change,

    "Other columns unchanged":
        unchanged_other_columns,

    "Other records unchanged":
        unchanged_other_records
}

integrity_results = []

for check, passed in integrity_checks.items():

    integrity_results.append({
        "check": check,
        "passed": bool(passed)
    })

    print(f"{check}: {passed}")

integrity_results_df = pd.DataFrame(
    integrity_results
)

# ------------------------------------------------------------
# 8. VERIFY EXTREME VALUES WERE PRESERVED
# ------------------------------------------------------------

print("\n7. EXTREME VALUE PRESERVATION")
print("-" * 70)

extreme_rules = {
    "temp_max": 45,
    "precipitation_sum": 100,
    "wind_gusts_max": 150
}

extreme_results = []

for variable, threshold in extreme_rules.items():

    before = int(
        (original_df[variable] > threshold).sum()
    )

    after = int(
        (df[variable] > threshold).sum()
    )

    preserved = original_df[variable].equals(
        df[variable]
    )

    extreme_results.append({
        "variable": variable,
        "review_threshold": threshold,
        "before_cleaning": before,
        "after_cleaning": after,
        "preserved": preserved
    })

    print(
        f"{variable}: "
        f"Before={before}, "
        f"After={after}, "
        f"Preserved={preserved}"
    )

extreme_results_df = pd.DataFrame(
    extreme_results
)

# ------------------------------------------------------------
# 9. CREATE CLEANED TEMPORAL SPLITS
# ------------------------------------------------------------

print("\n8. CLEANED TEMPORAL SPLITS")
print("-" * 70)

splits = {
    "train": df[
        df["date"].dt.year.between(2019, 2023)
    ].copy(),

    "validation": df[
        df["date"].dt.year == 2024
    ].copy(),

    "test": df[
        df["date"].dt.year == 2025
    ].copy()
}

expected_counts = {
    "train": 593450,
    "validation": 118950,
    "test": 118625
}

expected_positive_counts = {
    "train": 59992,
    "validation": 15039,
    "test": 12729
}

split_summary = []

for name, data in splits.items():

    total_rows = len(data)

    fire_days = int(
        data["fire_detected"].sum()
    )

    no_fire_days = total_rows - fire_days

    passed = (
        total_rows == expected_counts[name]
        and fire_days == expected_positive_counts[name]
        and data["cell_id"].nunique() == 325
    )

    split_summary.append({
        "split": name,
        "start_date": data["date"].min(),
        "end_date": data["date"].max(),
        "total_rows": total_rows,
        "fire_cell_days": fire_days,
        "no_fire_cell_days": no_fire_days,
        "fire_rate_percent": (
            fire_days / total_rows * 100
            if total_rows else 0
        ),
        "unique_cells": data["cell_id"].nunique(),
        "passed": passed
    })

    print(f"\n{name.upper()}")
    print(f"Rows: {total_rows:,}")
    print(f"Fire cell-days: {fire_days:,}")
    print(f"No-fire cell-days: {no_fire_days:,}")
    print(f"Passed: {passed}")

split_summary_df = pd.DataFrame(
    split_summary
)

train_dates = set(splits["train"]["date"])
validation_dates = set(splits["validation"]["date"])
test_dates = set(splits["test"]["date"])

no_date_overlap = (
    not train_dates.intersection(validation_dates)
    and not train_dates.intersection(test_dates)
    and not validation_dates.intersection(test_dates)
)

split_total_matches = (
    sum(len(data) for data in splits.values())
    == len(df)
)

print(f"\nNo date overlap: {no_date_overlap}")
print(f"Split total matches master: {split_total_matches}")

# ------------------------------------------------------------
# 10. SAVE AUDIT REPORTS
# ------------------------------------------------------------

cleaning_log.to_csv(
    os.path.join(REPORT_DIR, "cleaning_log.csv"),
    index=False
)

physical_results_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "post_cleaning_physical_checks.csv"
    ),
    index=False
)

integrity_results_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "post_cleaning_integrity_checks.csv"
    ),
    index=False
)

extreme_results_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "extreme_value_preservation.csv"
    ),
    index=False
)

split_summary_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "cleaned_temporal_split_summary.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 11. FINAL VALIDATION BEFORE SAVING DATA
# ------------------------------------------------------------

all_checks_passed = (
    physical_results_df["passed"].all()
    and integrity_results_df["passed"].all()
    and extreme_results_df["preserved"].all()
    and split_summary_df["passed"].all()
    and no_date_overlap
    and split_total_matches
)

if not all_checks_passed:

    raise RuntimeError(
        "Post-cleaning validation failed. "
        "Cleaned datasets were not saved by this run. "
        "Review the audit reports."
    )

# ------------------------------------------------------------
# 12. SAVE FINAL CLEANED DATASETS
# ------------------------------------------------------------

print("\n9. SAVING CLEANED DATASETS")
print("-" * 70)

final_master_path = os.path.join(
    CLEAN_DATA_DIR,
    "final_cleaned_master_table.csv"
)

df.to_csv(
    final_master_path,
    index=False
)

print(f"Master saved: {final_master_path}")

for name, data in splits.items():

    output_path = os.path.join(
        SPLIT_DIR,
        f"{name}.csv"
    )

    data.to_csv(
        output_path,
        index=False
    )

    print(f"{name.upper()} saved: {output_path}")

# ------------------------------------------------------------
# 13. FINAL SUMMARY
# ------------------------------------------------------------

print("\n10. FINAL CLEANING SUMMARY")
print("-" * 70)

print(f"Original rows: {len(original_df):,}")
print(f"Final rows: {len(df):,}")

print(
    f"Rows removed: "
    f"{len(original_df) - len(df)}"
)

print(
    f"Columns removed: "
    f"{len(original_df.columns) - len(df.columns)}"
)

print(f"Corrected values: {len(cleaning_log)}")

print(
    f"Remaining negative root-zone moisture values: "
    f"{(df[column] < 0).sum()}"
)

print(
    f"Fire cell-days: "
    f"{int(df['fire_detected'].sum()):,}"
)

print(
    f"No-fire cell-days: "
    f"{int((df['fire_detected'] == 0).sum()):,}"
)

print(f"All validation checks passed: {all_checks_passed}")

print("\nIMPORTANT NOTES")
print("-" * 70)

print("- Original master table preserved.")
print("- Original temporal split files preserved.")
print("- Extreme weather values preserved.")
print("- No rows or columns removed.")
print("- Expected missing FRP values preserved.")
print("- No resampling applied.")
print("- No scaling applied.")
print("- No feature engineering applied.")
print("- Cleaned datasets are not yet model-ready.")
print("- Leakage-safe feature preparation is still required.")

print("\n" + "=" * 70)
print("FINAL DATA CLEANING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nCleaned datasets saved to:\n{CLEAN_DATA_DIR}")
print(f"\nCleaning reports saved to:\n{REPORT_DIR}")
