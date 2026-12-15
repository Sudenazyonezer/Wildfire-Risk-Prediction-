
import os
import pandas as pd

# ============================================================
# FINAL DATA QUALITY AUDIT
# Read-only checks. No data will be modified.
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASTER_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "cleaned_master_table.csv"
)

SPLIT_DIR = os.path.join(
    PROJECT_ROOT, "data", "processed", "temporal_splits"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "outputs", "EDA", "Final_Data_Quality"
)

TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

os.makedirs(TABLE_DIR, exist_ok=True)

print("=" * 70)
print("FINAL DATA QUALITY AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD MASTER DATA
# ------------------------------------------------------------

df = pd.read_csv(MASTER_PATH)
df["date"] = pd.to_datetime(df["date"])

print("\n1. DATASET OVERVIEW")
print("-" * 70)
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

schema_df = pd.DataFrame({
    "column": df.columns,
    "data_type": [str(df[col].dtype) for col in df.columns],
    "missing_count": [df[col].isna().sum() for col in df.columns],
    "missing_percent": [
        df[col].isna().mean() * 100 for col in df.columns
    ]
})

schema_df.to_csv(
    os.path.join(TABLE_DIR, "column_schema_and_missing_values.csv"),
    index=False
)

# ------------------------------------------------------------
# 2. STRUCTURAL INTEGRITY
# ------------------------------------------------------------

print("\n2. STRUCTURAL INTEGRITY")
print("-" * 70)

duplicate_rows = df.duplicated().sum()
duplicate_cell_dates = df.duplicated(
    subset=["cell_id", "date"]
).sum()

missing_cell_id = df["cell_id"].isna().sum()
missing_dates = df["date"].isna().sum()

expected_days = 2557
cell_day_counts = df.groupby("cell_id")["date"].nunique()

cells_wrong_days = (cell_day_counts != expected_days).sum()

structural_checks = [
    ("Duplicate complete rows", duplicate_rows),
    ("Duplicate cell-date rows", duplicate_cell_dates),
    ("Missing cell_id", missing_cell_id),
    ("Missing dates", missing_dates),
    ("Cells with unexpected number of dates", cells_wrong_days)
]

for check, result in structural_checks:
    print(f"{check}: {result}")

# ------------------------------------------------------------
# 3. TARGET INTEGRITY
# ------------------------------------------------------------

print("\n3. TARGET INTEGRITY")
print("-" * 70)

target_missing = df["fire_detected"].isna().sum()
target_invalid = (~df["fire_detected"].isin([0, 1])).sum()
fire_count_missing = df["fire_count"].isna().sum()
fire_count_negative = (df["fire_count"] < 0).sum()

target_mismatch = (
    ((df["fire_count"] > 0) != (df["fire_detected"] == 1))
).sum()

target_checks = [
    ("Missing target values", target_missing),
    ("Invalid target values", target_invalid),
    ("Missing fire_count values", fire_count_missing),
    ("Negative fire_count values", fire_count_negative),
    ("fire_count-target mismatches", target_mismatch)
]

for check, result in target_checks:
    print(f"{check}: {result}")

# ------------------------------------------------------------
# 4. LAND COVER AND HISTORICAL BURN INFORMATION
# ------------------------------------------------------------

print("\n4. LAND COVER / HISTORICAL BURN INFORMATION")
print("-" * 70)

land_cover_keywords = [
    "land_cover",
    "landcover",
    "forest",
    "vegetation",
    "land_use",
    "landuse"
]

burn_keywords = [
    "burned_area",
    "burnt_area",
    "burn_date",
    "burn_severity",
    "historical_fire",
    "previous_fire"
]

land_cover_columns = [
    col for col in df.columns
    if any(keyword in col.lower() for keyword in land_cover_keywords)
]

historical_burn_columns = [
    col for col in df.columns
    if any(keyword in col.lower() for keyword in burn_keywords)
]

print("Potential land-cover columns:")
print(land_cover_columns if land_cover_columns else "NONE FOUND")

print("\nPotential historical burn columns:")
print(
    historical_burn_columns
    if historical_burn_columns else "NONE FOUND"
)

# ------------------------------------------------------------
# 5. SUSPICIOUS WEATHER VALUE CANDIDATES
# ------------------------------------------------------------

print("\n5. WEATHER QUALITY CANDIDATES")
print("-" * 70)

# These are review thresholds, not automatic error definitions.
review_rules = {
    "temp_max": lambda s: s > 45,
    "precipitation_sum": lambda s: s > 100,
    "wind_gusts_max": lambda s: s > 150,
    "soil_moisture_root_zone": lambda s: s < 0
}

candidate_frames = []

for column, condition in review_rules.items():

    if column not in df.columns:
        continue

    mask = condition(df[column]) & df[column].notna()
    candidates = df.loc[
        mask,
        ["cell_id", "date", column]
    ].copy()

    candidates["review_reason"] = column
    candidate_frames.append(candidates)

    print(
        f"{column}: {len(candidates):,} candidate records"
    )

if candidate_frames:
    candidates_df = pd.concat(
        candidate_frames,
        ignore_index=True
    )
else:
    candidates_df = pd.DataFrame(
        columns=["cell_id", "date", "value", "review_reason"]
    )

candidates_df.to_csv(
    os.path.join(TABLE_DIR, "weather_quality_review_candidates.csv"),
    index=False
)

# ------------------------------------------------------------
# 6. TEMPORAL SPLIT CONSISTENCY
# ------------------------------------------------------------

print("\n6. TEMPORAL SPLIT CONSISTENCY")
print("-" * 70)

split_definitions = {
    "train": (2019, 2023),
    "validation": (2024, 2024),
    "test": (2025, 2025)
}

split_results = []

for split_name, (start_year, end_year) in split_definitions.items():

    split_path = os.path.join(
        SPLIT_DIR, f"{split_name}.csv"
    )

    if not os.path.exists(split_path):
        print(f"{split_name.upper()}: FILE NOT FOUND")
        continue

    split_df = pd.read_csv(split_path)
    split_df["date"] = pd.to_datetime(split_df["date"])

    expected_master = df[
        df["date"].dt.year.between(start_year, end_year)
    ]

    expected_keys = set(
        zip(expected_master["cell_id"], expected_master["date"])
    )

    actual_keys = set(
        zip(split_df["cell_id"], split_df["date"])
    )

    missing_keys = len(expected_keys - actual_keys)
    extra_keys = len(actual_keys - expected_keys)

    passed = (
        missing_keys == 0
        and extra_keys == 0
        and len(split_df) == len(expected_master)
    )

    split_results.append({
        "split": split_name,
        "master_rows": len(expected_master),
        "split_rows": len(split_df),
        "missing_records": missing_keys,
        "extra_records": extra_keys,
        "passed": passed
    })

    print(f"\n{split_name.upper()}")
    print(f"Master rows: {len(expected_master):,}")
    print(f"Split rows: {len(split_df):,}")
    print(f"Missing records: {missing_keys}")
    print(f"Extra records: {extra_keys}")
    print(f"Passed: {passed}")

split_results_df = pd.DataFrame(split_results)

split_results_df.to_csv(
    os.path.join(TABLE_DIR, "temporal_split_consistency.csv"),
    index=False
)

# ------------------------------------------------------------
# 7. FINAL REPORT
# ------------------------------------------------------------

print("\n7. FINAL AUDIT SUMMARY")
print("-" * 70)

all_structural_passed = all(
    result == 0 for _, result in structural_checks
)

all_target_passed = all(
    result == 0 for _, result in target_checks
)

all_splits_passed = (
    len(split_results_df) == 3
    and split_results_df["passed"].all()
)

print(f"Structural checks passed: {all_structural_passed}")
print(f"Target checks passed: {all_target_passed}")
print(f"Temporal split checks passed: {all_splits_passed}")

print("\nIMPORTANT LIMITATIONS")
print("-" * 70)

if not land_cover_columns:
    print("- No land-cover information detected in the master table.")

if not historical_burn_columns:
    print("- No historical burned-area information detected.")

print("- FIRMS detections do not represent exact burned-area polygons.")
print("- Review candidates are not automatically classified as errors.")
print("- No records were removed or modified.")

print("\n" + "=" * 70)

if (
    all_structural_passed
    and all_target_passed
    and all_splits_passed
):
    print("FINAL DATA QUALITY AUDIT: CHECKS PASSED")
else:
    print("FINAL DATA QUALITY AUDIT: REVIEW REQUIRED")

print("=" * 70)
print(f"\nReports saved to: {TABLE_DIR}")
