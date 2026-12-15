
import os
import pandas as pd

# ============================================================
# C5 - TEMPORAL TRAIN / VALIDATION / TEST SPLIT ANALYSIS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "cleaned_master_table.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "C5_Temporal_Split"
)

TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

os.makedirs(TABLE_DIR, exist_ok=True)

print("=" * 70)
print("C5 - TEMPORAL DATA SPLIT ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

print("\nDATASET OVERVIEW")
print("-" * 70)
print(f"Rows: {len(df):,}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

# ------------------------------------------------------------
# 2. DEFINE TEMPORAL SPLITS
# ------------------------------------------------------------

train = df[
    (df["date"] >= "2019-01-01") &
    (df["date"] <= "2023-12-31")
].copy()

validation = df[
    (df["date"] >= "2024-01-01") &
    (df["date"] <= "2024-12-31")
].copy()

test = df[
    (df["date"] >= "2025-01-01") &
    (df["date"] <= "2025-12-31")
].copy()

splits = {
    "train": train,
    "validation": validation,
    "test": test
}

# ------------------------------------------------------------
# 3. SPLIT SUMMARY
# ------------------------------------------------------------

print("\nTEMPORAL SPLIT SUMMARY")
print("-" * 70)

summary_rows = []

for name, data in splits.items():

    total = len(data)
    fire_days = int(data["fire_detected"].sum())
    no_fire_days = total - fire_days

    fire_rate = fire_days / total if total else 0

    summary_rows.append({
        "split": name,
        "start_date": data["date"].min(),
        "end_date": data["date"].max(),
        "total_rows": total,
        "fire_cell_days": fire_days,
        "no_fire_cell_days": no_fire_days,
        "fire_rate": fire_rate,
        "fire_rate_percent": fire_rate * 100,
        "unique_cells": data["cell_id"].nunique()
    })

    print(f"\n{name.upper()}")
    print(f"Rows: {total:,}")
    print(f"Fire cell-days: {fire_days:,}")
    print(f"No-fire cell-days: {no_fire_days:,}")
    print(f"Fire rate: {fire_rate * 100:.4f}%")
    print(f"Unique cells: {data['cell_id'].nunique()}")

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    os.path.join(TABLE_DIR, "temporal_split_summary.csv"),
    index=False
)

# ------------------------------------------------------------
# 4. YEARLY TARGET DISTRIBUTION
# ------------------------------------------------------------

yearly_rows = []

for name, data in splits.items():

    yearly = (
        data.groupby(data["date"].dt.year)["fire_detected"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    yearly.columns = [
        "year",
        "total_cell_days",
        "fire_cell_days",
        "fire_rate"
    ]

    yearly["split"] = name
    yearly["fire_rate_percent"] = yearly["fire_rate"] * 100

    yearly_rows.append(yearly)

yearly_df = pd.concat(yearly_rows, ignore_index=True)

yearly_df.to_csv(
    os.path.join(TABLE_DIR, "temporal_split_yearly_distribution.csv"),
    index=False
)

print("\nYEARLY TARGET DISTRIBUTION")
print("-" * 70)
print(yearly_df.to_string(index=False))

# ------------------------------------------------------------
# 5. CHECK DATE OVERLAP
# ------------------------------------------------------------

train_dates = set(train["date"].unique())
validation_dates = set(validation["date"].unique())
test_dates = set(test["date"].unique())

overlap_train_val = train_dates.intersection(validation_dates)
overlap_train_test = train_dates.intersection(test_dates)
overlap_val_test = validation_dates.intersection(test_dates)

print("\nDATE OVERLAP CHECK")
print("-" * 70)
print(f"Train - Validation overlap: {len(overlap_train_val)}")
print(f"Train - Test overlap: {len(overlap_train_test)}")
print(f"Validation - Test overlap: {len(overlap_val_test)}")

# ------------------------------------------------------------
# 6. CHECK CELL COVERAGE
# ------------------------------------------------------------

print("\nCELL COVERAGE CHECK")
print("-" * 70)

all_cells = set(df["cell_id"].unique())

for name, data in splits.items():

    split_cells = set(data["cell_id"].unique())

    missing_cells = all_cells - split_cells

    print(f"{name.upper()}")
    print(f"Unique cells: {len(split_cells)}")
    print(f"Missing cells: {len(missing_cells)}")

# ------------------------------------------------------------
# 7. CHECK EXPECTED ROW COUNTS
# ------------------------------------------------------------

print("\nEXPECTED ROW COUNT CHECK")
print("-" * 70)

expected_counts = {
    "train": 325 * 1826,  # 2019-2023
    "validation": 325 * 366,  # Leap year 2024
    "test": 325 * 365  # 2025
}

row_check_results = []

for name, data in splits.items():

    expected = expected_counts[name]
    actual = len(data)

    passed = actual == expected

    row_check_results.append({
        "split": name,
        "expected_rows": expected,
        "actual_rows": actual,
        "difference": actual - expected,
        "passed": passed
    })

    print(
        f"{name.upper()}: "
        f"Expected={expected:,}, "
        f"Actual={actual:,}, "
        f"Passed={passed}"
    )

row_check_df = pd.DataFrame(row_check_results)

row_check_df.to_csv(
    os.path.join(TABLE_DIR, "temporal_split_row_checks.csv"),
    index=False
)

# ------------------------------------------------------------
# 8. CHECK TARGET VALUES
# ------------------------------------------------------------

print("\nTARGET VALIDITY CHECK")
print("-" * 70)

for name, data in splits.items():

    invalid = (~data["fire_detected"].isin([0, 1])).sum()
    missing = data["fire_detected"].isna().sum()

    print(
        f"{name.upper()}: "
        f"Invalid={invalid}, Missing={missing}"
    )

# ------------------------------------------------------------
# 9. SAVE SPLIT DATASETS
# ------------------------------------------------------------

print("\nSAVING TEMPORAL SPLITS")
print("-" * 70)

SPLIT_DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "temporal_splits"
)

os.makedirs(SPLIT_DATA_DIR, exist_ok=True)

for name, data in splits.items():

    output_path = os.path.join(
        SPLIT_DATA_DIR,
        f"{name}.csv"
    )

    data.to_csv(output_path, index=False)

    print(f"{name.upper()} saved: {output_path}")

# ------------------------------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------------------------------

all_checks_passed = (
    len(overlap_train_val) == 0
    and len(overlap_train_test) == 0
    and len(overlap_val_test) == 0
    and all(row_check_df["passed"])
    and all(df["fire_detected"].isin([0, 1]))
    and df["fire_detected"].notna().all()
)

print("\n" + "=" * 70)

if all_checks_passed:
    print("C5 TEMPORAL SPLIT COMPLETED SUCCESSFULLY")
else:
    print("C5 TEMPORAL SPLIT COMPLETED WITH WARNINGS")

print("=" * 70)

print(f"\nTables saved to: {TABLE_DIR}")
print(f"Split datasets saved to: {SPLIT_DATA_DIR}")
