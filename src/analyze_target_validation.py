
import os
import pandas as pd
import numpy as np

# ============================================================
# 1. PATHS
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

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "C4_Target_Validation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("C4.1 - TARGET VALIDATION")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "cell_id",
    "date",
    "fire_count",
    "fire_detected"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["date"] = pd.to_datetime(
    df["date"], errors="coerce"
)

df["fire_count"] = pd.to_numeric(
    df["fire_count"], errors="coerce"
)

df["fire_detected"] = pd.to_numeric(
    df["fire_detected"], errors="coerce"
)

# ============================================================
# 3. BASIC DATA CHECKS
# ============================================================

print("\nDATASET OVERVIEW")
print("-" * 70)

print(f"Rows: {len(df):,}")
print(f"Unique cells: {df['cell_id'].nunique():,}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

# ============================================================
# 4. TARGET VALUE VALIDATION
# ============================================================

invalid_target = (
    df["fire_detected"].notna()
    & ~df["fire_detected"].isin([0, 1])
)

missing_target = df["fire_detected"].isna()

print("\nTARGET VALUE CHECK")
print("-" * 70)
print(f"Missing target values: {missing_target.sum():,}")
print(f"Invalid target values: {invalid_target.sum():,}")

# ============================================================
# 5. FIRE COUNT AND TARGET CONSISTENCY
# ============================================================

missing_fire_count = df["fire_count"].isna()

negative_fire_count = (
    df["fire_count"].notna()
    & (df["fire_count"] < 0)
)

expected_target = np.where(
    df["fire_count"].notna(),
    (df["fire_count"] > 0).astype(int),
    np.nan
)

count_target_mismatch = (
    df["fire_count"].notna()
    & df["fire_detected"].notna()
    & (df["fire_detected"] != expected_target)
)

print("\nFIRE COUNT - TARGET CONSISTENCY")
print("-" * 70)
print(f"Missing fire_count: {missing_fire_count.sum():,}")
print(f"Negative fire_count: {negative_fire_count.sum():,}")
print(f"Target mismatches: {count_target_mismatch.sum():,}")

# ============================================================
# 6. DUPLICATE CELL-DATE CHECK
# ============================================================

duplicate_mask = df.duplicated(
    subset=["cell_id", "date"],
    keep=False
)

duplicate_rows = df.loc[duplicate_mask].copy()

print("\nDUPLICATE CHECK")
print("-" * 70)
print(f"Duplicate cell-date rows: {duplicate_mask.sum():,}")
print(
    f"Unique duplicated cell-date combinations: "
    f"{duplicate_rows[['cell_id', 'date']].drop_duplicates().shape[0]:,}"
)

# ============================================================
# 7. DATE AND CELL VALIDATION
# ============================================================

missing_cell = df["cell_id"].isna()
missing_date = df["date"].isna()

print("\nCELL AND DATE CHECK")
print("-" * 70)
print(f"Missing cell_id: {missing_cell.sum():,}")
print(f"Missing date: {missing_date.sum():,}")

if df["date"].notna().any():
    expected_start = pd.Timestamp("2019-01-01")
    expected_end = pd.Timestamp("2025-12-31")

    print(
        f"Expected date range: "
        f"{expected_start.date()} - {expected_end.date()}"
    )

    print(
        f"Actual date range: "
        f"{df['date'].min().date()} - {df['date'].max().date()}"
    )

# ============================================================
# 8. DAILY RECORD COMPLETENESS PER CELL
# ============================================================

cell_day_counts = (
    df.groupby("cell_id")["date"]
    .nunique()
)

expected_days = 2557

print("\nCELL-DAY COMPLETENESS")
print("-" * 70)
print(f"Expected days per cell: {expected_days}")
print(f"Cells with expected days: {(cell_day_counts == expected_days).sum()}")
print(f"Cells with unexpected days: {(cell_day_counts != expected_days).sum()}")

# ============================================================
# 9. CREATE VALIDATION REPORT
# ============================================================

checks = [
    ("Missing target values", missing_target.sum()),
    ("Invalid target values", invalid_target.sum()),
    ("Missing fire_count", missing_fire_count.sum()),
    ("Negative fire_count", negative_fire_count.sum()),
    ("Fire count-target mismatches", count_target_mismatch.sum()),
    ("Duplicate cell-date rows", duplicate_mask.sum()),
    ("Missing cell_id", missing_cell.sum()),
    ("Missing date", missing_date.sum()),
    ("Cells with expected day count", (cell_day_counts == expected_days).sum()),
    ("Cells with unexpected day count", (cell_day_counts != expected_days).sum())
]

validation_report = pd.DataFrame(
    checks,
    columns=["validation_check", "result"]
)

validation_report.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "target_validation_report.csv"
    ),
    index=False
)

# Save mismatch examples if present
mismatch_examples = df.loc[
    count_target_mismatch,
    ["cell_id", "date", "fire_count", "fire_detected"]
]

mismatch_examples.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "fire_count_target_mismatches.csv"
    ),
    index=False
)

# Save duplicate examples if present
duplicate_rows.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "duplicate_cell_date_records.csv"
    ),
    index=False
)

# ============================================================
# 10. FINAL RESULT
# ============================================================

print("\nVALIDATION REPORT")
print("-" * 70)
print(validation_report.to_string(index=False))

print("\n" + "=" * 70)
print("TARGET VALIDATION COMPLETED")
print("=" * 70)

print(f"\nReport saved to: {OUTPUT_DIR}")

print("\nNOTE:")
print("No records were deleted or modified.")
print("This script only checks target consistency and data integrity.")
