
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. PATHS AND SETTINGS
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
    "C4_Target"
)

FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("C4 - TARGET DISTRIBUTION ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["fire_detected"] = pd.to_numeric(
    df["fire_detected"], errors="coerce"
)

df = df.dropna(
    subset=["date", "fire_detected", "cell_id"]
).copy()

df["fire_detected"] = df["fire_detected"].astype(int)
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

print("\nDATASET OVERVIEW")
print("-" * 70)
print(f"Rows: {len(df):,}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

# ============================================================
# 3. OVERALL TARGET DISTRIBUTION
# ============================================================

target_counts = (
    df["fire_detected"]
    .value_counts()
    .sort_index()
)

target_summary = pd.DataFrame({
    "class": [0, 1],
    "class_name": ["No Fire", "Fire"],
    "count": [
        target_counts.get(0, 0),
        target_counts.get(1, 0)
    ]
})

target_summary["percentage"] = (
    target_summary["count"] / len(df) * 100
)

target_summary.to_csv(
    os.path.join(TABLE_DIR, "overall_target_distribution.csv"),
    index=False
)

print("\nOVERALL TARGET DISTRIBUTION")
print("-" * 70)
print(target_summary.to_string(index=False))

negative_count = target_counts.get(0, 0)
positive_count = target_counts.get(1, 0)

print(
    f"\nClass imbalance ratio: "
    f"{negative_count / positive_count:.2f}:1"
)

plt.figure(figsize=(8, 6))

sns.barplot(
    data=target_summary,
    x="class_name",
    y="count"
)

plt.title("Overall Fire Detection Distribution")
plt.xlabel("Target Class")
plt.ylabel("Cell-Day Count")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURE_DIR, "overall_target_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 4. YEARLY TARGET DISTRIBUTION
# ============================================================

yearly_summary = (
    df.groupby("year")
    .agg(
        total_cell_days=("fire_detected", "size"),
        fire_cell_days=("fire_detected", "sum"),
        no_fire_cell_days=("fire_detected", lambda x: (x == 0).sum()),
        fire_rate=("fire_detected", "mean")
    )
    .reset_index()
)

yearly_summary["fire_rate_percent"] = (
    yearly_summary["fire_rate"] * 100
)

yearly_summary.to_csv(
    os.path.join(TABLE_DIR, "yearly_target_distribution.csv"),
    index=False
)

print("\nYEARLY TARGET DISTRIBUTION")
print("-" * 70)
print(yearly_summary.round(4).to_string(index=False))

plt.figure(figsize=(11, 6))

sns.barplot(
    data=yearly_summary,
    x="year",
    y="fire_rate_percent"
)

plt.title("Yearly Fire Detection Rate")
plt.xlabel("Year")
plt.ylabel("Fire Rate (%)")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURE_DIR, "yearly_fire_rate.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Yearly positive and negative cell-day counts
yearly_counts = yearly_summary.melt(
    id_vars="year",
    value_vars=["fire_cell_days", "no_fire_cell_days"],
    var_name="class",
    value_name="count"
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=yearly_counts,
    x="year",
    y="count",
    hue="class"
)

plt.title("Yearly Fire and No-Fire Cell-Day Counts")
plt.xlabel("Year")
plt.ylabel("Cell-Day Count")
plt.legend(title="Target Class")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURE_DIR, "yearly_class_counts.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 5. MONTHLY TARGET DISTRIBUTION
# ============================================================

monthly_summary = (
    df.groupby("month")
    .agg(
        total_cell_days=("fire_detected", "size"),
        fire_cell_days=("fire_detected", "sum"),
        fire_rate=("fire_detected", "mean")
    )
    .reset_index()
)

monthly_summary["fire_rate_percent"] = (
    monthly_summary["fire_rate"] * 100
)

monthly_summary.to_csv(
    os.path.join(TABLE_DIR, "monthly_target_distribution.csv"),
    index=False
)

print("\nMONTHLY TARGET DISTRIBUTION")
print("-" * 70)
print(monthly_summary.round(4).to_string(index=False))

plt.figure(figsize=(12, 6))

sns.barplot(
    data=monthly_summary,
    x="month",
    y="fire_rate_percent"
)

plt.title("Monthly Fire Detection Rate")
plt.xlabel("Month")
plt.ylabel("Fire Rate (%)")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURE_DIR, "monthly_fire_rate.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 6. CELL-LEVEL FIRE DISTRIBUTION
# ============================================================

cell_summary = (
    df.groupby("cell_id")
    .agg(
        total_days=("fire_detected", "size"),
        fire_days=("fire_detected", "sum"),
        no_fire_days=("fire_detected", lambda x: (x == 0).sum()),
        fire_rate=("fire_detected", "mean")
    )
    .reset_index()
)

cell_summary["fire_rate_percent"] = (
    cell_summary["fire_rate"] * 100
)

cell_summary = cell_summary.sort_values(
    "fire_rate_percent",
    ascending=False
)

cell_summary.to_csv(
    os.path.join(TABLE_DIR, "cell_level_fire_distribution.csv"),
    index=False
)

print("\nTOP 15 CELLS BY FIRE RATE")
print("-" * 70)
print(
    cell_summary.head(15).round(4).to_string(index=False)
)

print("\nBOTTOM 15 CELLS BY FIRE RATE")
print("-" * 70)
print(
    cell_summary.tail(15).round(4).to_string(index=False)
)

plt.figure(figsize=(12, 7))

sns.histplot(
    data=cell_summary,
    x="fire_rate_percent",
    bins=25,
    kde=True
)

plt.title("Distribution of Fire Rates Across Grid Cells")
plt.xlabel("Cell-Level Fire Rate (%)")
plt.ylabel("Number of Grid Cells")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURE_DIR, "cell_fire_rate_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 7. CONSECUTIVE FIRE DAYS
# ============================================================

df = df.sort_values(["cell_id", "date"]).copy()

df["previous_fire"] = (
    df.groupby("cell_id")["fire_detected"].shift(1)
)

df["previous_date"] = (
    df.groupby("cell_id")["date"].shift(1)
)

# Only compare consecutive calendar days
consecutive_day = (
    df["date"] - df["previous_date"]
).dt.days == 1

df["previous_day_fire"] = np.where(
    consecutive_day,
    df["previous_fire"],
    np.nan
)

valid_previous = df.dropna(
    subset=["previous_day_fire"]
).copy()

transition_summary = (
    valid_previous.groupby(
        ["previous_day_fire", "fire_detected"]
    )
    .size()
    .reset_index(name="count")
)

transition_summary["previous_day_fire"] = (
    transition_summary["previous_day_fire"].astype(int)
)

transition_summary["fire_detected"] = (
    transition_summary["fire_detected"].astype(int)
)

transition_summary.to_csv(
    os.path.join(TABLE_DIR, "consecutive_day_transitions.csv"),
    index=False
)

transition_matrix = pd.crosstab(
    valid_previous["previous_day_fire"],
    valid_previous["fire_detected"],
    normalize="index"
) * 100

transition_matrix.to_csv(
    os.path.join(TABLE_DIR, "consecutive_day_transition_percentages.csv")
)

print("\nCONSECUTIVE DAY FIRE TRANSITIONS")
print("-" * 70)
print(transition_summary.to_string(index=False))

print("\nTRANSITION PERCENTAGES")
print("-" * 70)
print(transition_matrix.round(3).to_string())

plt.figure(figsize=(8, 6))

sns.heatmap(
    transition_matrix,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    cbar_kws={"label": "Percentage (%)"}
)

plt.title("Consecutive Day Fire Transition Matrix")
plt.xlabel("Current Day Fire Detection")
plt.ylabel("Previous Day Fire Detection")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURE_DIR, "consecutive_day_transition_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 8. DATA INTEGRITY CHECKS
# ============================================================

duplicate_cell_dates = df.duplicated(
    subset=["cell_id", "date"]
).sum()

invalid_target_values = (
    ~df["fire_detected"].isin([0, 1])
).sum()

cell_day_counts = df.groupby("cell_id").size()

integrity_summary = pd.DataFrame({
    "check": [
        "Duplicate cell-date rows",
        "Invalid target values",
        "Cells with expected 2557 days",
        "Cells with unexpected day count",
        "Missing target values"
    ],
    "result": [
        duplicate_cell_dates,
        invalid_target_values,
        (cell_day_counts == 2557).sum(),
        (cell_day_counts != 2557).sum(),
        df["fire_detected"].isna().sum()
    ]
})

integrity_summary.to_csv(
    os.path.join(TABLE_DIR, "target_integrity_checks.csv"),
    index=False
)

print("\nTARGET INTEGRITY CHECKS")
print("-" * 70)
print(integrity_summary.to_string(index=False))

# ============================================================
# 9. FINAL SUMMARY
# ============================================================

summary = [
    "C4 - TARGET DISTRIBUTION ANALYSIS",
    "=" * 60,
    f"Total rows: {len(df):,}",
    f"Unique cells: {df['cell_id'].nunique()}",
    f"Positive cell-days: {positive_count:,}",
    f"Negative cell-days: {negative_count:,}",
    f"Fire ratio: {positive_count / len(df) * 100:.2f}%",
    f"Class imbalance ratio: {negative_count / positive_count:.2f}:1",
    f"Duplicate cell-date rows: {duplicate_cell_dates}",
    f"Invalid target values: {invalid_target_values}",
    "",
    "This analysis is descriptive.",
    "Consecutive-day patterns do not establish causality.",
    "No data was modified or resampled."
]

with open(
    os.path.join(TABLE_DIR, "C4_analysis_summary.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(summary))

print("\n" + "=" * 70)
print("C4 TARGET ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nFigures saved to:\n{FIGURE_DIR}")
print(f"\nTables saved to:\n{TABLE_DIR}")
