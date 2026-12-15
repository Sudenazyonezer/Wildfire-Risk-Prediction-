
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "cleaned_master_table.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "EDA", "B3_Weather"
)

FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

wind_columns = ["wind_speed_max", "wind_gusts_max"]

print("=" * 70)
print("WIND ANALYSIS")
print("=" * 70)

print(f"\nTotal rows: {len(df):,}")
print(f"Grid cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min().date()} - {df['date'].max().date()}")

# ============================================================
# 1. GENERAL STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("GENERAL WIND STATISTICS")
print("=" * 70)

wind_stats = df[wind_columns].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(wind_stats.round(3))

wind_stats.to_csv(
    os.path.join(TABLE_DIR, "wind_descriptive_statistics.csv")
)

# ============================================================
# 2. MONTHLY WIND ANALYSIS
# ============================================================

monthly = df.groupby("month").agg(
    mean_wind_speed=("wind_speed_max", "mean"),
    median_wind_speed=("wind_speed_max", "median"),
    mean_wind_gusts=("wind_gusts_max", "mean"),
    median_wind_gusts=("wind_gusts_max", "median"),
    max_wind_speed=("wind_speed_max", "max"),
    max_wind_gusts=("wind_gusts_max", "max"),
    cell_day_count=("wind_speed_max", "count")
).reset_index()

monthly["month_name"] = monthly["month"].apply(
    lambda x: pd.Timestamp(2000, x, 1).strftime("%B")
)

print("\n" + "=" * 70)
print("MONTHLY WIND SUMMARY")
print("=" * 70)

print(monthly.round(3).to_string(index=False))

monthly.to_csv(
    os.path.join(TABLE_DIR, "monthly_wind_distribution.csv"),
    index=False
)

# Monthly wind speed plot

plt.figure(figsize=(12, 6))
plt.plot(
    monthly["month_name"],
    monthly["mean_wind_speed"],
    marker="o",
    label="Mean Maximum Wind Speed"
)
plt.plot(
    monthly["month_name"],
    monthly["mean_wind_gusts"],
    marker="o",
    label="Mean Maximum Wind Gusts"
)

plt.title("Monthly Wind Speed and Wind Gusts (2019-2025)")
plt.xlabel("Month")
plt.ylabel("Speed (km/h)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "monthly_wind_speed_gusts.png"),
    dpi=300
)
plt.close()

# ============================================================
# 3. YEARLY WIND ANALYSIS
# ============================================================

yearly = df.groupby("year").agg(
    mean_wind_speed=("wind_speed_max", "mean"),
    mean_wind_gusts=("wind_gusts_max", "mean"),
    max_wind_speed=("wind_speed_max", "max"),
    max_wind_gusts=("wind_gusts_max", "max"),
    cell_day_count=("wind_speed_max", "count")
).reset_index()

print("\n" + "=" * 70)
print("YEARLY WIND SUMMARY")
print("=" * 70)

print(yearly.round(3).to_string(index=False))

yearly.to_csv(
    os.path.join(TABLE_DIR, "yearly_wind_distribution.csv"),
    index=False
)

plt.figure(figsize=(10, 6))
plt.plot(
    yearly["year"],
    yearly["mean_wind_speed"],
    marker="o",
    label="Mean Maximum Wind Speed"
)
plt.plot(
    yearly["year"],
    yearly["mean_wind_gusts"],
    marker="o",
    label="Mean Maximum Wind Gusts"
)

plt.title("Yearly Wind Speed and Wind Gusts (2019-2025)")
plt.xlabel("Year")
plt.ylabel("Speed (km/h)")
plt.xticks(yearly["year"])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "yearly_wind_speed_gusts.png"),
    dpi=300
)
plt.close()

# ============================================================
# 4. WIND SPEED VS WIND GUSTS
# ============================================================

print("\n" + "=" * 70)
print("WIND SPEED AND GUST COMPARISON")
print("=" * 70)

df["gust_speed_difference"] = (
    df["wind_gusts_max"] - df["wind_speed_max"]
)

comparison = df[
    ["wind_speed_max", "wind_gusts_max", "gust_speed_difference"]
].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(comparison.round(3))

comparison.to_csv(
    os.path.join(TABLE_DIR, "wind_speed_gust_comparison.csv")
)

plt.figure(figsize=(9, 6))
plt.scatter(
    df["wind_speed_max"],
    df["wind_gusts_max"],
    alpha=0.15,
    s=8
)

plt.title("Wind Speed vs Wind Gusts")
plt.xlabel("Maximum Wind Speed (km/h)")
plt.ylabel("Maximum Wind Gusts (km/h)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "wind_speed_vs_gusts.png"),
    dpi=300
)
plt.close()

# ============================================================
# 5. EXTREME WIND RECORDS
# ============================================================

print("\n" + "=" * 70)
print("TOP 20 WIND SPEED RECORDS")
print("=" * 70)

top_wind_speed = df.nlargest(
    20, "wind_speed_max"
)[
    ["date", "cell_id", "province", "wind_speed_max", "wind_gusts_max"]
]

print(top_wind_speed.to_string(index=False))

top_wind_speed.to_csv(
    os.path.join(TABLE_DIR, "top_20_wind_speed_records.csv"),
    index=False
)

print("\n" + "=" * 70)
print("TOP 20 WIND GUST RECORDS")
print("=" * 70)

top_wind_gusts = df.nlargest(
    20, "wind_gusts_max"
)[
    ["date", "cell_id", "province", "wind_speed_max", "wind_gusts_max"]
]

print(top_wind_gusts.to_string(index=False))

top_wind_gusts.to_csv(
    os.path.join(TABLE_DIR, "top_20_wind_gust_records.csv"),
    index=False
)

# ============================================================
# 6. DATA QUALITY CHECK
# ============================================================

print("\n" + "=" * 70)
print("WIND DATA QUALITY CHECK")
print("=" * 70)

for col in wind_columns:
    print(f"\n{col}")
    print(f"Missing values: {df[col].isna().sum()}")
    print(f"Negative values: {(df[col] < 0).sum()}")
    print(f"Zero values: {(df[col] == 0).sum()}")
    print(f"Maximum: {df[col].max()}")

print("\nRecords where gusts are lower than wind speed:")
invalid_gusts = df[df["wind_gusts_max"] < df["wind_speed_max"]]

print(f"Count: {len(invalid_gusts)}")

if len(invalid_gusts) > 0:
    print(
        invalid_gusts[
            ["date", "cell_id", "province",
             "wind_speed_max", "wind_gusts_max"]
        ].head(20).to_string(index=False)
    )

# ============================================================
# 7. SAVE OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("SAVED FILES")
print("=" * 70)

print(f"Tables: {TABLE_DIR}")
print(f"Figures: {FIGURE_DIR}")

print("\nWind analysis completed successfully.")
