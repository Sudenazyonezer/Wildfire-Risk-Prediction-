
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "cleaned_master_table.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "EDA",
    "B3_Weather"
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

precip_col = "precipitation_sum"

print("=" * 70)
print("PRECIPITATION ANALYSIS")
print("=" * 70)

print(f"\nTotal rows: {len(df):,}")
print(f"Unique grid cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min().date()} - {df['date'].max().date()}")

# ============================================================
# 1. GENERAL PRECIPITATION STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("GENERAL PRECIPITATION STATISTICS")
print("=" * 70)

precip_stats = df[precip_col].describe()

print(precip_stats)

zero_days = (df[precip_col] == 0).sum()
rainy_days = (df[precip_col] > 0).sum()
negative_values = (df[precip_col] < 0).sum()

total_rows = len(df)

general_summary = pd.DataFrame({
    "metric": [
        "total_cell_days",
        "zero_precipitation_cell_days",
        "positive_precipitation_cell_days",
        "negative_precipitation_cell_days",
        "zero_precipitation_percentage",
        "positive_precipitation_percentage"
    ],
    "value": [
        total_rows,
        zero_days,
        rainy_days,
        negative_values,
        zero_days / total_rows * 100,
        rainy_days / total_rows * 100
    ]
})

print("\nPRECIPITATION DAY DISTRIBUTION")
print(general_summary.to_string(index=False))

general_summary.to_csv(
    os.path.join(TABLE_DIR, "precipitation_general_summary.csv"),
    index=False
)

# ============================================================
# 2. MONTHLY PRECIPITATION ANALYSIS
# ============================================================

monthly = df.groupby("month").agg(
    mean_precipitation=(precip_col, "mean"),
    median_precipitation=(precip_col, "median"),
    total_precipitation=(precip_col, "sum"),
    rainy_cell_days=(precip_col, lambda x: (x > 0).sum()),
    zero_rain_cell_days=(precip_col, lambda x: (x == 0).sum()),
    cell_day_count=(precip_col, "count")
).reset_index()

monthly["rainy_day_percentage"] = (
    monthly["rainy_cell_days"] / monthly["cell_day_count"] * 100
)

monthly["month_name"] = monthly["month"].apply(
    lambda x: pd.Timestamp(2000, x, 1).strftime("%B")
)

print("\n" + "=" * 70)
print("MONTHLY PRECIPITATION SUMMARY")
print("=" * 70)

print(monthly.round(3).to_string(index=False))

monthly.to_csv(
    os.path.join(TABLE_DIR, "monthly_precipitation_distribution.csv"),
    index=False
)

# Monthly mean precipitation plot

plt.figure(figsize=(12, 6))
plt.bar(
    monthly["month_name"],
    monthly["mean_precipitation"]
)
plt.title("Monthly Mean Precipitation (2019-2025)")
plt.xlabel("Month")
plt.ylabel("Mean Daily Precipitation (mm)")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "monthly_mean_precipitation.png"),
    dpi=300
)
plt.close()

# Monthly rainy cell-day percentage plot

plt.figure(figsize=(12, 6))
plt.bar(
    monthly["month_name"],
    monthly["rainy_day_percentage"]
)
plt.title("Monthly Percentage of Rainy Cell-Days (2019-2025)")
plt.xlabel("Month")
plt.ylabel("Rainy Cell-Days (%)")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "monthly_rainy_day_percentage.png"),
    dpi=300
)
plt.close()


# ============================================================
# 3. YEARLY PRECIPITATION ANALYSIS
# ============================================================

yearly = df.groupby("year").agg(
    mean_precipitation=(precip_col, "mean"),
    median_precipitation=(precip_col, "median"),
    total_precipitation=(precip_col, "sum"),
    rainy_cell_days=(precip_col, lambda x: (x > 0).sum()),
    zero_rain_cell_days=(precip_col, lambda x: (x == 0).sum()),
    cell_day_count=(precip_col, "count")
).reset_index()

yearly["rainy_day_percentage"] = (
    yearly["rainy_cell_days"] / yearly["cell_day_count"] * 100
)

print("\n" + "=" * 70)
print("YEARLY PRECIPITATION SUMMARY")
print("=" * 70)

print(yearly.round(3).to_string(index=False))

yearly.to_csv(
    os.path.join(TABLE_DIR, "yearly_precipitation_distribution.csv"),
    index=False
)

plt.figure(figsize=(11, 6))
plt.plot(
    yearly["year"],
    yearly["mean_precipitation"],
    marker="o"
)
plt.title("Yearly Mean Precipitation (2019-2025)")
plt.xlabel("Year")
plt.ylabel("Mean Daily Precipitation (mm)")
plt.xticks(yearly["year"])
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "yearly_mean_precipitation.png"),
    dpi=300
)
plt.close()


# ============================================================
# 4. PRECIPITATION ON RAINY CELL-DAYS
# ============================================================

rainy_precip = df.loc[df[precip_col] > 0, precip_col]

print("\n" + "=" * 70)
print("RAINY CELL-DAY PRECIPITATION STATISTICS")
print("=" * 70)

if len(rainy_precip) > 0:
    rainy_stats = rainy_precip.describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )

    print(rainy_stats)

    rainy_stats.to_csv(
        os.path.join(TABLE_DIR, "rainy_day_precipitation_statistics.csv"),
        header=["precipitation_mm"]
    )

    plt.figure(figsize=(10, 6))
    plt.hist(rainy_precip, bins=50, edgecolor="black")
    plt.title("Precipitation Distribution on Rainy Cell-Days")
    plt.xlabel("Daily Precipitation (mm)")
    plt.ylabel("Frequency")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, "rainy_day_precipitation_histogram.png"),
        dpi=300
    )
    plt.close()

    # Boxplot

    plt.figure(figsize=(9, 5))
    plt.boxplot(rainy_precip, vert=False)
    plt.title("Rainy Cell-Day Precipitation Boxplot")
    plt.xlabel("Daily Precipitation (mm)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, "rainy_day_precipitation_boxplot.png"),
        dpi=300
    )
    plt.close()


# ============================================================
# 5. EXTREME PRECIPITATION VALUES
# ============================================================

print("\n" + "=" * 70)
print("EXTREME PRECIPITATION VALUES")
print("=" * 70)

top_precipitation = df.nlargest(
    20,
    precip_col
)[
    ["date", "cell_id", "province", precip_col]
].copy()

print(top_precipitation.to_string(index=False))

top_precipitation.to_csv(
    os.path.join(TABLE_DIR, "top_20_precipitation_records.csv"),
    index=False
)

# ============================================================
# 6. NEGATIVE VALUE CHECK
# ============================================================

print("\n" + "=" * 70)
print("PRECIPITATION DATA QUALITY CHECK")
print("=" * 70)

print(f"Missing values: {df[precip_col].isna().sum()}")
print(f"Negative values: {negative_values}")
print(f"Zero values: {zero_days}")
print(f"Positive values: {rainy_days}")

if negative_values > 0:
    print("\nNegative precipitation records:")
    print(
        df.loc[
            df[precip_col] < 0,
            ["date", "cell_id", "province", precip_col]
        ].head(20).to_string(index=False)
    )

# ============================================================
# 7. SAVE DESCRIPTIVE STATISTICS
# ============================================================

precip_stats.to_csv(
    os.path.join(TABLE_DIR, "precipitation_descriptive_statistics.csv"),
    header=["value"]
)

print("\n" + "=" * 70)
print("SAVED FILES")
print("=" * 70)

print(f"Tables: {TABLE_DIR}")
print(f"Figures: {FIGURE_DIR}")

print("\nPrecipitation analysis completed successfully.")
