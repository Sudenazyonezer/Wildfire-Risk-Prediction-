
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

soil_columns = [
    "soil_moisture_surface",
    "soil_moisture_root_zone",
    "soil_temperature"
]

print("=" * 70)
print("SOIL ANALYSIS")
print("=" * 70)

print(f"\nTotal rows: {len(df):,}")
print(f"Grid cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min().date()} - {df['date'].max().date()}")

# ============================================================
# 1. GENERAL SOIL STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("GENERAL SOIL STATISTICS")
print("=" * 70)

soil_stats = df[soil_columns].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(soil_stats.round(4))

soil_stats.to_csv(
    os.path.join(TABLE_DIR, "soil_descriptive_statistics.csv")
)

# ============================================================
# 2. MONTHLY SOIL ANALYSIS
# ============================================================

monthly = df.groupby("month").agg(
    mean_surface_moisture=("soil_moisture_surface", "mean"),
    mean_root_zone_moisture=("soil_moisture_root_zone", "mean"),
    mean_soil_temperature=("soil_temperature", "mean"),
    median_surface_moisture=("soil_moisture_surface", "median"),
    median_root_zone_moisture=("soil_moisture_root_zone", "median"),
    cell_day_count=("soil_temperature", "count")
).reset_index()

monthly["month_name"] = monthly["month"].apply(
    lambda x: pd.Timestamp(2000, x, 1).strftime("%B")
)

print("\n" + "=" * 70)
print("MONTHLY SOIL SUMMARY")
print("=" * 70)

print(monthly.round(4).to_string(index=False))

monthly.to_csv(
    os.path.join(TABLE_DIR, "monthly_soil_distribution.csv"),
    index=False
)

# Soil moisture plot

plt.figure(figsize=(12, 6))

plt.plot(
    monthly["month_name"],
    monthly["mean_surface_moisture"],
    marker="o",
    label="Surface Soil Moisture"
)

plt.plot(
    monthly["month_name"],
    monthly["mean_root_zone_moisture"],
    marker="o",
    label="Root Zone Soil Moisture"
)

plt.title("Monthly Soil Moisture Distribution (2019-2025)")
plt.xlabel("Month")
plt.ylabel("Soil Moisture (m³/m³)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "monthly_soil_moisture.png"),
    dpi=300
)
plt.close()

# Soil temperature plot

plt.figure(figsize=(12, 6))

plt.plot(
    monthly["month_name"],
    monthly["mean_soil_temperature"],
    marker="o"
)

plt.title("Monthly Soil Temperature (2019-2025)")
plt.xlabel("Month")
plt.ylabel("Soil Temperature (°C)")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "monthly_soil_temperature.png"),
    dpi=300
)
plt.close()

# ============================================================
# 3. YEARLY SOIL ANALYSIS
# ============================================================

yearly = df.groupby("year").agg(
    mean_surface_moisture=("soil_moisture_surface", "mean"),
    mean_root_zone_moisture=("soil_moisture_root_zone", "mean"),
    mean_soil_temperature=("soil_temperature", "mean"),
    cell_day_count=("soil_temperature", "count")
).reset_index()

print("\n" + "=" * 70)
print("YEARLY SOIL SUMMARY")
print("=" * 70)

print(yearly.round(4).to_string(index=False))

yearly.to_csv(
    os.path.join(TABLE_DIR, "yearly_soil_distribution.csv"),
    index=False
)

plt.figure(figsize=(10, 6))

plt.plot(
    yearly["year"],
    yearly["mean_surface_moisture"],
    marker="o",
    label="Surface Soil Moisture"
)

plt.plot(
    yearly["year"],
    yearly["mean_root_zone_moisture"],
    marker="o",
    label="Root Zone Soil Moisture"
)

plt.title("Yearly Soil Moisture Distribution (2019-2025)")
plt.xlabel("Year")
plt.ylabel("Soil Moisture (m³/m³)")
plt.xticks(yearly["year"])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "yearly_soil_moisture.png"),
    dpi=300
)
plt.close()

# ============================================================
# 4. SURFACE VS ROOT ZONE COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("SURFACE VS ROOT ZONE MOISTURE COMPARISON")
print("=" * 70)

df["soil_moisture_difference"] = (
    df["soil_moisture_surface"] -
    df["soil_moisture_root_zone"]
)

print(
    df[
        [
            "soil_moisture_surface",
            "soil_moisture_root_zone",
            "soil_moisture_difference"
        ]
    ].describe().round(4)
)

print("\nCorrelation:")
print(
    df[
        ["soil_moisture_surface", "soil_moisture_root_zone"]
    ].corr().round(4)
)

# Scatter plot with sampled points for readability

sample = df.sample(
    n=min(10000, len(df)),
    random_state=42
)

plt.figure(figsize=(8, 7))

plt.scatter(
    sample["soil_moisture_surface"],
    sample["soil_moisture_root_zone"],
    alpha=0.25,
    s=10
)

plt.title("Surface vs Root Zone Soil Moisture")
plt.xlabel("Surface Soil Moisture (m³/m³)")
plt.ylabel("Root Zone Soil Moisture (m³/m³)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "surface_vs_root_zone_moisture.png"),
    dpi=300
)
plt.close()

# ============================================================
# 5. SOIL DATA QUALITY CHECK
# ============================================================

print("\n" + "=" * 70)
print("SOIL DATA QUALITY CHECK")
print("=" * 70)

for col in soil_columns:
    print(f"\n{col}")
    print(f"Missing values: {df[col].isna().sum()}")
    print(f"Negative values: {(df[col] < 0).sum()}")
    print(f"Zero values: {(df[col] == 0).sum()}")
    print(f"Minimum: {df[col].min()}")
    print(f"Maximum: {df[col].max()}")

# Inspect negative root-zone moisture records

negative_root = df[df["soil_moisture_root_zone"] < 0]

print("\nNegative root-zone moisture records:")
print(f"Count: {len(negative_root)}")

if len(negative_root) > 0:
    print(
        negative_root[
            [
                "date",
                "cell_id",
                "province",
                "soil_moisture_root_zone"
            ]
        ].head(20).to_string(index=False)
    )

# ============================================================
# 6. SAVE SOIL MOISTURE DIFFERENCE SUMMARY
# ============================================================

difference_summary = df["soil_moisture_difference"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

difference_summary.to_csv(
    os.path.join(TABLE_DIR, "soil_moisture_difference_statistics.csv"),
    header=["value"]
)

print("\n" + "=" * 70)
print("SAVED FILES")
print("=" * 70)

print(f"Tables: {TABLE_DIR}")
print(f"Figures: {FIGURE_DIR}")

print("\nSoil analysis completed successfully.")
