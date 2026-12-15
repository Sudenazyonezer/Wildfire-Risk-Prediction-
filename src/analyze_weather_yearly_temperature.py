
import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASTER_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "cleaned_master_table.csv"
)

OUTPUT_FIGURES = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "B3_Weather",
    "figures"
)

OUTPUT_TABLES = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "B3_Weather",
    "tables"
)

os.makedirs(OUTPUT_FIGURES, exist_ok=True)
os.makedirs(OUTPUT_TABLES, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(MASTER_PATH)

df["date"] = pd.to_datetime(df["date"])

print("=" * 70)
print("YEARLY TEMPERATURE DISTRIBUTION")
print("=" * 70)

print("Total rows:", f"{len(df):,}")


# =========================================================
# YEARLY AGGREGATION
# =========================================================

df["year"] = df["date"].dt.year

yearly_temperature = (
    df.groupby("year")
    .agg(
        mean_temperature=("temp_mean", "mean"),
        mean_daily_max_temperature=("temp_max", "mean"),
        minimum_temperature=("temp_mean", "min"),
        maximum_temperature=("temp_max", "max"),
        cell_day_count=("date", "count")
    )
    .reset_index()
)

print("\nYEARLY TEMPERATURE SUMMARY")
print(yearly_temperature.to_string(index=False))


# =========================================================
# SAVE TABLE
# =========================================================

table_path = os.path.join(
    OUTPUT_TABLES,
    "yearly_temperature_distribution.csv"
)

yearly_temperature.to_csv(
    table_path,
    index=False
)


# =========================================================
# VISUALIZATION
# =========================================================

plt.figure(figsize=(11, 6))

plt.plot(
    yearly_temperature["year"],
    yearly_temperature["mean_temperature"],
    marker="o",
    linewidth=2,
    label="Mean Temperature"
)

plt.plot(
    yearly_temperature["year"],
    yearly_temperature["mean_daily_max_temperature"],
    marker="s",
    linewidth=2,
    label="Mean Daily Maximum Temperature"
)

plt.title("Yearly Temperature Distribution (2019–2025)")
plt.xlabel("Year")
plt.ylabel("Temperature (°C)")
plt.xticks(yearly_temperature["year"])
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()

figure_path = os.path.join(
    OUTPUT_FIGURES,
    "yearly_temperature_distribution.png"
)

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\nSAVED FILES")
print("Table:", table_path)
print("Figure:", figure_path)

print("\nAnalysis completed successfully.")
