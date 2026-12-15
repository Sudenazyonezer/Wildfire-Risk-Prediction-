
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
df["month"] = df["date"].dt.month

print("=" * 70)
print("MONTHLY TEMPERATURE AND HUMIDITY ANALYSIS")
print("=" * 70)


# =========================================================
# MONTHLY AGGREGATION
# =========================================================

monthly_summary = (
    df.groupby("month")
    .agg(
        mean_temperature=("temp_mean", "mean"),
        mean_max_temperature=("temp_max", "mean"),
        mean_humidity=("humidity_mean", "mean"),
        mean_dew_point=("dew_point_mean", "mean"),
        cell_day_count=("date", "count")
    )
    .reset_index()
)

monthly_summary["month_name"] = monthly_summary["month"].map({
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December"
})

print("\nMONTHLY TEMPERATURE AND HUMIDITY SUMMARY")
print(monthly_summary.to_string(index=False))


# =========================================================
# SAVE TABLE
# =========================================================

table_path = os.path.join(
    OUTPUT_TABLES,
    "monthly_temperature_humidity_distribution.csv"
)

monthly_summary.to_csv(table_path, index=False)


# =========================================================
# TEMPERATURE VISUALIZATION
# =========================================================

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_summary["month_name"],
    monthly_summary["mean_temperature"],
    marker="o",
    label="Mean Temperature"
)

plt.plot(
    monthly_summary["month_name"],
    monthly_summary["mean_max_temperature"],
    marker="s",
    label="Mean Daily Maximum Temperature"
)

plt.title("Monthly Temperature Distribution (2019–2025)")
plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=30)
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()

temperature_path = os.path.join(
    OUTPUT_FIGURES,
    "monthly_temperature_distribution.png"
)

plt.savefig(
    temperature_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# HUMIDITY VISUALIZATION
# =========================================================

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_summary["month_name"],
    monthly_summary["mean_humidity"],
    marker="o",
    label="Mean Relative Humidity"
)

plt.title("Monthly Relative Humidity Distribution (2019–2025)")
plt.xlabel("Month")
plt.ylabel("Relative Humidity (%)")
plt.xticks(rotation=30)
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()

humidity_path = os.path.join(
    OUTPUT_FIGURES,
    "monthly_humidity_distribution.png"
)

plt.savefig(
    humidity_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\nSAVED FILES")
print("Table:", table_path)
print("Temperature figure:", temperature_path)
print("Humidity figure:", humidity_path)

print("\nAnalysis completed successfully.")
