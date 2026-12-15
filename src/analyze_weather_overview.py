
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

print("=" * 75)
print("B3 - WEATHER DATA OVERVIEW")
print("=" * 75)

print("\nDATASET INFORMATION")
print("Rows:", f"{len(df):,}")
print("Columns:", len(df.columns))
print("Unique cells:", df["cell_id"].nunique())
print("Date range:", df["date"].min().date(), "-", df["date"].max().date())


# =========================================================
# WEATHER AND SOIL VARIABLES
# =========================================================

weather_variables = [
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
    "vpd_max",
    "soil_temperature",
    "elevation"
]

available_variables = [
    col for col in weather_variables
    if col in df.columns
]

missing_columns = [
    col for col in weather_variables
    if col not in df.columns
]

print("\nAVAILABLE VARIABLES")
print(available_variables)

print("\nMISSING COLUMNS")
print(missing_columns)

if missing_columns:
    raise ValueError(
        f"Expected columns are missing: {missing_columns}"
    )


# =========================================================
# MISSING VALUE ANALYSIS
# =========================================================

missing_summary = pd.DataFrame({
    "variable": available_variables,
    "missing_count": [
        df[col].isna().sum()
        for col in available_variables
    ],
    "missing_percentage": [
        df[col].isna().mean() * 100
        for col in available_variables
    ],
    "non_missing_count": [
        df[col].notna().sum()
        for col in available_variables
    ]
})

print("\nMISSING VALUE SUMMARY")
print(missing_summary.to_string(index=False))

missing_path = os.path.join(
    OUTPUT_TABLES,
    "weather_missing_value_summary.csv"
)

missing_summary.to_csv(missing_path, index=False)


# =========================================================
# DESCRIPTIVE STATISTICS
# =========================================================

descriptive_stats = (
    df[available_variables]
    .describe()
    .T
    .reset_index()
    .rename(columns={"index": "variable"})
)

print("\nDESCRIPTIVE STATISTICS")
print(descriptive_stats.to_string(index=False))

stats_path = os.path.join(
    OUTPUT_TABLES,
    "weather_descriptive_statistics.csv"
)

descriptive_stats.to_csv(stats_path, index=False)


# =========================================================
# MISSING VALUE VISUALIZATION
# =========================================================

plt.figure(figsize=(12, 7))

bars = plt.barh(
    missing_summary["variable"],
    missing_summary["missing_percentage"]
)

plt.xlabel("Missing Values (%)")
plt.ylabel("Variable")
plt.title("Weather and Soil Variables - Missing Value Distribution")
plt.xlim(left=0)
plt.grid(axis="x", alpha=0.3)

for bar, value in zip(
    bars,
    missing_summary["missing_percentage"]
):
    plt.text(
        value,
        bar.get_y() + bar.get_height() / 2,
        f" {value:.2f}%",
        va="center"
    )

plt.tight_layout()

missing_figure_path = os.path.join(
    OUTPUT_FIGURES,
    "weather_missing_value_distribution.png"
)

plt.savefig(
    missing_figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("WEATHER OVERVIEW COMPLETED")
print("=" * 75)

print("Total weather/soil variables:", len(available_variables))
print("Variables with missing values:",
      (missing_summary["missing_count"] > 0).sum())

print("\nSAVED FILES")
print("Missing summary:", missing_path)
print("Descriptive statistics:", stats_path)
print("Missing value figure:", missing_figure_path)

print("\nAnalysis completed successfully.")
