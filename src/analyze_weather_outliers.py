
import pandas as pd
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_master_table.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "EDA" / "B3_Weather"
TABLE_DIR = OUTPUT_DIR / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_PATH)

print("=" * 70)
print("WEATHER OUTLIER ANALYSIS")
print("=" * 70)

print(f"\nTotal rows: {len(df):,}")

# ============================================================
# VARIABLES
# ============================================================

variables = [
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
    "soil_temperature"
]

# ============================================================
# OUTLIER ANALYSIS
# ============================================================

summary_results = []
extreme_records = []

for column in variables:

    series = df[column].dropna()

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    p1 = series.quantile(0.01)
    p99 = series.quantile(0.99)
    p999 = series.quantile(0.999)

    below_iqr = series < lower_bound
    above_iqr = series > upper_bound

    below_p1 = series < p1
    above_p99 = series > p99
    above_p999 = series > p999

    summary_results.append({
        "variable": column,
        "count": len(series),
        "minimum": series.min(),
        "maximum": series.max(),
        "q1": q1,
        "median": series.median(),
        "q3": q3,
        "iqr_lower_bound": lower_bound,
        "iqr_upper_bound": upper_bound,
        "below_iqr_count": int(below_iqr.sum()),
        "above_iqr_count": int(above_iqr.sum()),
        "below_iqr_percentage": below_iqr.mean() * 100,
        "above_iqr_percentage": above_iqr.mean() * 100,
        "p1": p1,
        "p99": p99,
        "p99_9": p999,
        "below_p1_count": int(below_p1.sum()),
        "above_p99_count": int(above_p99.sum()),
        "above_p99_9_count": int(above_p999.sum())
    })

    # Lowest 10 records
    lowest = df.nsmallest(10, column)

    # Highest 10 records
    highest = df.nlargest(10, column)

    selected = pd.concat([lowest, highest]).drop_duplicates()

    for _, row in selected.iterrows():

        value = row[column]

        if value < lower_bound:
            iqr_status = "Below IQR lower bound"
        elif value > upper_bound:
            iqr_status = "Above IQR upper bound"
        else:
            iqr_status = "Within IQR bounds"

        if value < p1:
            percentile_status = "Below P1"
        elif value > p999:
            percentile_status = "Above P99.9"
        elif value > p99:
            percentile_status = "Above P99"
        else:
            percentile_status = "Within P1-P99 range"

        extreme_records.append({
            "variable": column,
            "cell_id": row.get("cell_id"),
            "province": row.get("province"),
            "date": row.get("date"),
            "value": value,
            "iqr_status": iqr_status,
            "percentile_status": percentile_status
        })

# ============================================================
# SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame(summary_results)
records_df = pd.DataFrame(extreme_records)

summary_path = TABLE_DIR / "weather_outlier_summary.csv"
records_path = TABLE_DIR / "weather_extreme_records.csv"

summary_df.to_csv(summary_path, index=False)
records_df.to_csv(records_path, index=False)

# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("OUTLIER SUMMARY")
print("=" * 70)

display_columns = [
    "variable",
    "minimum",
    "maximum",
    "iqr_lower_bound",
    "iqr_upper_bound",
    "below_iqr_count",
    "above_iqr_count",
    "below_p1_count",
    "above_p99_count",
    "above_p99_9_count"
]

print(summary_df[display_columns].to_string(index=False))

print("\n" + "=" * 70)
print("EXTREME RECORDS")
print("=" * 70)

print(records_df.to_string(index=False))

print("\n" + "=" * 70)
print("SAVED FILES")
print("=" * 70)

print(f"Summary: {summary_path}")
print(f"Extreme records: {records_path}")

print("\nWeather outlier analysis completed successfully.")
print("No data was modified or removed.")
