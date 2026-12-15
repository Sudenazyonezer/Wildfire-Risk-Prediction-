
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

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

print("=" * 70)
print("WEATHER AND SOIL CORRELATION ANALYSIS")
print("=" * 70)

print(f"\nTotal rows: {len(df):,}")

# ============================================================
# SELECT VARIABLES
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

corr_data = df[variables].copy()

print("\nVariables included:")
for col in variables:
    print(f"- {col}")

# ============================================================
# 1. PEARSON CORRELATION
# ============================================================

pearson_corr = corr_data.corr(method="pearson")

print("\n" + "=" * 70)
print("PEARSON CORRELATION MATRIX")
print("=" * 70)

print(pearson_corr.round(3).to_string())

pearson_corr.to_csv(
    os.path.join(TABLE_DIR, "weather_pearson_correlation.csv")
)

# ============================================================
# 2. SPEARMAN CORRELATION
# ============================================================

spearman_corr = corr_data.corr(method="spearman")

print("\n" + "=" * 70)
print("SPEARMAN CORRELATION MATRIX")
print("=" * 70)

print(spearman_corr.round(3).to_string())

spearman_corr.to_csv(
    os.path.join(TABLE_DIR, "weather_spearman_correlation.csv")
)

# ============================================================
# 3. PEARSON HEATMAP
# ============================================================

plt.figure(figsize=(15, 12))

sns.heatmap(
    pearson_corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5
)

plt.title("Pearson Correlation: Weather and Soil Variables")
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "weather_pearson_correlation_heatmap.png"),
    dpi=300
)

plt.close()

# ============================================================
# 4. SPEARMAN HEATMAP
# ============================================================

plt.figure(figsize=(15, 12))

sns.heatmap(
    spearman_corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5
)

plt.title("Spearman Correlation: Weather and Soil Variables")
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "weather_spearman_correlation_heatmap.png"),
    dpi=300
)

plt.close()

# ============================================================
# 5. STRONG CORRELATION PAIRS
# ============================================================

print("\n" + "=" * 70)
print("STRONG CORRELATION PAIRS")
print("=" * 70)

pairs = []

for i in range(len(variables)):
    for j in range(i + 1, len(variables)):

        var1 = variables[i]
        var2 = variables[j]

        pearson_value = pearson_corr.loc[var1, var2]
        spearman_value = spearman_corr.loc[var1, var2]

        pairs.append({
            "variable_1": var1,
            "variable_2": var2,
            "pearson_correlation": pearson_value,
            "spearman_correlation": spearman_value
        })

pairs_df = pd.DataFrame(pairs)

pairs_df["absolute_pearson"] = (
    pairs_df["pearson_correlation"].abs()
)

strong_pairs = pairs_df[
    pairs_df["absolute_pearson"] >= 0.70
].sort_values(
    "absolute_pearson",
    ascending=False
)

if len(strong_pairs) > 0:
    print(
        strong_pairs.drop(
            columns=["absolute_pearson"]
        ).round(3).to_string(index=False)
    )
else:
    print("No variable pairs with |Pearson correlation| >= 0.70")

pairs_df.to_csv(
    os.path.join(TABLE_DIR, "weather_correlation_pairs.csv"),
    index=False
)

strong_pairs.to_csv(
    os.path.join(TABLE_DIR, "weather_strong_correlations.csv"),
    index=False
)

# ============================================================
# 6. CORRELATION WITH SOIL MOISTURE
# ============================================================

print("\n" + "=" * 70)
print("CORRELATION WITH SOIL MOISTURE")
print("=" * 70)

soil_targets = [
    "soil_moisture_surface",
    "soil_moisture_root_zone"
]

for target in soil_targets:

    print(f"\n{target}")

    target_corr = pearson_corr[target].drop(target)
    target_corr = target_corr.sort_values(
        key=abs,
        ascending=False
    )

    print(target_corr.round(3).to_string())

# ============================================================
# 7. CORRELATION WITH TEMPERATURE
# ============================================================

print("\n" + "=" * 70)
print("CORRELATION WITH TEMPERATURE")
print("=" * 70)

temperature_targets = [
    "temp_mean",
    "temp_max",
    "soil_temperature"
]

for target in temperature_targets:

    print(f"\n{target}")

    target_corr = pearson_corr[target].drop(target)
    target_corr = target_corr.sort_values(
        key=abs,
        ascending=False
    )

    print(target_corr.round(3).to_string())

# ============================================================
# 8. SAVE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SAVED FILES")
print("=" * 70)

print(f"Tables: {TABLE_DIR}")
print(f"Figures: {FIGURE_DIR}")

print("\nCorrelation analysis completed successfully.")
