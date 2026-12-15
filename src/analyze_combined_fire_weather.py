
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
    "C3_Combined"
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
print("C3 - COMBINED FIRE AND WEATHER EDA")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["fire_detected"] = pd.to_numeric(
    df["fire_detected"], errors="coerce"
)

df = df.dropna(subset=["date", "fire_detected"]).copy()
df["fire_detected"] = df["fire_detected"].astype(int)

df["month"] = df["date"].dt.month

print("\nDATASET OVERVIEW")
print("-" * 70)
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")
print(f"Unique cells: {df['cell_id'].nunique():,}")

class_counts = df["fire_detected"].value_counts().sort_index()

print("\nTARGET DISTRIBUTION")
print("-" * 70)
print(f"No fire (0): {class_counts.get(0, 0):,}")
print(f"Fire (1):    {class_counts.get(1, 0):,}")
print(f"Fire ratio:  {df['fire_detected'].mean() * 100:.2f}%")

# ============================================================
# 3. SELECT WEATHER AND SOIL VARIABLES
# ============================================================

features = [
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
    "soil_temperature",
    "vpd_max"
]

available_features = [
    col for col in features if col in df.columns
]

missing_features = [
    col for col in features if col not in df.columns
]

if missing_features:
    print("\nWARNING - Missing columns:")
    print(missing_features)

if not available_features:
    raise ValueError("No expected weather/soil columns were found.")

# Convert selected columns to numeric
for col in available_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ============================================================
# 4. GROUP SUMMARY: FIRE VS NO FIRE
# ============================================================

print("\nGROUP SUMMARY")
print("-" * 70)

group_summary = (
    df.groupby("fire_detected")[available_features]
    .agg(["count", "mean", "median", "std"])
)

group_summary.to_csv(
    os.path.join(TABLE_DIR, "fire_vs_no_fire_group_summary.csv")
)

print(group_summary.round(4).to_string())

# ============================================================
# 5. MEAN AND MEDIAN DIFFERENCES
# ============================================================

comparison_rows = []

for feature in available_features:

    no_fire = df.loc[
        df["fire_detected"] == 0, feature
    ].dropna()

    fire = df.loc[
        df["fire_detected"] == 1, feature
    ].dropna()

    if len(no_fire) == 0 or len(fire) == 0:
        continue

    no_fire_mean = no_fire.mean()
    fire_mean = fire.mean()

    pooled_std = np.sqrt(
        (no_fire.var() + fire.var()) / 2
    )

    standardized_difference = (
        (fire_mean - no_fire_mean) / pooled_std
        if pooled_std > 0 else np.nan
    )

    comparison_rows.append({
        "feature": feature,
        "no_fire_count": len(no_fire),
        "fire_count": len(fire),
        "no_fire_mean": no_fire_mean,
        "fire_mean": fire_mean,
        "mean_difference_fire_minus_no_fire": (
            fire_mean - no_fire_mean
        ),
        "no_fire_median": no_fire.median(),
        "fire_median": fire.median(),
        "standardized_mean_difference": standardized_difference
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    os.path.join(TABLE_DIR, "fire_no_fire_feature_comparison.csv"),
    index=False
)

print("\nMEAN DIFFERENCE: FIRE - NO FIRE")
print("-" * 70)
print(
    comparison_df[
        [
            "feature",
            "no_fire_mean",
            "fire_mean",
            "mean_difference_fire_minus_no_fire"
        ]
    ].round(4).to_string(index=False)
)

# ============================================================
# 6. BOXPLOTS: FIRE VS NO FIRE
# ============================================================

plot_groups = {
    "Temperature": ["temp_max", "temp_mean"],
    "Humidity": ["humidity_mean", "dew_point_mean"],
    "Precipitation": ["precipitation_sum"],
    "Wind": ["wind_speed_max", "wind_gusts_max"],
    "Soil": [
        "soil_moisture_surface",
        "soil_moisture_root_zone",
        "soil_temperature"
    ],
    "Dryness Indicators": [
        "vpd_max",
        "evapotranspiration_et0"
    ]
}

for group_name, group_features in plot_groups.items():

    selected = [
        col for col in group_features
        if col in available_features
    ]

    if not selected:
        continue

    fig, axes = plt.subplots(
        1,
        len(selected),
        figsize=(6 * len(selected), 5)
    )

    if len(selected) == 1:
        axes = [axes]

    for ax, feature in zip(axes, selected):

        sns.boxplot(
            data=df,
            x="fire_detected",
            y=feature,
            hue="fire_detected",
            legend=False,
            showfliers=False,
            ax=ax
        )

        ax.set_title(feature.replace("_", " ").title())
        ax.set_xlabel("Fire Detected (0 = No, 1 = Yes)")
        ax.set_ylabel(feature)

    fig.suptitle(
        f"{group_name}: Fire vs No Fire",
        fontsize=14
    )

    plt.tight_layout()

    filename = (
        group_name.lower().replace(" ", "_")
        + "_fire_vs_no_fire.png"
    )

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ============================================================
# 7. MONTHLY FIRE RATE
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
    os.path.join(TABLE_DIR, "monthly_fire_rate.csv"),
    index=False
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=monthly_summary,
    x="month",
    y="fire_rate_percent"
)

plt.title("Monthly Fire Detection Rate")
plt.xlabel("Month")
plt.ylabel("Fire Detection Rate (%)")
plt.xticks(range(12), [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
])

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "monthly_fire_rate.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nMONTHLY FIRE RATE")
print("-" * 70)
print(
    monthly_summary[
        ["month", "total_cell_days", "fire_cell_days",
         "fire_rate_percent"]
    ].round(3).to_string(index=False)
)

# ============================================================
# 8. CORRELATION WITH FIRE TARGET
# ============================================================

correlation_data = df[
    available_features + ["fire_detected"]
].copy()

pearson_corr = correlation_data.corr(
    method="pearson",
    numeric_only=True
)

spearman_corr = correlation_data.corr(
    method="spearman",
    numeric_only=True
)

pearson_corr.to_csv(
    os.path.join(TABLE_DIR, "combined_pearson_correlation.csv")
)

spearman_corr.to_csv(
    os.path.join(TABLE_DIR, "combined_spearman_correlation.csv")
)

target_corr = (
    pearson_corr["fire_detected"]
    .drop("fire_detected")
    .sort_values()
)

target_corr.to_csv(
    os.path.join(TABLE_DIR, "weather_target_correlation.csv"),
    header=["pearson_correlation"]
)

print("\nPEARSON CORRELATION WITH FIRE TARGET")
print("-" * 70)
print(target_corr.round(4).to_string())

plt.figure(figsize=(10, 7))

sns.barplot(
    x=target_corr.values,
    y=target_corr.index
)

plt.axvline(0, color="black", linewidth=1)
plt.title("Weather and Soil Correlation with Fire Detection")
plt.xlabel("Pearson Correlation")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "weather_target_correlation.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 9. FULL CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(13, 10))

sns.heatmap(
    pearson_corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True
)

plt.title("Combined Fire and Weather Pearson Correlation")
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "combined_correlation_heatmap.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 10. SAVE FINAL SUMMARY
# ============================================================

summary_lines = [
    "C3 - COMBINED FIRE AND WEATHER EDA",
    "=" * 60,
    f"Total rows: {len(df):,}",
    f"Unique cells: {df['cell_id'].nunique():,}",
    f"Date range: {df['date'].min()} - {df['date'].max()}",
    f"No-fire cell-days: {class_counts.get(0, 0):,}",
    f"Fire cell-days: {class_counts.get(1, 0):,}",
    f"Fire rate: {df['fire_detected'].mean() * 100:.2f}%",
    "",
    "Features analyzed:",
    *available_features,
    "",
    "Important note:",
    "These are descriptive same-day associations.",
    "They do not establish causality or validate future prediction.",
    "Future prediction must use information available before target day."
]

with open(
    os.path.join(TABLE_DIR, "C3_analysis_summary.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(summary_lines))

print("\n" + "=" * 70)
print("C3 COMBINED EDA COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nFigures saved to:\n{FIGURE_DIR}")
print(f"\nTables saved to:\n{TABLE_DIR}")
