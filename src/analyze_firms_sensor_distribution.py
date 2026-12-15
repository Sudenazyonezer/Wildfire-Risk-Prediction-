
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FIRMS_PATH = os.path.join(
    PROJECT_ROOT,
    "data", "raw", "firms",
    "firms_raw_2019_2026-12-11.csv"
)

CELLS_PATH = os.path.join(
    PROJECT_ROOT,
    "data", "archive", "cells.csv"
)

OUTPUT_FIGURES = os.path.join(
    PROJECT_ROOT,
    "outputs", "EDA", "A3_FIRMS", "figures"
)

OUTPUT_TABLES = os.path.join(
    PROJECT_ROOT,
    "outputs", "EDA", "A3_FIRMS", "tables"
)

os.makedirs(OUTPUT_FIGURES, exist_ok=True)
os.makedirs(OUTPUT_TABLES, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(RAW_FIRMS_PATH, low_memory=False)
cells = pd.read_csv(CELLS_PATH)

print("=" * 70)
print("FIRMS SENSOR DISTRIBUTION ANALYSIS")
print("=" * 70)

print("Raw FIRMS rows:", f"{len(df):,}")


# =========================================================
# FILTER DATE RANGE
# =========================================================

df["acq_date"] = pd.to_datetime(
    df["acq_date"],
    errors="coerce"
)

df = df[
    (df["acq_date"] >= "2019-01-01") &
    (df["acq_date"] <= "2025-12-31")
].copy()

print("Rows after date filtering:", f"{len(df):,}")


# =========================================================
# GRID MAPPING
# =========================================================

ORIGIN_LAT = 35.0
ORIGIN_LON = 25.0
STEP = 0.5

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

df["row"] = np.floor(
    (df["latitude"] - ORIGIN_LAT) / STEP
).astype(int)

df["col"] = np.floor(
    (df["longitude"] - ORIGIN_LON) / STEP
).astype(int)

df["cell_id"] = (
    "r" + df["row"].astype(str).str.zfill(2) +
    "_c" + df["col"].astype(str).str.zfill(3)
)

project_cells = set(cells["cell_id"])

df = df[
    df["cell_id"].isin(project_cells)
].copy()

print("Filtered project FIRMS rows:", f"{len(df):,}")
print("Unique project cells:", df["cell_id"].nunique())

print(
    "Date range:",
    df["acq_date"].min().date(),
    "-",
    df["acq_date"].max().date()
)


# =========================================================
# SENSOR INFORMATION VALIDATION
# =========================================================

sensor_columns = [
    col for col in ["satellite", "instrument", "source"]
    if col in df.columns
]

if not sensor_columns:
    raise ValueError(
        "No sensor information columns found in FIRMS data."
    )

print("\nAVAILABLE SENSOR COLUMNS:")
print(sensor_columns)

print("\nMISSING SENSOR VALUES")

for col in sensor_columns:
    print(
        f"{col}:",
        f"{df[col].isna().sum():,}"
    )


# =========================================================
# INDIVIDUAL SENSOR DISTRIBUTION
# =========================================================

for col in sensor_columns:

    distribution = (
        df[col]
        .fillna("Missing")
        .value_counts()
        .rename_axis(col)
        .reset_index(name="record_count")
    )

    distribution["percentage"] = (
        distribution["record_count"] /
        len(df) * 100
    )

    print(f"\n{col.upper()} DISTRIBUTION")
    print(distribution.to_string(index=False))

    # SAVE CSV

    csv_path = os.path.join(
        OUTPUT_TABLES,
        f"sensor_distribution_{col}.csv"
    )

    distribution.to_csv(
        csv_path,
        index=False
    )

    # CREATE PNG EVEN IF THERE IS ONLY ONE CATEGORY

    plt.figure(figsize=(9, 6))

    bars = plt.bar(
        distribution[col].astype(str),
        distribution["record_count"]
    )

    plt.title(
        f"FIRMS {col.capitalize()} Distribution"
    )

    plt.xlabel(col.capitalize())
    plt.ylabel("Number of Detections")
    plt.grid(axis="y", alpha=0.3)

    for bar, count, percentage in zip(
        bars,
        distribution["record_count"],
        distribution["percentage"]
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,.0f}\n({percentage:.2f}%)",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    png_path = os.path.join(
        OUTPUT_FIGURES,
        f"sensor_distribution_{col}.png"
    )

    plt.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved CSV:", csv_path)
    print("Saved PNG:", png_path)


# =========================================================
# COMBINED SENSOR DISTRIBUTION
# =========================================================

combined_distribution = (
    df.groupby(
        sensor_columns,
        dropna=False
    )
    .size()
    .reset_index(name="record_count")
)

combined_distribution["percentage"] = (
    combined_distribution["record_count"] /
    len(df) * 100
)

combined_path = os.path.join(
    OUTPUT_TABLES,
    "sensor_combined_distribution.csv"
)

combined_distribution.to_csv(
    combined_path,
    index=False
)

print("\nCOMBINED SENSOR DISTRIBUTION")
print(combined_distribution.to_string(index=False))


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("SENSOR ANALYSIS COMPLETED")
print("=" * 70)

print("Total filtered records:", f"{len(df):,}")

for col in sensor_columns:
    print(
        f"Unique {col} values:",
        df[col].nunique(dropna=False)
    )

print("\nOUTPUT FILES")
print("Figures:", OUTPUT_FIGURES)
print("Tables:", OUTPUT_TABLES)

print("\nAnalysis completed successfully.")
