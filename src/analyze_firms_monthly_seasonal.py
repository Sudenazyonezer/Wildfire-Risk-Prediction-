
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FIRMS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "firms"
    / "firms_raw_2019_2026-12-11.csv"
)

CELLS_PATH = (
    PROJECT_ROOT
    / "data"
    / "archive"
    / "cells.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "EDA" / "A3_FIRMS"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# 1. LOAD DATA
# =====================================================

print("=" * 65)
print("A3 - MONTHLY AND SEASONAL FIRE EDA")
print("=" * 65)

firms = pd.read_csv(FIRMS_PATH)
cells = pd.read_csv(CELLS_PATH)

print("Raw FIRMS records:", len(firms))
print("Project grid cells:", len(cells))

# =====================================================
# 2. DATA CLEANING AND FILTERING
# =====================================================

firms["acq_date"] = pd.to_datetime(
    firms["acq_date"],
    errors="coerce"
)

firms["latitude"] = pd.to_numeric(
    firms["latitude"],
    errors="coerce"
)

firms["longitude"] = pd.to_numeric(
    firms["longitude"],
    errors="coerce"
)

firms = firms.dropna(
    subset=["acq_date", "latitude", "longitude"]
).copy()

# Project grid configuration
ORIGIN_LAT = 35.0
ORIGIN_LON = 25.0
STEP = 0.5

firms["row"] = np.floor(
    (firms["latitude"] - ORIGIN_LAT) / STEP
).astype(int)

firms["col"] = np.floor(
    (firms["longitude"] - ORIGIN_LON) / STEP
).astype(int)

firms["cell_id"] = (
    "r"
    + firms["row"].map(lambda x: f"{x:02d}")
    + "_c"
    + firms["col"].map(lambda x: f"{x:03d}")
)

# Keep only records assigned to the 325 project cells
firms = firms[
    firms["cell_id"].isin(cells["cell_id"])
].copy()

# Project period: 2019-2025
firms = firms[
    (firms["acq_date"] >= "2019-01-01")
    & (firms["acq_date"] <= "2025-12-31")
].copy()

firms["year"] = firms["acq_date"].dt.year
firms["month"] = firms["acq_date"].dt.month

print("\nFiltered FIRMS records:", len(firms))
print("Date range:", firms["acq_date"].min(),
      "to", firms["acq_date"].max())
print("Unique grid cells:", firms["cell_id"].nunique())

# =====================================================
# 3. MONTHLY DISTRIBUTION
# =====================================================

monthly_counts = (
    firms.groupby("month")
    .size()
    .reindex(range(1, 13), fill_value=0)
)

monthly_percentages = (
    monthly_counts / monthly_counts.sum() * 100
)

monthly_table = pd.DataFrame({
    "month": range(1, 13),
    "fire_detections": monthly_counts.values,
    "percentage": monthly_percentages.values
})

monthly_table.to_csv(
    TABLES_DIR / "monthly_fire_distribution.csv",
    index=False
)

print("\nMONTHLY FIRE DISTRIBUTION")
print(monthly_table.to_string(index=False))

plt.figure(figsize=(11, 6))
plt.bar(
    monthly_table["month"],
    monthly_table["fire_detections"]
)

plt.xticks(range(1, 13))
plt.xlabel("Month")
plt.ylabel("FIRMS Detection Records")
plt.title("Monthly Fire Detection Distribution (2019-2025)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "monthly_fire_distribution.png",
    dpi=300
)
plt.close()

# =====================================================
# 4. SEASONAL DISTRIBUTION
# =====================================================

season_map = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn"
}

firms["season"] = firms["month"].map(season_map)

season_order = [
    "Winter",
    "Spring",
    "Summer",
    "Autumn"
]

season_counts = (
    firms.groupby("season")
    .size()
    .reindex(season_order, fill_value=0)
)

season_percentages = (
    season_counts / season_counts.sum() * 100
)

season_table = pd.DataFrame({
    "season": season_order,
    "fire_detections": season_counts.values,
    "percentage": season_percentages.values
})

season_table.to_csv(
    TABLES_DIR / "seasonal_fire_distribution.csv",
    index=False
)

print("\nSEASONAL FIRE DISTRIBUTION")
print(season_table.to_string(index=False))

plt.figure(figsize=(9, 6))
plt.bar(
    season_table["season"],
    season_table["fire_detections"]
)

plt.xlabel("Season")
plt.ylabel("FIRMS Detection Records")
plt.title("Seasonal Fire Detection Distribution (2019-2025)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "seasonal_fire_distribution.png",
    dpi=300
)
plt.close()

# =====================================================
# 5. YEARLY-MONTHLY DISTRIBUTION
# =====================================================

yearly_monthly = pd.crosstab(
    firms["year"],
    firms["month"]
).reindex(
    index=range(2019, 2026),
    columns=range(1, 13),
    fill_value=0
)

yearly_monthly.to_csv(
    TABLES_DIR / "yearly_monthly_distribution.csv"
)

# Convert yearly counts to percentages
yearly_monthly_pct = (
    yearly_monthly.div(
        yearly_monthly.sum(axis=1),
        axis=0
    ) * 100
)

print("\nYEARLY-MONTHLY FIRE DISTRIBUTION")
print(yearly_monthly)


plt.figure(figsize=(15, 8))

plt.imshow(
    yearly_monthly_pct.values,
    aspect="auto",
    cmap="YlOrRd"
)

plt.colorbar(label="Percentage of yearly detections (%)")

plt.xticks(
    range(12),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)

plt.yticks(
    range(7),
    range(2019, 2026)
)

# Write percentage values inside each heatmap cell
for i in range(yearly_monthly_pct.shape[0]):
    for j in range(yearly_monthly_pct.shape[1]):
        value = yearly_monthly_pct.iloc[i, j]

        plt.text(
            j,
            i,
            f"{value:.1f}%",
            ha="center",
            va="center",
            fontsize=8,
            color="black"
        )

plt.xlabel("Month")
plt.ylabel("Year")
plt.title("Yearly-Monthly Fire Detection Distribution (%)")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "yearly_monthly_heatmap.png",
    dpi=300
)
plt.close()


# =====================================================
# 6. COMPLETION
# =====================================================

print("\n" + "=" * 65)
print("MONTHLY AND SEASONAL EDA COMPLETED")
print("=" * 65)

print("\nFigures saved to:")
print(FIGURES_DIR)

print("\nTables saved to:")
print(TABLES_DIR)

print("\nGenerated figures:")
for file in FIGURES_DIR.glob("*.png"):
    print("-", file.name)

print("\nGenerated tables:")
for file in TABLES_DIR.glob("*.csv"):
    print("-", file.name)
