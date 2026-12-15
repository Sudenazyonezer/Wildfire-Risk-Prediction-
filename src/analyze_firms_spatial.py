
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MASTER_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_master_table.csv"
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
print("A3 - SPATIAL FIRE DISTRIBUTION ANALYSIS")
print("=" * 65)

master = pd.read_csv(MASTER_PATH)
cells = pd.read_csv(CELLS_PATH)

print("\nMaster table rows:", len(master))
print("Grid cells:", len(cells))

# =====================================================
# 2. AGGREGATE FIRE DATA BY CELL
# =====================================================

master["fire_count"] = pd.to_numeric(
    master["fire_count"], errors="coerce"
)

master["fire_detected"] = pd.to_numeric(
    master["fire_detected"], errors="coerce"
)

spatial_stats = (
    master.groupby("cell_id")
    .agg(
        total_fire_detections=("fire_count", "sum"),
        positive_cell_days=("fire_detected", "sum"),
        total_days=("date", "nunique")
    )
    .reset_index()
)

# Add geographic coordinates
spatial_stats = spatial_stats.merge(
    cells[["cell_id", "lat", "lon", "province"]],
    on="cell_id",
    how="left",
    validate="one_to_one"
)

# Check missing coordinates
print("\nMissing coordinates:",
      spatial_stats[["lat", "lon"]].isna().sum().sum())

# Sort by total detections
spatial_stats = spatial_stats.sort_values(
    "total_fire_detections",
    ascending=False
)

spatial_stats.to_csv(
    TABLES_DIR / "spatial_fire_statistics.csv",
    index=False
)

# =====================================================
# 3. SUMMARY
# =====================================================

print("\nSPATIAL FIRE SUMMARY")
print("Number of cells:", len(spatial_stats))
print(
    "Total FIRMS detections:",
    spatial_stats["total_fire_detections"].sum()
)
print(
    "Total positive cell-days:",
    spatial_stats["positive_cell_days"].sum()
)

print("\nTOP 10 CELLS BY FIRMS DETECTIONS")

print(
    spatial_stats[
        [
            "cell_id",
            "province",
            "total_fire_detections",
            "positive_cell_days"
        ]
    ].head(10).to_string(index=False)
)

print("\nTOP 10 CELLS BY POSITIVE CELL-DAYS")

print(
    spatial_stats.sort_values(
        "positive_cell_days",
        ascending=False
    )[
        [
            "cell_id",
            "province",
            "total_fire_detections",
            "positive_cell_days"
        ]
    ].head(10).to_string(index=False)
)

# =====================================================
# 4. MAP 1 - TOTAL FIRMS DETECTIONS
# =====================================================

plt.figure(figsize=(12, 9))

scatter = plt.scatter(
    spatial_stats["lon"],
    spatial_stats["lat"],
    c=spatial_stats["total_fire_detections"],
    s=100,
    cmap="YlOrRd",
    marker="s",
    edgecolors="black",
    linewidths=0.3
)

plt.colorbar(
    scatter,
    label="Total FIRMS Detection Records"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "Spatial Distribution of FIRMS Detections (2019-2025)"
)

plt.grid(alpha=0.2)
plt.axis("equal")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "spatial_fire_detections.png",
    dpi=300
)

plt.close()

# =====================================================
# 5. MAP 2 - POSITIVE CELL-DAYS
# =====================================================

plt.figure(figsize=(12, 9))

scatter = plt.scatter(
    spatial_stats["lon"],
    spatial_stats["lat"],
    c=spatial_stats["positive_cell_days"],
    s=100,
    cmap="YlOrRd",
    marker="s",
    edgecolors="black",
    linewidths=0.3
)

plt.colorbar(
    scatter,
    label="Number of Positive Cell-Days"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "Spatial Distribution of Positive Cell-Days (2019-2025)"
)

plt.grid(alpha=0.2)
plt.axis("equal")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "spatial_positive_cell_days.png",
    dpi=300
)

plt.close()

# =====================================================
# 6. COMPLETION
# =====================================================

print("\n" + "=" * 65)
print("SPATIAL FIRE EDA COMPLETED")
print("=" * 65)

print("\nFigures saved:")
print("- spatial_fire_detections.png")
print("- spatial_positive_cell_days.png")

print("\nTable saved:")
print("- spatial_fire_statistics.csv")

print("\nOutput directory:")
print(OUTPUT_DIR)
