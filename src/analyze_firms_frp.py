
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FIRMS_PATH = (
    PROJECT_ROOT / "data" / "raw" / "firms"
    / "firms_raw_2019_2026-12-11.csv"
)

CELLS_PATH = (
    PROJECT_ROOT / "data" / "archive" / "cells.csv"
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
print("A3 - FRP DISTRIBUTION ANALYSIS")
print("=" * 65)

firms = pd.read_csv(FIRMS_PATH, low_memory=False)
cells = pd.read_csv(CELLS_PATH)

# =====================================================
# 2. FILTER PROJECT DATA
# =====================================================

firms["acq_date"] = pd.to_datetime(
    firms["acq_date"], errors="coerce"
)

firms["latitude"] = pd.to_numeric(
    firms["latitude"], errors="coerce"
)

firms["longitude"] = pd.to_numeric(
    firms["longitude"], errors="coerce"
)

firms["frp"] = pd.to_numeric(
    firms["frp"], errors="coerce"
)

firms = firms.dropna(
    subset=["acq_date", "latitude", "longitude"]
).copy()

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
    "r" + firms["row"].map(lambda x: f"{x:02d}")
    + "_c" + firms["col"].map(lambda x: f"{x:03d}")
)

firms = firms[
    firms["cell_id"].isin(cells["cell_id"])
].copy()

firms = firms[
    (firms["acq_date"] >= "2019-01-01")
    & (firms["acq_date"] <= "2025-12-31")
].copy()

print("\nFiltered FIRMS records:", len(firms))

# =====================================================
# 3. FRP DATA
# =====================================================

print("\nFRP QUALITY CHECK")

print("Total records:", len(firms))
print("Missing FRP:", firms["frp"].isna().sum())

frp = firms["frp"].dropna()

print("Valid FRP records:", len(frp))
print("Zero or negative FRP:", (frp <= 0).sum())

# FRP should be positive for this analysis
frp = frp[frp > 0]

# =====================================================
# 4. DESCRIPTIVE STATISTICS
# =====================================================

statistics = pd.DataFrame({
    "metric": [
        "count",
        "mean",
        "median",
        "std",
        "min",
        "q1",
        "q3",
        "p95",
        "p99",
        "max"
    ],
    "value": [
        frp.count(),
        frp.mean(),
        frp.median(),
        frp.std(),
        frp.min(),
        frp.quantile(0.25),
        frp.quantile(0.75),
        frp.quantile(0.95),
        frp.quantile(0.99),
        frp.max()
    ]
})

statistics.to_csv(
    TABLES_DIR / "frp_descriptive_statistics.csv",
    index=False
)

print("\nFRP DESCRIPTIVE STATISTICS")
print(statistics.to_string(index=False))

# =====================================================
# 5. FRP HISTOGRAM
# =====================================================

plt.figure(figsize=(11, 6))

plt.hist(
    frp,
    bins=60,
    edgecolor="black"
)

plt.xlabel("FRP (MW)")
plt.ylabel("Frequency")
plt.title("FRP Distribution - 2019 to 2025")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "frp_histogram.png",
    dpi=300
)

plt.close()

# =====================================================
# 6. FRP BOXPLOT
# =====================================================

plt.figure(figsize=(10, 5))

plt.boxplot(
    frp,
    vert=False,
    showfliers=True
)

plt.xlabel("FRP (MW)")
plt.title("FRP Boxplot - 2019 to 2025")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "frp_boxplot.png",
    dpi=300
)

plt.close()

# =====================================================
# 7. COMPLETION
# =====================================================

print("\n" + "=" * 65)
print("FRP EDA COMPLETED")
print("=" * 65)

print("\nFigures:")
for file in FIGURES_DIR.glob("frp_*.png"):
    print("-", file.name)

print("\nTables:")
for file in TABLES_DIR.glob("frp_*.csv"):
    print("-", file.name)
