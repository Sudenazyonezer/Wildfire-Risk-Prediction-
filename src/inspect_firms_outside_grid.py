
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

FIRMS_FILE = RAW / "firms" / "firms_raw_2019_2026-12-11.csv"
MASTER_FILE = OUT / "cleaned_master_table.csv"

ORIGIN_LAT = 35.0
ORIGIN_LON = 25.0
GRID_SIZE = 0.5

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

print("=" * 65)
print("FIRMS OUTSIDE GRID ANALYSIS")
print("=" * 65)

master = pd.read_csv(MASTER_FILE, low_memory=False)

firms = pd.read_csv(FIRMS_FILE, low_memory=False)

valid_cells = set(master["cell_id"].astype(str).unique())

firms["date"] = pd.to_datetime(
    firms["acq_date"], errors="coerce"
)

firms = firms[
    (firms["date"] >= "2019-01-01") &
    (firms["date"] <= "2025-12-31")
].copy()

firms["latitude"] = pd.to_numeric(
    firms["latitude"], errors="coerce"
)

firms["longitude"] = pd.to_numeric(
    firms["longitude"], errors="coerce"
)

firms = firms.dropna(
    subset=["latitude", "longitude", "date"]
).copy()

# ------------------------------------------------------------
# 2. MAP FIRMS TO GRID
# ------------------------------------------------------------

firms["row"] = np.floor(
    (firms["latitude"] - ORIGIN_LAT) / GRID_SIZE
).astype(int)

firms["col"] = np.floor(
    (firms["longitude"] - ORIGIN_LON) / GRID_SIZE
).astype(int)

firms["cell_id"] = (
    "r" + firms["row"].astype(str).str.zfill(2)
    + "_c" + firms["col"].astype(str).str.zfill(3)
)

firms["inside_grid"] = firms["cell_id"].isin(valid_cells)

# ------------------------------------------------------------
# 3. GRID BOUNDARIES
# ------------------------------------------------------------

grid_parts = pd.Series(list(valid_cells)).str.extract(
    r"r(\d+)_c(\d+)"
).astype(int)

min_row = grid_parts[0].min()
max_row = grid_parts[0].max()

min_col = grid_parts[1].min()
max_col = grid_parts[1].max()

firms["inside_grid_rectangle"] = (
    firms["row"].between(min_row, max_row)
    & firms["col"].between(min_col, max_col)
)

firms["outside_reason"] = np.select(
    [
        firms["inside_grid"],
        firms["inside_grid_rectangle"]
    ],
    [
        "INSIDE_VALID_GRID",
        "INSIDE_RECTANGLE_BUT_INVALID_CELL"
    ],
    default="OUTSIDE_GRID_RECTANGLE"
)

# ------------------------------------------------------------
# 4. GENERAL SUMMARY
# ------------------------------------------------------------

print("\nGRID INDEX BOUNDARIES")
print("Minimum row:", min_row)
print("Maximum row:", max_row)
print("Minimum col:", min_col)
print("Maximum col:", max_col)

print("\nFIRMS COORDINATE RANGE")
print("Latitude:", firms["latitude"].min(),
      "-", firms["latitude"].max())
print("Longitude:", firms["longitude"].min(),
      "-", firms["longitude"].max())

print("\nOUTSIDE REASON COUNTS")
print(firms["outside_reason"].value_counts())

# ------------------------------------------------------------
# 5. YEAR DISTRIBUTION
# ------------------------------------------------------------

firms["year"] = firms["date"].dt.year

yearly = pd.crosstab(
    firms["year"],
    firms["outside_reason"]
)

print("\nYEARLY DISTRIBUTION")
print(yearly)

yearly.to_csv(
    OUT / "firms_outside_grid_by_year.csv",
    encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 6. SOURCE DISTRIBUTION
# ------------------------------------------------------------

for column in ["source", "satellite", "instrument",
               "confidence", "type"]:

    if column not in firms.columns:
        continue

    print(f"\nDISTRIBUTION BY {column.upper()}")

    result = pd.crosstab(
        firms[column].fillna("MISSING"),
        firms["outside_reason"]
    )

    print(result)

    result.to_csv(
        OUT / f"firms_outside_grid_by_{column}.csv",
        encoding="utf-8-sig"
    )

# ------------------------------------------------------------
# 7. OUTSIDE RECORD SAMPLE
# ------------------------------------------------------------

outside = firms[
    firms["outside_reason"] != "INSIDE_VALID_GRID"
].copy()

sample_columns = [
    "latitude",
    "longitude",
    "date",
    "cell_id",
    "row",
    "col",
    "source",
    "satellite",
    "instrument",
    "confidence",
    "type",
    "frp",
    "outside_reason"
]

sample_columns = [
    col for col in sample_columns
    if col in outside.columns
]

outside[sample_columns].head(1000).to_csv(
    OUT / "firms_outside_grid_sample.csv",
    index=False,
    encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 8. SAVE FULL SUMMARY
# ------------------------------------------------------------

summary = (
    firms.groupby("outside_reason")
    .agg(
        record_count=("latitude", "size"),
        min_latitude=("latitude", "min"),
        max_latitude=("latitude", "max"),
        min_longitude=("longitude", "min"),
        max_longitude=("longitude", "max")
    )
    .reset_index()
)

summary.to_csv(
    OUT / "firms_outside_grid_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print("Outside summary:",
      OUT / "firms_outside_grid_summary.csv")

print("Yearly report:",
      OUT / "firms_outside_grid_by_year.csv")

print("Outside sample:",
      OUT / "firms_outside_grid_sample.csv")
