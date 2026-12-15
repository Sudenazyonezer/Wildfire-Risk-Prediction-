import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cleaned_master_table.csv"
)

df = pd.read_csv(FILE_PATH)

print("=" * 60)
print("MASTER TABLE QUALITY CHECK")
print("=" * 60)

print("\n1. DATASET SIZE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. DATE RANGE")
df["date"] = pd.to_datetime(df["date"])

print("Start date:", df["date"].min())
print("End date:", df["date"].max())
print("Unique dates:", df["date"].nunique())

print("\n3. CELL COUNT")
print("Unique cells:", df["cell_id"].nunique())

print("\n4. DUPLICATE CHECK")
duplicates = df.duplicated(
    subset=["cell_id", "date"]
).sum()

print("Duplicate cell-date records:", duplicates)

print("\n5. EXPECTED ROW COUNT")
expected_rows = 325 * 2557

print("Expected:", expected_rows)
print("Actual:", len(df))
print("Matches:", len(df) == expected_rows)

print("\n6. MISSING VALUES")
print(df.isnull().sum())

print("\n7. RECORDS PER CELL")
records = df.groupby("cell_id").size()

print("Minimum:", records.min())
print("Maximum:", records.max())
print("Cells with unexpected record count:", 
      (records != 2557).sum())

print("\n" + "=" * 60)
print("CHECK COMPLETED")
print("=" * 60)