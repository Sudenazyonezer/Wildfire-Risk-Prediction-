
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIT_PATH = (
    PROJECT_ROOT / "data/processed/firms_spatial_audit.csv"
)

CELL_OUTPUT = (
    PROJECT_ROOT
    / "data/processed/firms_outside_grid_cell_summary.csv"
)

YEAR_OUTPUT = (
    PROJECT_ROOT
    / "data/processed/firms_outside_grid_yearly_summary.csv"
)

# --------------------------------------------------
# 1. LOAD AUDIT DATA
# --------------------------------------------------

print("FIRMS kontrol raporu okunuyor...")

df = pd.read_csv(AUDIT_PATH, parse_dates=["acq_date"])

# Yalnızca Türkiye içinde olup mevcut grid dışında
outside_grid = df[
    df["spatial_status"] == "TURKEY_BUT_OUTSIDE_GRID"
].copy()

print("İncelenecek FIRMS kaydı:", len(outside_grid))

# --------------------------------------------------
# 2. CELL-LEVEL ANALYSIS
# --------------------------------------------------

cell_summary = (
    outside_grid
    .groupby("cell_id")
    .agg(
        firms_records=("cell_id", "size"),
        unique_fire_days=("acq_date", "nunique"),
        first_detection=("acq_date", "min"),
        last_detection=("acq_date", "max"),
        mean_latitude=("latitude", "mean"),
        mean_longitude=("longitude", "mean"),
    )
    .reset_index()
)

cell_summary = cell_summary.sort_values(
    "firms_records",
    ascending=False
)

# --------------------------------------------------
# 3. YEARLY ANALYSIS
# --------------------------------------------------

outside_grid["year"] = outside_grid["acq_date"].dt.year

yearly_summary = (
    outside_grid
    .groupby("year")
    .agg(
        firms_records=("cell_id", "size"),
        unique_cells=("cell_id", "nunique"),
        unique_detection_days=("acq_date", "nunique"),
    )
    .reset_index()
)

# --------------------------------------------------
# 4. SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("OUTSIDE GRID FIRMS ANALYSIS")
print("=" * 60)

print("\nToplam Türkiye içi / grid dışı FIRMS:", len(outside_grid))

print("Farklı yeni hücre sayısı:", cell_summary["cell_id"].nunique())

print(
    "Toplam hücre-gün:",
    cell_summary["unique_fire_days"].sum()
)

print(
    "En fazla kayıt bulunan hücre:",
    cell_summary.iloc[0]["cell_id"]
)

print(
    "Bu hücredeki kayıt sayısı:",
    cell_summary.iloc[0]["firms_records"]
)

print("\nEN YOĞUN İLK 20 HÜCRE:")
print(
    cell_summary.head(20).to_string(index=False)
)

print("\nYILLARA GÖRE DAĞILIM:")
print(yearly_summary.to_string(index=False))

# --------------------------------------------------
# 5. SAVE REPORTS
# --------------------------------------------------

cell_summary.to_csv(CELL_OUTPUT, index=False)
yearly_summary.to_csv(YEAR_OUTPUT, index=False)

print("\nRaporlar kaydedildi:")
print(CELL_OUTPUT)
print(YEAR_OUTPUT)

# --------------------------------------------------
# 6. CONSISTENCY CHECK
# --------------------------------------------------

print("\n===== CONSISTENCY CHECK =====")

print("Ham kayıt:", len(outside_grid))
print("Hücre özetindeki toplam:", cell_summary["firms_records"].sum())
print("Yıllık özetteki toplam:", yearly_summary["firms_records"].sum())

if (
    len(outside_grid)
    == cell_summary["firms_records"].sum()
    == yearly_summary["firms_records"].sum()
):
    print("SONUÇ: TOPLAMLAR EŞLEŞİYOR.")
else:
    print("UYARI: TOPLAMLAR EŞLEŞMİYOR!")
