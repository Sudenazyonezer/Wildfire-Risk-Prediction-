
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIT_PATH = PROJECT_ROOT / "data/processed/firms_spatial_audit.csv"
MASTER_PATH = PROJECT_ROOT / "data/processed/cleaned_master_table.csv"
GRID_PATH = PROJECT_ROOT / "data/archive/cells.csv"

# 1. Verileri oku
audit = pd.read_csv(AUDIT_PATH, parse_dates=["acq_date"])
master = pd.read_csv(MASTER_PATH, parse_dates=["date"])
cells = pd.read_csv(GRID_PATH)

grid_ids = set(cells["cell_id"])

# 2. Mevcut gridde bulunan TÜM FIRMS kayıtları
# Sadece Türkiye içindeki noktaları değil, grid hücrelerine
# düşen tüm noktaları kontrol ediyoruz.
mapped = audit[
    audit["cell_id"].isin(grid_ids)
].copy()

mapped = mapped.dropna(subset=["acq_date", "cell_id"])

mapped["date"] = mapped["acq_date"].dt.strftime("%Y-%m-%d")
master["date"] = master["date"].dt.strftime("%Y-%m-%d")

# 3. FIRMS kayıtlarını hücre + gün bazında say
firms_daily = (
    mapped.groupby(["cell_id", "date"])
    .size()
    .reset_index(name="firms_count")
)

# 4. Ana tablodaki değerleri al
master_daily = master[
    ["cell_id", "date", "fire_count", "fire_detected"]
].copy()

master_daily["fire_count"] = pd.to_numeric(
    master_daily["fire_count"],
    errors="coerce"
).fillna(0)

master_daily["fire_detected"] = pd.to_numeric(
    master_daily["fire_detected"],
    errors="coerce"
).fillna(0)

# 5. İki tabloyu karşılaştır
comparison = master_daily.merge(
    firms_daily,
    on=["cell_id", "date"],
    how="left"
)

comparison["firms_count"] = (
    comparison["firms_count"].fillna(0)
)

comparison["count_difference"] = (
    comparison["fire_count"] - comparison["firms_count"]
)

comparison["expected_fire_detected"] = (
    comparison["firms_count"] > 0
).astype(int)

# 6. Özet sonuçlar
print("\n" + "=" * 60)
print("FIRMS - MASTER COMPARISON")
print("=" * 60)

print("\nGriddeki ham FIRMS kayıt sayısı:", len(mapped))
print("FIRMS hücre-gün sayısı:", len(firms_daily))
print("Master satır sayısı:", len(master_daily))

print("\nMaster fire_count toplamı:", master_daily["fire_count"].sum())
print("FIRMS günlük sayım toplamı:", firms_daily["firms_count"].sum())

print("\nFire count eşleşmeyen hücre-gün:",
      (comparison["count_difference"] != 0).sum())

print("Fire detected eşleşmeyen hücre-gün:",
      (
          comparison["fire_detected"]
          != comparison["expected_fire_detected"]
      ).sum())

print("\nMaster fire_detected = 1:",
      (master_daily["fire_detected"] == 1).sum())

print("FIRMS kaynaklı pozitif hücre-gün:",
      (firms_daily["firms_count"] > 0).sum())

# 7. Farklı kayıtları göster
mismatches = comparison[
    (comparison["count_difference"] != 0)
    |
    (
        comparison["fire_detected"]
        != comparison["expected_fire_detected"]
    )
].copy()

print("\nİLK 20 UYUŞMAZLIK:")
print(
    mismatches[
        [
            "cell_id",
            "date",
            "fire_count",
            "firms_count",
            "fire_detected",
            "expected_fire_detected",
            "count_difference"
        ]
    ].head(20).to_string(index=False)
)

# 8. Raporu kaydet
output_path = (
    PROJECT_ROOT
    / "data/processed/firms_master_comparison.csv"
)

comparison.to_csv(output_path, index=False)

print("\nKarşılaştırma raporu kaydedildi:")
print(output_path)
