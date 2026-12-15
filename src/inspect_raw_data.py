
from pathlib import Path
import pandas as pd

# Proje ana klasörünü bul
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

print("=" * 80)
print("RAW DATA INSPECTION")
print("=" * 80)

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Raw data klasörü bulunamadı: {DATA_DIR}")

csv_files = sorted(DATA_DIR.rglob("*.csv"))

print(f"\nBulunan CSV dosyası sayısı: {len(csv_files)}")
print(f"Raw data klasörü: {DATA_DIR}")

if not csv_files:
    raise FileNotFoundError("data/raw içerisinde CSV dosyası bulunamadı.")

for file_path in csv_files:

    print("\n" + "=" * 80)
    print(f"DOSYA: {file_path.name}")
    print(f"KLASÖR: {file_path.parent.relative_to(DATA_DIR)}")
    print(f"BOYUT: {file_path.stat().st_size / (1024 * 1024):.2f} MB")
    print("-" * 80)

    df = None

    # Farklı CSV kodlama ve ayraçlarını dene
    for encoding in ["utf-8-sig", "utf-8", "cp1254", "latin1"]:
        try:
            df = pd.read_csv(
                file_path,
                nrows=5,
                encoding=encoding,
                sep=None,
                engine="python"
            )
            break
        except Exception:
            continue

    if df is None:
        print("DOSYA OKUNAMADI!")
        continue

    print("\nSÜTUNLAR:")
    for column in df.columns:
        print(f"- {column}")

    print("\nVERİ TİPLERİ:")
    print(df.dtypes.to_string())

    print("\nİLK 5 SATIR:")
    print(df.head(5).to_string(index=False))

print("\n" + "=" * 80)
print("İNCELEME TAMAMLANDI")
print("=" * 80)

