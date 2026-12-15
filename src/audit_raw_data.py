
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

def read_csv(path):
    for encoding in ["utf-8-sig", "utf-8", "cp1254", "latin1"]:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except Exception:
            continue
    raise ValueError(f"Dosya okunamadı: {path.name}")

def find_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None

print("=" * 90)
print("RAW DATA - FULL AUDIT")
print("=" * 90)

weather_files = sorted((RAW_DIR / "weather").glob("*.csv"))
soil_files = sorted((RAW_DIR / "soil").glob("*.csv"))
firms_files = sorted((RAW_DIR / "firms").glob("*.csv"))

all_data = {}

def audit_group(group_name, files):
    print(f"\n\n{'#' * 90}")
    print(f"{group_name.upper()} FILES")
    print(f"{'#' * 90}")

    for path in files:
        df = read_csv(path)
        all_data[path.name] = df

        date_col = find_column(df, ["date", "tarih", "acq_date"])
        cell_col = find_column(df, ["cell_id", "hucre_id", "point_id"])

        print(f"\nDOSYA: {path.name}")
        print(f"Satır sayısı: {len(df):,}")
        print(f"Sütun sayısı: {len(df.columns)}")

        if date_col:
            dates = pd.to_datetime(df[date_col], errors="coerce")
            print(f"İlk tarih: {dates.min()}")
            print(f"Son tarih: {dates.max()}")
            print(f"Geçersiz tarih: {dates.isna().sum():,}")

        if cell_col:
            print(f"Farklı hücre sayısı: {df[cell_col].nunique():,}")

        if group_name == "weather":
            key_cols = [cell_col, date_col]
        elif group_name == "soil":
            key_cols = [cell_col, date_col]
        else:
            key_cols = [
                "latitude", "longitude", "acq_date",
                "acq_time", "satellite", "instrument"
            ]

        if all(key_cols) and all(c in df.columns for c in key_cols):
            duplicate_count = df.duplicated(
                subset=key_cols, keep=False
            ).sum()
            print(f"Tekrarlı anahtar satır sayısı: {duplicate_count:,}")

        print(f"Sütunlar: {list(df.columns)}")


audit_group("weather", weather_files)
audit_group("soil", soil_files)
audit_group("firms", firms_files)

# FIRMS dosyaları arası karşılaştırma
print("\n\n" + "=" * 90)
print("FIRMS CROSS-FILE COMPARISON")
print("=" * 90)

if len(firms_files) >= 2:
    firms_a = read_csv(firms_files[0])
    firms_b = read_csv(firms_files[1])

    event_keys = [
        "latitude", "longitude", "acq_date",
        "acq_time", "satellite", "instrument"
    ]

    common_columns = [
        c for c in firms_a.columns if c in firms_b.columns
    ]

    print(f"\nDosya A: {firms_files[0].name}")
    print(f"Dosya B: {firms_files[1].name}")

    dates_a = pd.to_datetime(firms_a["acq_date"], errors="coerce")
    dates_b = pd.to_datetime(firms_b["acq_date"], errors="coerce")

    start_overlap = max(dates_a.min(), dates_b.min())
    end_overlap = min(dates_a.max(), dates_b.max())

    print(f"Ortak tarih aralığı: {start_overlap} - {end_overlap}")

    keys_a = set(map(tuple, firms_a[event_keys].drop_duplicates().values))
    keys_b = set(map(tuple, firms_b[event_keys].drop_duplicates().values))

    print(f"A dosyasındaki benzersiz tespit anahtarı: {len(keys_a):,}")
    print(f"B dosyasındaki benzersiz tespit anahtarı: {len(keys_b):,}")
    print(f"Ortak tespit anahtarı sayısı: {len(keys_a & keys_b):,}")

    exact_a = firms_a[common_columns].drop_duplicates()
    exact_b = firms_b[common_columns].drop_duplicates()

    exact_keys_a = set(map(tuple, exact_a.astype(str).values))
    exact_keys_b = set(map(tuple, exact_b.astype(str).values))

    print(f"Birebir aynı satır sayısı: {len(exact_keys_a & exact_keys_b):,}")

print("\n" + "=" * 90)
print("AUDIT COMPLETED")
print("=" * 90)
