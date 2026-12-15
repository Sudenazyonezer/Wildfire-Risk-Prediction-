
from pathlib import Path
import pandas as pd
import numpy as np
import re

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
WEATHER_DIR = RAW / "weather"
SOIL_DIR = RAW / "soil"
FIRMS_DIR = RAW / "firms"

OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

START_DATE = "2019-01-01"
END_DATE = "2025-12-31"

ORIGIN_LAT = 35.0
ORIGIN_LON = 25.0
GRID_SIZE = 0.5

KEYS = ["cell_id", "date"]

# Eski / eksik weather_part1.csv bilerek listeye eklenmedi.
WEATHER_FILES = [
    "weather_2019.csv",
    "weather_2020_2021.csv",
    "weather_2022.csv",
    "hucreler_hava_durumu_2023_2025.csv"
]

SOIL_FILES = [
    "soil_2019.csv",
    "soil_2020.csv",
    "soil_2021.csv",
    "soil_2022.csv",
    "soil_2023_2025.csv"
]

FIRMS_FILE = "firms_raw_2019_2026-12-11.csv"


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def read_csv_safely(path):
    encodings = ["utf-8-sig", "utf-8", "cp1254", "latin1"]

    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Dosya okunamadı: {path}")


def require_columns(df, columns, filename):
    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} dosyasında eksik sütunlar: {missing}"
        )


def normalize_keys(df, filename):
    df = df.copy()

    df["cell_id"] = df["cell_id"].astype("string").str.strip()
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    ).dt.normalize()

    if df["cell_id"].isna().any():
        raise ValueError(f"{filename}: Boş cell_id bulundu.")

    if df["date"].isna().any():
        raise ValueError(f"{filename}: Geçersiz tarih bulundu.")

    df = df[
        (df["date"] >= START_DATE) &
        (df["date"] <= END_DATE)
    ].copy()

    return df


def check_duplicate_keys(df, filename):
    duplicates = df.duplicated(KEYS, keep=False)

    if duplicates.any():
        print(f"\nHATA: {filename} içinde mükerrer anahtarlar var.")
        print(df.loc[duplicates, KEYS].head(10))
        raise ValueError("Mükerrer cell_id + date kayıtları bulundu.")


def expected_cell_center(cell_id):
    match = re.fullmatch(r"r(\d+)_c(\d+)", str(cell_id))

    if not match:
        raise ValueError(f"Geçersiz cell_id formatı: {cell_id}")

    row = int(match.group(1))
    col = int(match.group(2))

    lat = ORIGIN_LAT + row * GRID_SIZE + GRID_SIZE / 2
    lon = ORIGIN_LON + col * GRID_SIZE + GRID_SIZE / 2

    return lat, lon


# ============================================================
# 3. WEATHER DATA
# ============================================================

print("\n" + "=" * 65)
print("WEATHER DATA")
print("=" * 65)

weather_frames = []

turkish_columns = {
    "tarih": "date",
    "sicaklik_maks": "temp_max",
    "sicaklik_ort": "temp_mean",
    "bagil_nem_ort": "humidity_mean",
    "ciy_noktasi_ort": "dew_point_mean",
    "yagis_toplam": "precipitation_sum",
    "ruzgar_hizi_maks": "wind_speed_max",
    "ruzgar_hamlesi_maks": "wind_gusts_max",
    "buharlasma_et0": "evapotranspiration_et0",
    "yuzey_toprak_nemi": "soil_moisture_surface",
    "kok_bolgesi_nem": "soil_moisture_root_zone",
    "kuruluk_stresi_vpd": "vpd_max",
    "hucre_id": "cell_id",
    "enlem": "latitude",
    "boylam": "longitude",
    "il": "province",
    "blok_id": "block_id"
}

weather_required = [
    "date",
    "temp_max",
    "temp_mean",
    "humidity_mean",
    "dew_point_mean",
    "precipitation_sum",
    "wind_speed_max",
    "wind_gusts_max",
    "evapotranspiration_et0",
    "soil_moisture_surface",
    "soil_moisture_root_zone",
    "vpd_max",
    "cell_id",
    "latitude",
    "longitude",
    "province",
    "block_id"
]

for filename in WEATHER_FILES:

    path = WEATHER_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Weather dosyası bulunamadı: {path}")

    df = read_csv_safely(path)

    df = df.rename(columns=turkish_columns)

    require_columns(df, weather_required, filename)

    df = df[weather_required].copy()
    df = normalize_keys(df, filename)

    check_duplicate_keys(df, filename)

    weather_frames.append(df)

    print(
        f"{filename}: {len(df):,} satır | "
        f"{df['cell_id'].nunique()} hücre"
    )

weather = pd.concat(weather_frames, ignore_index=True)

check_duplicate_keys(weather, "Birleştirilmiş Weather")

weather = weather.sort_values(KEYS).reset_index(drop=True)

print("\nToplam Weather satırı:", f"{len(weather):,}")
print("Weather hücre sayısı:", weather["cell_id"].nunique())

# ============================================================
# 4. GRID COORDINATE VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("GRID VALIDATION")
print("=" * 65)

cell_info = weather[
    ["cell_id", "latitude", "longitude", "province", "block_id"]
].drop_duplicates()

if cell_info["cell_id"].duplicated().any():
    raise ValueError(
        "Aynı cell_id için farklı koordinat/il/blok bilgisi bulundu."
    )

for row in cell_info.itertuples(index=False):

    expected_lat, expected_lon = expected_cell_center(row.cell_id)

    if not np.isclose(row.latitude, expected_lat, atol=1e-5):
        raise ValueError(
            f"{row.cell_id}: latitude uyuşmazlığı. "
            f"Beklenen={expected_lat}, Gelen={row.latitude}"
        )

    if not np.isclose(row.longitude, expected_lon, atol=1e-5):
        raise ValueError(
            f"{row.cell_id}: longitude uyuşmazlığı. "
            f"Beklenen={expected_lon}, Gelen={row.longitude}"
        )

valid_cells = set(weather["cell_id"].unique())

print("Grid hücre sayısı:", len(valid_cells))
print("Koordinat kontrolü başarılı.")


# ============================================================
# 5. SOIL DATA
# ============================================================

print("\n" + "=" * 65)
print("SOIL DATA")
print("=" * 65)

soil_frames = []

for filename in SOIL_FILES:

    path = SOIL_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Soil dosyası bulunamadı: {path}")

    df = read_csv_safely(path)

    if "point_id" in df.columns:
        df = df.rename(columns={"point_id": "cell_id"})

    soil_required = [
        "cell_id",
        "date",
        "soil_temperature",
        "elevation"
    ]

    require_columns(df, soil_required, filename)

    df = df[soil_required].copy()
    df = normalize_keys(df, filename)

    check_duplicate_keys(df, filename)

    soil_frames.append(df)

    print(
        f"{filename}: {len(df):,} satır | "
        f"{df['cell_id'].nunique()} hücre"
    )

soil = pd.concat(soil_frames, ignore_index=True)

check_duplicate_keys(soil, "Birleştirilmiş Soil")

soil = soil.sort_values(KEYS).reset_index(drop=True)

print("\nToplam Soil satırı:", f"{len(soil):,}")


# ============================================================
# 6. WEATHER + SOIL MERGE
# ============================================================

print("\n" + "=" * 65)
print("WEATHER + SOIL MERGE")
print("=" * 65)

weather_keys = set(map(tuple, weather[KEYS].itertuples(index=False, name=None)))
soil_keys = set(map(tuple, soil[KEYS].itertuples(index=False, name=None)))

weather_only = weather_keys - soil_keys
soil_only = soil_keys - weather_keys

print("Weather içinde olup Soil'da olmayan:", len(weather_only))
print("Soil içinde olup Weather'da olmayan:", len(soil_only))

if weather_only or soil_only:
    raise ValueError(
        "Weather ve Soil anahtarları birebir eşleşmiyor. "
        "Birleştirme durduruldu."
    )

master = weather.merge(
    soil,
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

if not (master["_merge"] == "both").all():
    raise ValueError("Weather + Soil birleştirmesinde eşleşmeyen kayıt var.")

master = master.drop(columns=["_merge"])

print("Weather + Soil satır sayısı:", f"{len(master):,}")


# ============================================================
# 7. FIRMS DATA
# ============================================================

print("\n" + "=" * 65)
print("NASA FIRMS DATA")
print("=" * 65)

firms_path = FIRMS_DIR / FIRMS_FILE

if not firms_path.exists():
    raise FileNotFoundError(f"FIRMS dosyası bulunamadı: {firms_path}")

firms = read_csv_safely(firms_path)

firms_required = [
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "type",
    "frp",
    "source"
]

require_columns(firms, firms_required, FIRMS_FILE)

firms["date"] = pd.to_datetime(
    firms["acq_date"], errors="coerce"
).dt.normalize()

if firms["date"].isna().any():
    raise ValueError("FIRMS içinde geçersiz acquisition date bulundu.")

firms = firms[
    (firms["date"] >= START_DATE) &
    (firms["date"] <= END_DATE)
].copy()

firms["latitude"] = pd.to_numeric(
    firms["latitude"], errors="coerce"
)

firms["longitude"] = pd.to_numeric(
    firms["longitude"], errors="coerce"
)

firms["frp"] = pd.to_numeric(
    firms["frp"], errors="coerce"
)

if firms[["latitude", "longitude"]].isna().any().any():
    raise ValueError("FIRMS koordinatlarında geçersiz değer bulundu.")

print("2019-2025 FIRMS kayıtları:", f"{len(firms):,}")

# Kaynak kategorilerini incelemek için ayrı raporlar.
for column in ["source", "satellite", "instrument", "confidence", "type"]:

    counts = (
        firms[column]
        .fillna("MISSING")
        .astype(str)
        .value_counts(dropna=False)
        .rename_axis(column)
        .reset_index(name="record_count")
    )

    counts.to_csv(
        OUT / f"firms_{column}_counts.csv",
        index=False,
        encoding="utf-8-sig"
    )

# type veya confidence üzerinden henüz filtreleme yapmıyoruz.

# ============================================================
# 8. FIRMS GRID MAPPING
# ============================================================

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

outside_grid_count = int((~firms["inside_grid"]).sum())

print("Grid içinde kalan FIRMS kayıtları:",
      int(firms["inside_grid"].sum()))

print("Grid dışında kalan FIRMS kayıtları:",
      outside_grid_count)

firms_inside = firms[firms["inside_grid"]].copy()

# Bir hücrede bir günde kaç tespit olduğunu hesapla.
fire_daily = (
    firms_inside
    .groupby(KEYS)
    .agg(
        fire_count=("latitude", "size"),
        frp_max=("frp", "max")
    )
    .reset_index()
)

fire_daily["fire_detected"] = 1

check_duplicate_keys(fire_daily, "FIRMS günlük agregasyon")


# ============================================================
# 9. ADD FIRMS TO MASTER TABLE
# ============================================================

master = master.merge(
    fire_daily,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

# FIRMS'te eşleşen tespit bulunmayan hücre-günler:
# fire_detected ve fire_count sıfır olur.
master["fire_detected"] = (
    master["fire_detected"].fillna(0).astype("int8")
)

master["fire_count"] = (
    master["fire_count"].fillna(0).astype("int32")
)

# frp_max boş kalır: bu hücre-günde FIRMS tespiti yok.
# FRP değerini sıfırla doldurmuyoruz.

master = master.sort_values(KEYS).reset_index(drop=True)


# ============================================================
# 10. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("FINAL VALIDATION")
print("=" * 65)

check_duplicate_keys(master, "FINAL MASTER")

print("Ana tablo satır sayısı:", f"{len(master):,}")
print("Hücre sayısı:", master["cell_id"].nunique())
print("Başlangıç tarihi:", master["date"].min().date())
print("Bitiş tarihi:", master["date"].max().date())

print("\nYangın tespit edilen hücre-gün:", 
      int(master["fire_detected"].sum()))

print("Toplam FIRMS tespiti (eşleşen):",
      int(master["fire_count"].sum()))

print("Yangın tespiti olmayan hücre-gün:",
      int((master["fire_detected"] == 0).sum()))


# ============================================================
# 11. MISSING DATA REPORT
# ============================================================

missing_report = pd.DataFrame({
    "column": master.columns,
    "missing_count": master.isna().sum().values,
    "missing_percent": (
        master.isna().mean().values * 100
    )
})

missing_report = missing_report.sort_values(
    "missing_percent",
    ascending=False
)

missing_report.to_csv(
    OUT / "missing_values_report.csv",
    index=False,
    encoding="utf-8-sig"
)

# Hücre ve yıl bazında eksiklik analizi.
yearly_missing = (
    master.assign(year=master["date"].dt.year)
    .groupby("year")[weather_required + ["soil_temperature", "elevation"]]
    .apply(lambda x: x.isna().sum())
)

yearly_missing.to_csv(
    OUT / "yearly_missing_values_report.csv",
    encoding="utf-8-sig"
)

# Hücre bazında eksiklik analizi.
cell_missing = (
    master.groupby("cell_id")[
        weather_required + ["soil_temperature", "elevation"]
    ]
    .apply(lambda x: x.isna().sum())
)

cell_missing.to_csv(
    OUT / "cell_missing_values_report.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 12. SAVE OUTPUTS
# ============================================================

master["date"] = master["date"].dt.strftime("%Y-%m-%d")

master.to_csv(
    OUT / "cleaned_master_table.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    OUT / "quality_report.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("WILDFIRE RISK PROJECT - QUALITY REPORT\n")
    report.write("=" * 60 + "\n\n")

    report.write(f"Rows: {len(master):,}\n")
    report.write(f"Columns: {len(master.columns)}\n")
    report.write(f"Cells: {master['cell_id'].nunique()}\n")
    report.write(f"Start date: {START_DATE}\n")
    report.write(f"End date: {END_DATE}\n\n")

    report.write(
        f"Fire-positive cell-days: "
        f"{int(master['fire_detected'].sum()):,}\n"
    )

    report.write(
        f"Fire-negative cell-days: "
        f"{int((master['fire_detected'] == 0).sum()):,}\n"
    )

    report.write(
        f"Matched FIRMS detections: "
        f"{int(master['fire_count'].sum()):,}\n"
    )

    report.write(
        f"FIRMS records outside grid: "
        f"{outside_grid_count:,}\n\n"
    )

    report.write("Missing values:\n")

    for row in missing_report.itertuples(index=False):
        report.write(
            f"{row.column}: {row.missing_count:,} "
            f"({row.missing_percent:.4f}%)\n"
        )

    report.write("\nSOURCE SELECTION:\n")
    report.write("Weather variables: Open-Meteo\n")
    report.write("Soil temperature and elevation: Soil\n")
    report.write("Fire detections: NASA FIRMS\n")
    report.write("No weather/soil missing values were imputed.\n")
    report.write("No FIRMS confidence/type filtering was applied.\n")
    report.write(
        "FIRMS absence means no FIRMS detection, "
        "not proof of no fire.\n"
    )

print("\n" + "=" * 65)
print("PROCESS COMPLETED")
print("=" * 65)

print("Ana tablo:", OUT / "cleaned_master_table.csv")
print("Eksik veri raporu:", OUT / "missing_values_report.csv")
print("Yıllık eksik veri raporu:",
      OUT / "yearly_missing_values_report.csv")
print("Hücre bazlı eksik veri raporu:",
      OUT / "cell_missing_values_report.csv")
print("Kalite raporu:", OUT / "quality_report.txt")
