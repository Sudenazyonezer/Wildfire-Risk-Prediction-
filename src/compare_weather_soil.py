
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

weather_path = RAW / "weather" / "hucreler_hava_durumu_2023_2025.csv"
soil_path = RAW / "soil" / "soil_2023_2025.csv"

weather = pd.read_csv(weather_path)
soil = pd.read_csv(soil_path)

weather = weather.rename(columns={
    "tarih": "date",
    "hucre_id": "cell_id",
    "yuzey_toprak_nemi": "soil_moisture_surface",
    "kok_bolgesi_nem": "soil_moisture_root_zone",
    "kuruluk_stresi_vpd": "vpd_max",
    "buharlasma_et0": "evapotranspiration_et0"
})

soil = soil.rename(columns={
    "point_id": "cell_id",
    "soil_moisture_root": "soil_moisture_root_zone",
    "vpd": "vpd_max",
    "et0": "evapotranspiration_et0"
})

weather["date"] = pd.to_datetime(weather["date"])
soil["date"] = pd.to_datetime(soil["date"])

merged = weather.merge(
    soil,
    on=["cell_id", "date"],
    how="inner",
    suffixes=("_weather", "_soil"),
    validate="one_to_one"
)

print("=" * 80)
print("WEATHER - SOIL COMPARISON")
print("=" * 80)

print("Weather satırları:", len(weather))
print("Soil satırları:", len(soil))
print("Eşleşen satırlar:", len(merged))

comparisons = [
    ("soil_moisture_surface", "soil_moisture_surface"),
    ("soil_moisture_root_zone", "soil_moisture_root_zone"),
    ("vpd_max", "vpd_max"),
    ("evapotranspiration_et0", "evapotranspiration_et0"),
]

for weather_col, soil_col in comparisons:

    a = merged[f"{weather_col}_weather"]
    b = merged[f"{soil_col}_soil"]

    valid = pd.DataFrame({"weather": a, "soil": b}).dropna()

    if len(valid) == 0:
        print(f"\n{weather_col}: karşılaştırılabilir değer yok.")
        continue

    diff = (valid["weather"] - valid["soil"]).abs()

    print(f"\nDEĞİŞKEN: {weather_col}")
    print("Karşılaştırılan değer:", len(valid))
    print("Farklı değer:", int((diff > 0.000001).sum()))
    print("Maksimum mutlak fark:", diff.max())
    print("Ortalama mutlak fark:", diff.mean())

print("\n" + "=" * 80)
print("COMPARISON COMPLETED")
print("=" * 80)
