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
df["date"] = pd.to_datetime(df["date"])

print("=" * 60)
print("FIRE LABEL DISTRIBUTION")
print("=" * 60)

# Genel dağılım
print("\n1. GENERAL DISTRIBUTION")

distribution = df["fire_detected"].value_counts().sort_index()

for label, count in distribution.items():
    percentage = count / len(df) * 100
    print(f"Label {label}: {count:,} ({percentage:.2f}%)")

# Yıllara göre dağılım
print("\n2. YEARLY DISTRIBUTION")

df["year"] = df["date"].dt.year

yearly = df.groupby("year").agg(
    total_cell_days=("fire_detected", "size"),
    fire_days=("fire_detected", "sum"),
    total_fire_detections=("fire_count", "sum")
)

yearly["fire_percentage"] = (
    yearly["fire_days"] / yearly["total_cell_days"] * 100
)

print(yearly.to_string())

# Fire count dağılımı
print("\n3. FIRE COUNT STATISTICS")

print(df.loc[df["fire_count"] > 0, "fire_count"].describe())

print("\n" + "=" * 60)
print("ANALYSIS COMPLETED")
print("=" * 60)