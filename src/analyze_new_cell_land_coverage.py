
import geopandas as gpd
import pandas as pd
from pathlib import Path
from shapely.geometry import box, Point

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SHP_PATH = PROJECT_ROOT / "data/boundary/ne_10m_admin_1_states_provinces.shp"

CELL_SUMMARY_PATH = (
    PROJECT_ROOT / "data/processed/firms_outside_grid_cell_summary.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data/processed/new_cells_land_coverage.csv"
)

ORIGIN_LAT = 35.0
ORIGIN_LON = 25.0
STEP = 0.5

# 1. Verileri oku
summary = pd.read_csv(CELL_SUMMARY_PATH)
gdf = gpd.read_file(SHP_PATH)

# 2. Türkiye geometrisi
turkey = gdf[
    (gdf["admin"] == "Turkey") |
    (gdf["adm0_a3"] == "TUR")
].copy()

turkey = turkey.to_crs("EPSG:6933")
turkey_geometry = turkey.geometry.union_all()

# 3. Yeni hücrelerin geometrilerini oluştur
records = []

for _, row in summary.iterrows():

    cell_id = row["cell_id"]

    # cell_id içinden row ve col değerlerini al
    grid_row = int(cell_id.split("_")[0][1:])
    grid_col = int(cell_id.split("_")[1][1:])

    lat_min = ORIGIN_LAT + grid_row * STEP
    lat_max = lat_min + STEP

    lon_min = ORIGIN_LON + grid_col * STEP
    lon_max = lon_min + STEP

    cell_polygon = box(
        lon_min,
        lat_min,
        lon_max,
        lat_max
    )

    cell_gdf = gpd.GeoDataFrame(
        {"cell_id": [cell_id]},
        geometry=[cell_polygon],
        crs="EPSG:4326"
    ).to_crs("EPSG:6933")

    polygon = cell_gdf.geometry.iloc[0]

    intersection = polygon.intersection(turkey_geometry)

    coverage = (
        intersection.area / polygon.area * 100
        if polygon.area > 0 else 0
    )

    center = Point(
        ORIGIN_LON + (grid_col + 0.5) * STEP,
        ORIGIN_LAT + (grid_row + 0.5) * STEP
    )

    center_gdf = gpd.GeoSeries(
        [center],
        crs="EPSG:4326"
    ).to_crs("EPSG:6933")

    center_inside = center_gdf.iloc[0].within(turkey_geometry)

    records.append({
        "cell_id": cell_id,
        "firms_records": row["firms_records"],
        "unique_fire_days": row["unique_fire_days"],
        "turkey_land_coverage_percent": coverage,
        "center_inside_turkey": center_inside
    })

# 4. Sonuçları hazırla
result = pd.DataFrame(records)

result = result.sort_values(
    "firms_records",
    ascending=False
)

# 5. Özet
print("\n===== NEW CELL LAND COVERAGE =====")

print("Yeni hücre sayısı:", len(result))

print(
    "Türkiye ile kesişen hücre:",
    (result["turkey_land_coverage_percent"] > 0).sum()
)

print(
    "Merkezi Türkiye içinde olan hücre:",
    result["center_inside_turkey"].sum()
)

print("\nKARA ALANI KAPSAMA ORANLARI:")
print(
    result["turkey_land_coverage_percent"].describe()
)

print("\nEN YOĞUN 20 HÜCRE:")
print(result.head(20).to_string(index=False))

# 6. Kapsama grupları
print("\nKAPSAMA GRUPLARI:")

groups = pd.cut(
    result["turkey_land_coverage_percent"],
    bins=[-0.001, 0, 10, 25, 50, 75, 100],
    labels=[
        "%0",
        "%0-10",
        "%10-25",
        "%25-50",
        "%50-75",
        "%75-100"
    ]
)

print(groups.value_counts().sort_index())

# 7. Kaydet
result.to_csv(OUTPUT_PATH, index=False)

print("\nRapor kaydedildi:")
print(OUTPUT_PATH)
