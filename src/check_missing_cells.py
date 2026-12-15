
import geopandas as gpd
import pandas as pd
import math
from pathlib import Path
from shapely.geometry import Point

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SHP_PATH = PROJECT_ROOT / "data/boundary/ne_10m_admin_1_states_provinces.shp"
GRID_PATH = PROJECT_ROOT / "data/archive/cells.csv"

ORIGIN_LAT = 35.0
ORIGIN_LON = 25.0
STEP = 0.5

# Türkiye geometrisi
gdf = gpd.read_file(SHP_PATH)

turkey = gdf[
    (gdf["admin"] == "Turkey") |
    (gdf["adm0_a3"] == "TUR")
]

turkey_geometry = turkey.geometry.union_all()

# Mevcut grid
existing = pd.read_csv(GRID_PATH)

existing_ids = set(existing["cell_id"])

# Türkiye sınırlarına göre aday merkezleri oluştur
minx, miny, maxx, maxy = turkey_geometry.bounds

min_row = math.floor((miny - ORIGIN_LAT) / STEP)
max_row = math.floor((maxy - ORIGIN_LAT) / STEP)

min_col = math.floor((minx - ORIGIN_LON) / STEP)
max_col = math.floor((maxx - ORIGIN_LON) / STEP)

expected_ids = set()

for row in range(min_row, max_row + 1):
    for col in range(min_col, max_col + 1):

        lat = ORIGIN_LAT + (row + 0.5) * STEP
        lon = ORIGIN_LON + (col + 0.5) * STEP

        point = Point(lon, lat)

        if turkey_geometry.contains(point):
            cell_id = f"r{row:02d}_c{col:03d}"
            expected_ids.add(cell_id)

# Karşılaştır
missing = expected_ids - existing_ids
extra = existing_ids - expected_ids

print("\n===== GRID COMPLETENESS CHECK =====")
print("Beklenen hücre sayısı:", len(expected_ids))
print("Mevcut hücre sayısı:", len(existing_ids))
print("Eksik hücre:", len(missing))
print("Fazladan hücre:", len(extra))

print("\nEksik hücreler:")
print(sorted(missing))

print("\nFazladan hücreler:")
print(sorted(extra))

