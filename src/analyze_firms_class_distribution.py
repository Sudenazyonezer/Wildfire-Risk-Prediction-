
import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASTER_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "cleaned_master_table.csv"
)

OUTPUT_FIGURES = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "A3_FIRMS",
    "figures"
)

OUTPUT_TABLES = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "A3_FIRMS",
    "tables"
)

os.makedirs(OUTPUT_FIGURES, exist_ok=True)
os.makedirs(OUTPUT_TABLES, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(MASTER_PATH)

df["date"] = pd.to_datetime(df["date"])

print("=" * 70)
print("POSITIVE / NEGATIVE CELL-DAY DISTRIBUTION")
print("=" * 70)

print(f"Master table rows: {len(df):,}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min().date()} - {df['date'].max().date()}")

# =========================================================
# DATA VALIDATION
# =========================================================

print("\nDATA VALIDATION")

print("Missing fire_detected:", df["fire_detected"].isna().sum())
print("Duplicate cell-date rows:", df.duplicated(["cell_id", "date"]).sum())
print("Unique fire_detected values:", sorted(df["fire_detected"].dropna().unique()))

if df["fire_detected"].isna().any():
    raise ValueError("fire_detected contains missing values.")

if df.duplicated(["cell_id", "date"]).any():
    raise ValueError("Duplicate cell-date records detected.")

if not set(df["fire_detected"].unique()).issubset({0, 1}):
    raise ValueError("fire_detected must contain only 0 and 1.")


# =========================================================
# CLASS DISTRIBUTION
# =========================================================

class_counts = (
    df["fire_detected"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

total = class_counts.sum()

class_distribution = pd.DataFrame({
    "fire_detected": [0, 1],
    "class": ["Negative", "Positive"],
    "cell_day_count": [
        class_counts.loc[0],
        class_counts.loc[1]
    ],
    "percentage": [
        class_counts.loc[0] / total * 100,
        class_counts.loc[1] / total * 100
    ]
})

print("\nCLASS DISTRIBUTION")
print(class_distribution.to_string(index=False))

negative_count = class_counts.loc[0]
positive_count = class_counts.loc[1]

if positive_count > 0:
    imbalance_ratio = negative_count / positive_count
else:
    imbalance_ratio = float("inf")

print(f"\nNegative / Positive ratio: {imbalance_ratio:.2f}:1")


# =========================================================
# SAVE TABLE
# =========================================================

table_path = os.path.join(
    OUTPUT_TABLES,
    "positive_negative_cell_day_distribution.csv"
)

class_distribution.to_csv(table_path, index=False)


# =========================================================
# VISUALIZATION
# =========================================================

plt.figure(figsize=(9, 6))

bars = plt.bar(
    ["Negative (0)", "Positive (1)"],
    class_distribution["cell_day_count"]
)

plt.title("Positive vs Negative Cell-Day Distribution")
plt.xlabel("Fire Detection Class")
plt.ylabel("Number of Cell-Days")
plt.grid(axis="y", alpha=0.3)

for bar, count, percentage in zip(
    bars,
    class_distribution["cell_day_count"],
    class_distribution["percentage"]
):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count:,}\n({percentage:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

figure_path = os.path.join(
    OUTPUT_FIGURES,
    "positive_negative_cell_day_distribution.png"
)

plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.close()


# =========================================================
# FINAL OUTPUT
# =========================================================

print("\nSAVED FILES")
print("Figure:", figure_path)
print("Table:", table_path)

print("\nCLASS IMBALANCE RATIO:", f"{imbalance_ratio:.2f}:1")

print("\nAnalysis completed successfully.")
