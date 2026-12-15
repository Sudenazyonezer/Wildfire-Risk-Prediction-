
import os
import pandas as pd
import numpy as np

# ============================================================
# FINAL DATA QUALITY - SUSPICIOUS VALUE EVALUATION
# Read-only analysis. No data will be modified.
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "cleaned_master_table.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "EDA",
    "Final_Data_Quality",
    "Suspicious_Value_Evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("SUSPICIOUS VALUE EVALUATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["cell_id", "date"]
).reset_index(drop=True)

print("\n1. DATASET OVERVIEW")
print("-" * 70)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Unique cells: {df['cell_id'].nunique()}")
print(f"Date range: {df['date'].min()} - {df['date'].max()}")

# ------------------------------------------------------------
# 2. PHYSICAL CONSISTENCY CHECKS
# ------------------------------------------------------------

print("\n2. PHYSICAL CONSISTENCY CHECKS")
print("-" * 70)

physical_rules = {
    "Maximum temperature below mean temperature":
        df["temp_max"] < df["temp_mean"],

    "Humidity below 0":
        df["humidity_mean"] < 0,

    "Humidity above 100":
        df["humidity_mean"] > 100,

    "Negative precipitation":
        df["precipitation_sum"] < 0,

    "Negative wind speed":
        df["wind_speed_max"] < 0,

    "Negative wind gust":
        df["wind_gusts_max"] < 0,

    "Wind gust below wind speed":
        df["wind_gusts_max"] < df["wind_speed_max"],

    "Negative evapotranspiration":
        df["evapotranspiration_et0"] < 0,

    "Negative surface soil moisture":
        df["soil_moisture_surface"] < 0,

    "Surface soil moisture above 1":
        df["soil_moisture_surface"] > 1,

    "Negative root-zone soil moisture":
        df["soil_moisture_root_zone"] < 0,

    "Root-zone soil moisture above 1":
        df["soil_moisture_root_zone"] > 1,

    "Negative VPD":
        df["vpd_max"] < 0,

    "Dew point above mean temperature":
        df["dew_point_mean"] > df["temp_mean"]
}

physical_summary = []
physical_records = []

for rule_name, mask in physical_rules.items():

    count = int(mask.sum())

    physical_summary.append({
        "check": rule_name,
        "flagged_records": count
    })

    print(f"{rule_name}: {count:,}")

    if count > 0:

        records = df.loc[mask].copy()
        records["quality_check"] = rule_name

        physical_records.append(records)

physical_summary_df = pd.DataFrame(physical_summary)

physical_summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "physical_consistency_summary.csv"
    ),
    index=False
)

if physical_records:

    physical_records_df = pd.concat(
        physical_records,
        ignore_index=True
    )

else:

    physical_records_df = pd.DataFrame(
        columns=list(df.columns) + ["quality_check"]
    )

physical_records_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "physical_consistency_flagged_records.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 3. SUSPICIOUS VALUE RULES
# ------------------------------------------------------------

review_rules = {
    "temp_max": {
        "mask": df["temp_max"] > 45,
        "reason": "Maximum temperature above 45 C"
    },

    "precipitation_sum": {
        "mask": df["precipitation_sum"] > 100,
        "reason": "Daily precipitation above 100 mm"
    },

    "wind_gusts_max": {
        "mask": df["wind_gusts_max"] > 150,
        "reason": "Wind gust above 150 km/h"
    },

    "soil_moisture_root_zone": {
        "mask": df["soil_moisture_root_zone"] < 0,
        "reason": "Negative root-zone soil moisture"
    }
}

# ------------------------------------------------------------
# 4. EVALUATE SUSPICIOUS VALUES
# ------------------------------------------------------------

print("\n3. SUSPICIOUS VALUE SUMMARY")
print("-" * 70)

summary_rows = []
candidate_frames = []

for variable, rule in review_rules.items():

    mask = rule["mask"]

    candidates = df.loc[mask].copy()

    candidates["review_variable"] = variable
    candidates["review_value"] = candidates[variable]
    candidates["review_reason"] = rule["reason"]

    candidate_frames.append(candidates)

    count = len(candidates)

    summary_rows.append({
        "variable": variable,
        "candidate_count": count,
        "candidate_percent": count / len(df) * 100,
        "candidate_min": candidates[variable].min(),
        "candidate_max": candidates[variable].max(),
        "candidate_mean": candidates[variable].mean(),
        "affected_cells": candidates["cell_id"].nunique(),
        "review_reason": rule["reason"]
    })

    print(f"\nVariable: {variable}")
    print(f"Candidates: {count:,}")
    print(f"Affected cells: {candidates['cell_id'].nunique()}")

    if count > 0:

        print(f"Minimum: {candidates[variable].min():.6f}")
        print(f"Maximum: {candidates[variable].max():.6f}")
        print(f"Mean: {candidates[variable].mean():.6f}")

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "suspicious_value_summary.csv"
    ),
    index=False
)

candidates_df = pd.concat(
    candidate_frames,
    ignore_index=True
)

candidates_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "all_suspicious_records.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 5. TEMPORAL NEIGHBORHOOD EVALUATION
# ------------------------------------------------------------

print("\n4. TEMPORAL NEIGHBORHOOD EVALUATION")
print("-" * 70)

# Examine the same cell during the previous and next 3 days.
# This is retrospective quality analysis only.
# These future observations must not be used as model features.

indexed_df = df.set_index(["cell_id", "date"])

context_rows = []

for _, candidate in candidates_df.iterrows():

    cell_id = candidate["cell_id"]
    date = candidate["date"]
    variable = candidate["review_variable"]
    value = candidate["review_value"]

    context = {
        "cell_id": cell_id,
        "province": candidate.get("province", ""),
        "date": date,
        "variable": variable,
        "flagged_value": value,
        "fire_detected": candidate["fire_detected"],
        "review_reason": candidate["review_reason"]
    }

    neighbor_values = []

    for offset in [-3, -2, -1, 1, 2, 3]:

        neighbor_date = date + pd.Timedelta(days=offset)
        key = (cell_id, neighbor_date)

        if offset < 0:
            column_name = f"day_minus_{abs(offset)}"
        else:
            column_name = f"day_plus_{offset}"

        if key in indexed_df.index:

            neighbor_value = indexed_df.at[key, variable]

        else:

            neighbor_value = np.nan

        context[column_name] = neighbor_value

        if pd.notna(neighbor_value):
            neighbor_values.append(neighbor_value)

    if neighbor_values:

        neighbor_mean = np.mean(neighbor_values)
        neighbor_median = np.median(neighbor_values)

        context["neighbor_mean"] = neighbor_mean
        context["neighbor_median"] = neighbor_median
        context["neighbor_min"] = np.min(neighbor_values)
        context["neighbor_max"] = np.max(neighbor_values)

        context["difference_from_neighbor_mean"] = (
            value - neighbor_mean
        )

    else:

        context["neighbor_mean"] = np.nan
        context["neighbor_median"] = np.nan
        context["neighbor_min"] = np.nan
        context["neighbor_max"] = np.nan
        context["difference_from_neighbor_mean"] = np.nan

    context_rows.append(context)

context_df = pd.DataFrame(context_rows)

context_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "suspicious_values_temporal_context.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 6. DISPLAY MOST EXTREME RECORDS
# ------------------------------------------------------------

print("\n5. MOST EXTREME RECORDS")
print("-" * 70)

display_columns = [
    "cell_id",
    "province",
    "date",
    "flagged_value",
    "day_minus_1",
    "day_plus_1",
    "neighbor_mean"
]

for variable in review_rules:

    variable_context = context_df[
        context_df["variable"] == variable
    ].copy()

    ascending = variable == "soil_moisture_root_zone"

    variable_context = variable_context.sort_values(
        "flagged_value",
        ascending=ascending
    )

    print(f"\nVARIABLE: {variable}")
    print("-" * 70)

    print(
        variable_context[display_columns]
        .head(10)
        .to_string(index=False)
    )

# ------------------------------------------------------------
# 7. DETAILED NEGATIVE SOIL MOISTURE REVIEW
# ------------------------------------------------------------

print("\n6. NEGATIVE SOIL MOISTURE DETAILED REVIEW")
print("-" * 70)

negative_soil = df[
    df["soil_moisture_root_zone"] < 0
]

soil_context_frames = []

for _, record in negative_soil.iterrows():

    cell_id = record["cell_id"]
    date = record["date"]

    start_date = date - pd.Timedelta(days=3)
    end_date = date + pd.Timedelta(days=3)

    context = df[
        (df["cell_id"] == cell_id) &
        (df["date"].between(start_date, end_date))
    ].copy()

    context["flagged_date"] = date

    context["is_flagged_record"] = (
        context["date"] == date
    )

    soil_context_frames.append(context)

    columns = [
        "cell_id",
        "date",
        "soil_moisture_surface",
        "soil_moisture_root_zone",
        "soil_temperature",
        "precipitation_sum",
        "is_flagged_record"
    ]

    print(context[columns].to_string(index=False))

if soil_context_frames:

    soil_context_df = pd.concat(
        soil_context_frames,
        ignore_index=True
    )

else:

    soil_context_df = pd.DataFrame(
        columns=list(df.columns) + [
            "flagged_date",
            "is_flagged_record"
        ]
    )

soil_context_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "negative_soil_moisture_detailed_review.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# 8. FINAL SUMMARY
# ------------------------------------------------------------

print("\n7. FINAL EVALUATION SUMMARY")
print("-" * 70)

print(
    f"Total suspicious variable values: "
    f"{len(candidates_df):,}"
)

unique_records = candidates_df[
    ["cell_id", "date"]
].drop_duplicates()

print(
    f"Unique suspicious cell-day records: "
    f"{len(unique_records):,}"
)

print(
    f"Physical consistency flags: "
    f"{physical_summary_df['flagged_records'].sum():,}"
)

print("\nREVIEW NOTES")
print("-" * 70)

print("- Extreme values are not automatically errors.")
print("- Neighboring dates provide context, not proof of validity.")
print("- Negative soil moisture requires separate review.")
print("- Physical consistency flags require interpretation.")
print("- Future dates are used only for retrospective quality review.")
print("- No values were corrected.")
print("- No records were removed.")
print("- Master and temporal split files were not modified.")

print("\n" + "=" * 70)
print("SUSPICIOUS VALUE EVALUATION COMPLETED")
print("=" * 70)

print(f"\nReports saved to:\n{OUTPUT_DIR}")
