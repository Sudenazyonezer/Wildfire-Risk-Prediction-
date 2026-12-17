
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MASTER_PATH = (
    ROOT / "data/processed/final_cleaned"
    / "final_cleaned_master_table.csv"
)

MODEL_DIR = ROOT / "data/processed/model_ready"

OUTPUT_DIR = (
    ROOT / "outputs/EDA/Post_Feature_Engineering"
    / "Data_Validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 7, 14, 30]

TARGET = "fire_detected"

METADATA = [
    "cell_id",
    "date",
    "latitude",
    "longitude",
    "province",
    "block_id"
]

KEYS = ["cell_id", "date"]

DYNAMIC = [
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
    "soil_temperature",
    "vpd_max"
]

FORBIDDEN = set(
    METADATA + DYNAMIC
    + [TARGET, "fire_count", "frp_max"]
)

SPLITS = {
    "train": {
        "start": "2019-03-01",
        "end": "2023-12-31",
        "rows": 574275,
        "positive": 59388
    },
    "validation": {
        "start": "2024-01-31",
        "end": "2024-12-31",
        "rows": 109200,
        "positive": 14773
    },
    "test": {
        "start": "2025-01-31",
        "end": "2025-12-31",
        "rows": 108875,
        "positive": 12067
    }
}

checks = []
summaries = []
feature_records = []
reference_features = {}


# ============================================================
# CHECK LOGGER
# ============================================================

def check(horizon, split, name, condition, detail=""):

    passed = bool(condition)
    status = "PASS" if passed else "FAIL"

    checks.append({
        "horizon": horizon,
        "split": split,
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {name}: {detail}")

    return passed


# ============================================================
# LOAD MASTER DATASET
# ============================================================

def load_master():

    print("\nLoading final cleaned master dataset...")

    master = pd.read_csv(
        MASTER_PATH,
        usecols=METADATA + [TARGET],
        parse_dates=["date"]
    )

    if len(master) != 831025:
        raise ValueError("Unexpected master row count")

    if master[KEYS].isna().any().any():
        raise ValueError("Missing master keys")

    if master.duplicated(KEYS).any():
        raise ValueError("Duplicate master keys")

    if not master[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid master target")

    if master["cell_id"].nunique() != 325:
        raise ValueError("Invalid master cell count")

    master = master.set_index(KEYS).sort_index()

    print(f"Master rows: {len(master):,}")
    print("Master dataset loaded successfully.")

    return master


# ============================================================
# VALIDATE INDIVIDUAL PARQUET FILE
# ============================================================

def validate_file(master, horizon, split):

    config = SPLITS[split]

    path = (
        MODEL_DIR / f"horizon_{horizon}d"
        / f"{split}.parquet"
    )

    print("\n" + "=" * 70)
    print(f"HORIZON: {horizon} DAYS | SPLIT: {split.upper()}")
    print("=" * 70)

    if not check(
        horizon, split, "File exists",
        path.is_file(), path.name
    ):
        return

    parquet = pq.ParquetFile(path)

    columns = parquet.schema_arrow.names

    feature_columns = [
        col for col in columns
        if col not in METADATA + [TARGET]
    ]

    check(
        horizon, split, "Column count",
        len(columns) == 187, len(columns)
    )

    check(
        horizon, split, "Unique column names",
        len(columns) == len(set(columns))
    )

    check(
        horizon, split, "Required columns",
        set(METADATA + [TARGET]).issubset(columns)
    )

    check(
        horizon, split, "Feature count",
        len(feature_columns) == 180,
        len(feature_columns)
    )

    leakage_columns = sorted(
        set(feature_columns) & FORBIDDEN
    )

    check(
        horizon, split, "Forbidden features",
        not leakage_columns,
        leakage_columns
    )

    check(
        horizon, split, "Parquet row count",
        parquet.metadata.num_rows == config["rows"],
        parquet.metadata.num_rows
    )

    if horizon not in reference_features:
        reference_features[horizon] = feature_columns

    check(
        horizon, split, "Feature schema consistency",
        feature_columns == reference_features[horizon]
    )

    codecs = {
        parquet.metadata.row_group(i).column(j).compression
        for i in range(parquet.metadata.num_row_groups)
        for j in range(parquet.metadata.num_columns)
    }

    check(
        horizon, split, "Compression",
        codecs == {"ZSTD"},
        sorted(codecs)
    )

    # --------------------------------------------------------
    # METADATA AND TARGET
    # --------------------------------------------------------

    df = pd.read_parquet(
        path,
        columns=METADATA + [TARGET]
    )

    df["date"] = pd.to_datetime(df["date"])

    missing_keys = int(
        df[KEYS].isna().sum().sum()
    )

    duplicate_keys = int(
        df.duplicated(KEYS).sum()
    )

    check(
        horizon, split, "Missing keys",
        missing_keys == 0, missing_keys
    )

    check(
        horizon, split, "Duplicate keys",
        duplicate_keys == 0, duplicate_keys
    )

    start = pd.Timestamp(config["start"])
    end = pd.Timestamp(config["end"])

    check(
        horizon, split, "Start date",
        df["date"].min() == start,
        df["date"].min()
    )

    check(
        horizon, split, "End date",
        df["date"].max() == end,
        df["date"].max()
    )

    cells = df["cell_id"].nunique()

    check(
        horizon, split, "Grid cell count",
        cells == 325, cells
    )

    daily_counts = (
        df.groupby("date")["cell_id"].nunique()
    )

    expected_dates = pd.date_range(
        start, end, freq="D"
    )

    check(
        horizon, split, "Complete daily coverage",
        daily_counts.index.equals(expected_dates)
        and daily_counts.eq(325).all()
    )

    check(
        horizon, split, "Binary target",
        df[TARGET].isin([0, 1]).all()
    )

    positive = int(df[TARGET].eq(1).sum())
    negative = int(df[TARGET].eq(0).sum())

    check(
        horizon, split, "Positive target count",
        positive == config["positive"],
        positive
    )

    actual_keys = pd.MultiIndex.from_frame(
        df[KEYS]
    )

    master_dates = master.index.get_level_values("date")

    expected_keys = master.index[
        (master_dates >= start)
        & (master_dates <= end)
    ]

    keys_match = (
        actual_keys.is_unique
        and len(actual_keys) == len(expected_keys)
        and actual_keys.sort_values().equals(
            expected_keys.sort_values()
        )
    )

    check(
        horizon, split, "Exact master key alignment",
        keys_match
    )

    expected = master.reindex(actual_keys)

    target_mismatch = int(
        (
            df[TARGET].to_numpy()
            != expected[TARGET].to_numpy()
        ).sum()
    )

    check(
        horizon, split, "Target alignment",
        target_mismatch == 0,
        target_mismatch
    )

    for column in METADATA:

        if column in KEYS:
            continue

        actual_values = df[column].to_numpy()
        expected_values = expected[column].to_numpy()

        if column in ["latitude", "longitude"]:

            matches = np.isclose(
                actual_values.astype(float),
                expected_values.astype(float),
                rtol=0,
                atol=1e-6
            )

        else:

            matches = (
                pd.Series(actual_values)
                .eq(pd.Series(expected_values))
                .fillna(False)
                .to_numpy()
            )

        mismatches = int((~matches).sum())

        check(
            horizon, split,
            f"Metadata alignment: {column}",
            mismatches == 0,
            mismatches
        )

    # --------------------------------------------------------
    # FEATURE VALIDATION IN MEMORY-EFFICIENT BATCHES
    # --------------------------------------------------------

    missing_counts = dict.fromkeys(feature_columns, 0)
    infinite_counts = dict.fromkeys(feature_columns, 0)

    non_numeric = set()
    scanned_rows = 0

    for batch in parquet.iter_batches(
        batch_size=25000,
        columns=feature_columns
    ):

        batch_df = batch.to_pandas()
        scanned_rows += len(batch_df)

        for column in feature_columns:

            series = batch_df[column]

            missing_counts[column] += int(
                series.isna().sum()
            )

            if not pd.api.types.is_numeric_dtype(series):

                non_numeric.add(column)
                continue

            values = series.to_numpy(
                dtype="float64",
                na_value=np.nan
            )

            infinite_counts[column] += int(
                np.isinf(values).sum()
            )

        del batch_df

    total_missing = sum(missing_counts.values())
    total_infinite = sum(infinite_counts.values())

    check(
        horizon, split, "Scanned row count",
        scanned_rows == config["rows"],
        scanned_rows
    )

    check(
        horizon, split, "Numeric feature types",
        not non_numeric,
        sorted(non_numeric)
    )

    check(
        horizon, split, "Missing feature values",
        total_missing == 0,
        total_missing
    )

    check(
        horizon, split, "Infinite feature values",
        total_infinite == 0,
        total_infinite
    )

    for column in feature_columns:

        feature_records.append({
            "horizon": horizon,
            "split": split,
            "feature": column,
            "dtype": str(
                parquet.schema_arrow.field(column).type
            ),
            "missing_count": missing_counts[column],
            "infinite_count": infinite_counts[column],
            "numeric": column not in non_numeric
        })

    # --------------------------------------------------------
    # TEMPORAL BOUNDARY
    # --------------------------------------------------------

    first_origin = start - pd.Timedelta(days=horizon)

    if split == "train":

        earliest_history = (
            first_origin - pd.Timedelta(days=29)
        )

        check(
            horizon, split,
            "Historical data availability",
            earliest_history >= master_dates.min(),
            earliest_history.date()
        )

    else:

        previous_split = (
            "train" if split == "validation"
            else "validation"
        )

        previous_end = pd.Timestamp(
            SPLITS[previous_split]["end"]
        )

        check(
            horizon, split,
            "Strict forecast boundary",
            first_origin > previous_end,
            f"{first_origin.date()} > {previous_end.date()}"
        )

    summaries.append({
        "horizon": horizon,
        "split": split,
        "rows": len(df),
        "columns": len(columns),
        "features": len(feature_columns),
        "grid_cells": cells,
        "start_date": df["date"].min(),
        "end_date": df["date"].max(),
        "first_forecast_origin": first_origin,
        "positive": positive,
        "negative": negative,
        "positive_rate_pct": positive / len(df) * 100,
        "missing_values": total_missing,
        "infinite_values": total_infinite,
        "duplicate_keys": duplicate_keys,
        "target_mismatches": target_mismatch,
        "exact_master_keys": keys_match,
        "size_mib": path.stat().st_size / 1024**2
    })

    del df, expected, actual_keys, expected_keys, parquet

    gc.collect()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("POST-FE INDEPENDENT DATA VALIDATION")
    print("=" * 70)

    master = load_master()

    files = list(MODEL_DIR.rglob("*.parquet"))

    check(
        "all", "all", "Total Parquet files",
        len(files) == 15, len(files)
    )

    for horizon in HORIZONS:

        for split in SPLITS:

            try:

                validate_file(master, horizon, split)

            except Exception as exc:

                check(
                    horizon, split,
                    "File validation completed",
                    False,
                    repr(exc)
                )

    checks_df = pd.DataFrame(checks)
    summary_df = pd.DataFrame(summaries)
    features_df = pd.DataFrame(feature_records)

    checks_df.to_csv(
        OUTPUT_DIR / "validation_checks.csv",
        index=False
    )

    summary_df.to_csv(
        OUTPUT_DIR / "dataset_validation_summary.csv",
        index=False
    )

    features_df.to_csv(
        OUTPUT_DIR / "feature_validation_summary.csv",
        index=False
    )

    failed = checks_df[
        checks_df["status"] == "FAIL"
    ]

    failed.to_csv(
        OUTPUT_DIR / "failed_checks.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Files validated: {len(summary_df)}/15")
    print(f"Total checks: {len(checks_df)}")
    print(f"Passed: {(checks_df['status'] == 'PASS').sum()}")
    print(f"Failed: {len(failed)}")

    if failed.empty and len(summary_df) == 15:

        print("\nALL STRUCTURAL VALIDATION CHECKS PASSED")

    else:

        print("\nVALIDATION FAILED")
        print(failed.to_string(index=False))

    print(f"\nReports saved to:\n{OUTPUT_DIR}")

    if not failed.empty or len(summary_df) != 15:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
