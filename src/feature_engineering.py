from pathlib import Path

import pandas as pd
import numpy as np
import hashlib
import gc
import time
import shutil
import pyarrow.parquet as pq

# PATH CONFIGURATION

ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "final_cleaned"
    / "final_cleaned_master_table.csv"
)

OUTPUT_DIR = (
    ROOT_DIR / "data" / "processed" / "model_ready"
)

REPORT_DIR = (
    ROOT_DIR / "outputs" / "Feature_Engineering"
)


# FEATURE CONFIGURATION

HORIZONS = [1, 3, 7, 14, 30]

WINDOWS = [3, 7, 14, 30]

TARGET = "fire_detected"

ROLLING_CONFIG = {
    "temp_max": ["mean", "min", "max", "std"],
    "temp_mean": ["mean", "min", "max", "std"],
    "humidity_mean": ["mean", "min", "max", "std"],
    "dew_point_mean": ["mean"],
    "precipitation_sum": ["min", "max", "sum"],
    "wind_speed_max": ["mean", "min", "max", "std"],
    "wind_gusts_max": ["mean", "min", "max"],
    "evapotranspiration_et0": ["mean", "sum"],
    "soil_moisture_surface": ["mean", "min", "max", "std"],
    "soil_moisture_root_zone": ["mean", "min", "max", "std"],
    "soil_temperature": ["mean", "min", "max"],
    "vpd_max": ["mean", "min", "max", "std"],
}

DYNAMIC_FEATURES = list(ROLLING_CONFIG.keys())

STATIC_FEATURES = ["elevation"]

METADATA_COLUMNS = [
    "cell_id",
    "date",
    "latitude",
    "longitude",
    "province",
    "block_id",
]

EXCLUDED_COLUMNS = [
    "fire_count",
    "frp_max",
]

CALENDAR_FEATURES = [
    "month",
    "day_of_year",
    "season",
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos"
]

SPLIT_CONFIG = {
    "train": {
        "start": "2019-03-01",
        "end": "2023-12-31",
        "expected_rows": 574275
    },

    "validation": {
        "start": "2024-01-31",
        "end": "2024-12-31",
        "expected_rows": 109200
    },

    "test": {
        "start": "2025-01-31",
        "end": "2025-12-31",
        "expected_rows": 108875
    }
}

EXPECTED_CELL_COUNT = 325

EXPECTED_TOTAL_ROWS = 792350

def load_data():

    print("Loading master dataset...")

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["date"]
    )

    df = df.sort_values(
        ["cell_id", "date"]
    ).reset_index(drop=True)

    print(f"Dataset shape: {df.shape}")
    print(f"Grid cells: {df['cell_id'].nunique()}")
    print(f"Date range: {df['date'].min()} - {df['date'].max()}")

    return df

def validate_data(df):

    print("\nValidating master dataset...")

    required_columns = (
        METADATA_COLUMNS
        + DYNAMIC_FEATURES
        + STATIC_FEATURES
        + [TARGET]
    )

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[["cell_id", "date"]].isna().any().any():
        raise ValueError("Missing cell_id or date!")

    if df.duplicated(["cell_id", "date"]).any():
        raise ValueError("Duplicate cell_id/date records!")

    if df["cell_id"].nunique() != 325:
        raise ValueError("Unexpected grid cell count!")

    if len(df) != 831025:
        raise ValueError("Unexpected master row count!")

    if (
        df["date"].min() != pd.Timestamp("2019-01-01")
        or df["date"].max() != pd.Timestamp("2025-12-31")
    ):
        raise ValueError("Unexpected master date range!")

    numeric_columns = DYNAMIC_FEATURES + STATIC_FEATURES

    if df[numeric_columns].isna().any().any():
        raise ValueError("Missing input feature values!")

    if not np.isfinite(
        df[numeric_columns].to_numpy()
    ).all():
        raise ValueError("Infinite input feature values!")

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid target values!")

    date_diffs = df.groupby("cell_id")["date"].diff().dropna()

    if not date_diffs.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Missing or unordered daily records!")

    cell_sizes = df.groupby("cell_id").size()

    if not cell_sizes.eq(2557).all():
        raise ValueError("Incomplete grid cell history!")

    print("[PASS] Required columns")
    print("[PASS] Unique cell/date keys")
    print("[PASS] Grid cell count")
    print("[PASS] Master row count")
    print("[PASS] Date range")
    print("[PASS] Missing and infinite values")
    print("[PASS] Binary target")
    print("[PASS] Daily date continuity")
    print("[PASS] Complete grid cell histories")

    print("All master dataset validation checks passed.")

    
def create_lag_features(df, horizon):

    print(f"\nCreating lag features for horizon {horizon}d...")

    lag_features = {}

    grouped = df.groupby("cell_id", sort=False)

    for feature in DYNAMIC_FEATURES:

        column_name = f"{feature}_lag_{horizon}"

        lag_features[column_name] = (
            grouped[feature]
            .shift(horizon)
            .astype("float32")
        )

    lag_df = pd.DataFrame(
        lag_features,
        index=df.index
    )

    print(f"Created {lag_df.shape[1]} lag features.")

    return lag_df

def validate_lag_features(df, lag_df, horizon):

    print(f"\nValidating horizon {horizon}d lag features...")

    expected_missing = df["cell_id"].nunique() * horizon

    # Gerçek kaynak tarihlerini hesapla
    source_keys = df[["cell_id", "date"]].copy()

    source_keys["date"] = (
        source_keys["date"]
        - pd.Timedelta(days=horizon)
    )

    source_index = pd.MultiIndex.from_frame(source_keys)

    lookup = df.set_index(["cell_id", "date"])

    for feature in DYNAMIC_FEATURES:

        column = f"{feature}_lag_{horizon}"

        actual_missing = lag_df[column].isna().sum()

        if actual_missing != expected_missing:
            raise ValueError(
                f"Unexpected missing values: {column}"
            )

        expected = (
            lookup[feature]
            .reindex(source_index)
            .to_numpy(dtype="float32")
        )

        actual = lag_df[column].to_numpy()

        if not np.allclose(
            actual,
            expected,
            equal_nan=True
        ):
            raise ValueError(
                f"Incorrect lag values: {column}"
            )

    print("All lag validation checks passed.")

def create_rolling_features(df, horizon):

    print(f"\nCreating rolling features for horizon {horizon}d...")

    rolling_features = {}

    grouped = df.groupby("cell_id", sort=False)

    for feature, statistics in ROLLING_CONFIG.items():

        print(f"Processing: {feature}")

        shifted = grouped[feature].shift(horizon)

        for window in WINDOWS:

            rolling = (
                shifted.groupby(df["cell_id"], sort=False)
                .rolling(
                    window=window,
                    min_periods=window
                )
            )

            for statistic in statistics:

                column_name = (
                    f"{feature}_roll_{statistic}_{window}"
                )

                result = getattr(rolling, statistic)()

                result = (
                    result.reset_index(level=0, drop=True)
                    .reindex(df.index)
                    .astype("float32")
                )

                rolling_features[column_name] = result

    rolling_df = pd.DataFrame(
        rolling_features,
        index=df.index
    )

    print(
        f"Created {rolling_df.shape[1]} rolling features."
    )

    return rolling_df

def validate_rolling_features(df, rolling_df, horizon):

    print(f"\nValidating horizon {horizon}d rolling features...")

    cell_count = df["cell_id"].nunique()

    expected_feature_count = sum(
        len(stats) * len(WINDOWS)
        for stats in ROLLING_CONFIG.values()
    )

    if rolling_df.shape[1] != expected_feature_count:
        raise ValueError("Incorrect rolling feature count!")

    # 1. Missing value validation

    for feature, statistics in ROLLING_CONFIG.items():

        for window in WINDOWS:

            expected_missing = (
                cell_count * (horizon + window - 1)
            )

            for statistic in statistics:

                column = (
                    f"{feature}_roll_{statistic}_{window}"
                )

                actual_missing = rolling_df[column].isna().sum()

                if actual_missing != expected_missing:

                    raise ValueError(
                        f"{column}: "
                        f"Expected {expected_missing} NaN, "
                        f"found {actual_missing}"
                    )

    print("Missing value checks passed.")

    # 2. Independent date-based validation

    valid_rows = df[
        df["date"] >= (
            df["date"].min()
            + pd.Timedelta(
                days=horizon + max(WINDOWS) - 1
            )
        )
    ]

    samples = valid_rows.sample(
        n=min(20, len(valid_rows)),
        random_state=42
    )

    lookup = df.set_index(["cell_id", "date"]).sort_index()

    for row_index, row in samples.iterrows():

        cell_id = row["cell_id"]
        target_date = row["date"]

        end_date = (
            target_date - pd.Timedelta(days=horizon)
        )

        cell_data = lookup.loc[cell_id]

        for window in WINDOWS:

            start_date = (
                end_date - pd.Timedelta(days=window - 1)
            )

            history = cell_data.loc[start_date:end_date]

            if len(history) != window:
                raise ValueError("Invalid rolling window!")

            for feature, statistics in ROLLING_CONFIG.items():

                for statistic in statistics:

                    column = (
                        f"{feature}_roll_{statistic}_{window}"
                    )

                    expected = getattr(
                        history[feature],
                        statistic
                    )()

                    actual = rolling_df.at[row_index, column]

                    if not np.isclose(
                        actual,
                        expected,
                        rtol=1e-5,
                        atol=1e-6
                    ):

                        raise ValueError(
                            f"Incorrect rolling value: "
                            f"{cell_id}, {target_date}, {column}"
                        )

    print("Independent date-based checks passed.")
    print("All rolling validation checks passed.")

def create_calendar_features(df):

    print("\nCreating calendar features...")

    dates = df["date"]

    month = dates.dt.month

    day_of_year = dates.dt.day_of_year

    days_in_year = np.where(
        dates.dt.is_leap_year,
        366,
        365
    )

    calendar_features = {
        "month": month.astype("int8"),

        "day_of_year": day_of_year.astype("int16"),

        "season": ((month % 12) // 3).astype("int8"),

        "month_sin": np.sin(
            2 * np.pi * (month - 1) / 12
        ).astype("float32"),

        "month_cos": np.cos(
            2 * np.pi * (month - 1) / 12
        ).astype("float32"),

        "day_of_year_sin": np.sin(
            2 * np.pi * (day_of_year - 1) / days_in_year
        ).astype("float32"),

        "day_of_year_cos": np.cos(
            2 * np.pi * (day_of_year - 1) / days_in_year
        ).astype("float32"),
    }

    calendar_df = pd.DataFrame(
        calendar_features,
        index=df.index
    )

    print(
        f"Created {calendar_df.shape[1]} calendar features."
    )

    return calendar_df

def validate_calendar_features(df, calendar_df):

    print("\nValidating calendar features...")

    if calendar_df.shape != (len(df), 7):
        raise ValueError("Invalid calendar feature shape!")

    if not calendar_df.index.equals(df.index):
        raise ValueError("Calendar index mismatch!")

    if not np.isfinite(calendar_df.to_numpy()).all():
        raise ValueError("Invalid calendar values!")

    if not calendar_df["month"].between(1, 12).all():
        raise ValueError("Invalid month values!")

    if not calendar_df["day_of_year"].between(1, 366).all():
        raise ValueError("Invalid day_of_year values!")

    if not calendar_df["season"].isin([0, 1, 2, 3]).all():
        raise ValueError("Invalid season values!")

    if not np.array_equal(
        calendar_df["month"].to_numpy(),
        df["date"].dt.month.to_numpy()
    ):
        raise ValueError("Month alignment error!")

    if not np.array_equal(
        calendar_df["day_of_year"].to_numpy(),
        df["date"].dt.day_of_year.to_numpy()
    ):
        raise ValueError("Day alignment error!")

    cyclic_columns = [
        "month_sin",
        "month_cos",
        "day_of_year_sin",
        "day_of_year_cos"
    ]

    for column in cyclic_columns:

        if not calendar_df[column].between(-1, 1).all():
            raise ValueError(
                f"Invalid cyclic values: {column}"
            )

    for prefix in ["month", "day_of_year"]:

        magnitude = (
            calendar_df[f"{prefix}_sin"] ** 2
            + calendar_df[f"{prefix}_cos"] ** 2
        )

        if not np.allclose(magnitude, 1, atol=1e-6):
            raise ValueError(
                f"Invalid cyclic encoding: {prefix}"
            )

    print("All calendar validation checks passed.")


def create_static_features(df):

    print("\nCreating static features...")

    static_df = df[STATIC_FEATURES].copy()

    static_df = static_df.astype("float32")

    print(
        f"Created {static_df.shape[1]} static features."
    )

    return static_df

def validate_static_features(df, static_df):

    print("\nValidating static features...")

    if static_df.shape != (len(df), len(STATIC_FEATURES)):
        raise ValueError("Invalid static feature shape!")

    if not static_df.index.equals(df.index):
        raise ValueError("Static feature index mismatch!")

    if not np.isfinite(static_df.to_numpy()).all():
        raise ValueError("Invalid static feature values!")

    for feature in STATIC_FEATURES:

        unique_values = (
            df.groupby("cell_id")[feature]
            .nunique(dropna=False)
        )

        if not unique_values.eq(1).all():
            raise ValueError(
                f"{feature} is not constant within cells!"
            )

        if not np.array_equal(
            static_df[feature].to_numpy(),
            df[feature].to_numpy(dtype="float32")
        ):
            raise ValueError(
                f"Static feature mismatch: {feature}"
            )

    print("All static validation checks passed.")


def get_feature_columns(horizon):

    lag_columns = [
        f"{feature}_lag_{horizon}"
        for feature in DYNAMIC_FEATURES
    ]

    rolling_columns = [
        f"{feature}_roll_{statistic}_{window}"
        for feature, statistics in ROLLING_CONFIG.items()
        for window in WINDOWS
        for statistic in statistics
    ]

    feature_columns = (
        lag_columns
        + rolling_columns
        + CALENDAR_FEATURES
        + STATIC_FEATURES
    )

    return feature_columns

def combine_features(
    df,
    lag_df,
    rolling_df,
    calendar_df,
    static_df,
    horizon
):

    print(f"\nCombining features for horizon {horizon}d...")

    feature_frames = [
        lag_df,
        rolling_df,
        calendar_df,
        static_df
    ]

    for frame in feature_frames:

        if not frame.index.equals(df.index):
            raise ValueError("Feature index mismatch!")

    combined_df = pd.concat(
        [
            df[METADATA_COLUMNS],
            lag_df,
            rolling_df,
            calendar_df,
            static_df,
            df[[TARGET]]
        ],
        axis=1
    )

    if combined_df.columns.duplicated().any():
        raise ValueError("Duplicate feature columns!")

    expected_columns = (
        METADATA_COLUMNS
        + get_feature_columns(horizon)
        + [TARGET]
    )

    if combined_df.columns.tolist() != expected_columns:
        raise ValueError("Unexpected column names or order!")

    print(f"Combined dataset shape: {combined_df.shape}")

    return combined_df

def validate_combined_features(df, combined_df, horizon):

    print(f"\nValidating combined features for horizon {horizon}d...")

    feature_columns = get_feature_columns(horizon)

    # 1. Feature count

    if len(feature_columns) != 180:
        raise ValueError("Expected exactly 180 features!")

    print("[PASS] Feature count")

    # 2. Dataset shape

    expected_shape = (
        len(df),
        len(METADATA_COLUMNS) + len(feature_columns) + 1
    )

    if combined_df.shape != expected_shape:
        raise ValueError("Incorrect combined dataset shape!")

    print("[PASS] Dataset shape")

    # 3. Forbidden columns

    forbidden_columns = (
        METADATA_COLUMNS
        + DYNAMIC_FEATURES
        + EXCLUDED_COLUMNS
        + [TARGET]
    )

    leakage_columns = (
        set(feature_columns)
        & set(forbidden_columns)
    )

    if leakage_columns:
        raise ValueError(
            f"Forbidden model features: {leakage_columns}"
        )

    print("[PASS] Forbidden feature check")

    # 4. Raw columns must not exist in combined dataset

    raw_columns = (
        DYNAMIC_FEATURES + EXCLUDED_COLUMNS
    )

    unexpected_columns = (
        set(combined_df.columns)
        & set(raw_columns)
    )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected raw columns: {unexpected_columns}"
        )

    print("[PASS] Raw column exclusion")

    # 5. Metadata alignment

    if not combined_df[METADATA_COLUMNS].equals(
        df[METADATA_COLUMNS]
    ):
        raise ValueError("Metadata mismatch!")

    print("[PASS] Metadata alignment")

    # 6. Target alignment

    if not combined_df[TARGET].equals(df[TARGET]):
        raise ValueError("Target mismatch!")

    print("[PASS] Target alignment")

    # 7. Duplicate cell-date records

    if combined_df.duplicated(
        subset=["cell_id", "date"]
    ).any():
        raise ValueError("Duplicate cell-date records!")

    print("[PASS] Unique cell-date records")

    # 8. Numeric features and infinite values

    for column in feature_columns:

        if not pd.api.types.is_numeric_dtype(
            combined_df[column]
        ):
            raise ValueError(
                f"Non-numeric feature: {column}"
            )

        values = combined_df[column].to_numpy()

        if np.isinf(values).any():
            raise ValueError(
                f"Infinite values: {column}"
            )

    print("[PASS] Numeric and infinite value checks")

    # 9. Complete feature history

    first_valid_date = (
        df["date"].min()
        + pd.Timedelta(
            days=horizon + max(WINDOWS) - 1
        )
    )

    valid_mask = (
        combined_df["date"] >= first_valid_date
    )

    for column in feature_columns:

        if combined_df.loc[valid_mask, column].isna().any():
            raise ValueError(
                f"Unexpected missing values: {column}"
            )

    print("[PASS] Missing value checks")

    print(f"First complete feature date: {first_valid_date.date()}")

    print("All combined feature validation checks passed.")

def create_temporal_splits(combined_df, horizon):

    print(f"\nCreating temporal splits for horizon {horizon}d...")

    splits = {}

    for split_name, config in SPLIT_CONFIG.items():

        start_date = pd.Timestamp(config["start"])
        end_date = pd.Timestamp(config["end"])

        mask = combined_df["date"].between(
            start_date,
            end_date
        )

        split_df = (
            combined_df.loc[mask]
            .reset_index(drop=True)
        )

        splits[split_name] = split_df

        print(
            f"{split_name.upper()}: "
            f"{split_df.shape[0]:,} rows, "
            f"{split_df.shape[1]} columns"
        )

        print(
            f"Date range: "
            f"{split_df['date'].min().date()} - "
            f"{split_df['date'].max().date()}"
        )

    return splits

def validate_temporal_splits(df, splits, horizon):

    print(f"\nValidating temporal splits for horizon {horizon}d...")

    feature_columns = get_feature_columns(horizon)

    expected_columns = (
        METADATA_COLUMNS
        + feature_columns
        + [TARGET]
    )

    master_lookup = df.set_index(["cell_id", "date"])

    master_cells = set(df["cell_id"].unique())

    total_rows = 0

    split_keys = {}

    for split_name, split_df in splits.items():

        print(f"\nValidating {split_name.upper()}...")

        config = SPLIT_CONFIG[split_name]

        start_date = pd.Timestamp(config["start"])
        end_date = pd.Timestamp(config["end"])

        # 1. Row count

        if len(split_df) != config["expected_rows"]:
            raise ValueError(
                f"{split_name}: Incorrect row count!"
            )

        print("[PASS] Row count")

        # 2. Column schema

        if split_df.columns.tolist() != expected_columns:
            raise ValueError(
                f"{split_name}: Incorrect column schema!"
            )

        print("[PASS] Column schema")

        # 3. Date range

        if split_df["date"].min() != start_date:
            raise ValueError("Incorrect start date!")

        if split_df["date"].max() != end_date:
            raise ValueError("Incorrect end date!")

        print("[PASS] Date range")

        # 4. Grid cell coverage

        if split_df["cell_id"].nunique() != EXPECTED_CELL_COUNT:
            raise ValueError("Incorrect grid cell count!")

        if set(split_df["cell_id"].unique()) != master_cells:
            raise ValueError("Grid cell mismatch!")

        print("[PASS] Grid cell coverage")

        # 5. Daily coverage

        daily_counts = split_df.groupby("date")["cell_id"].size()

        expected_dates = pd.date_range(
            start_date,
            end_date,
            freq="D"
        )

        if not daily_counts.index.equals(expected_dates):
            raise ValueError("Missing target dates!")

        if not daily_counts.eq(EXPECTED_CELL_COUNT).all():
            raise ValueError("Incomplete daily grid coverage!")

        print("[PASS] Daily coverage")

        # 6. Duplicate records

        if split_df.duplicated(["cell_id", "date"]).any():
            raise ValueError("Duplicate cell-date records!")

        print("[PASS] Duplicate check")

        # 7. Missing and infinite feature values

        for column in feature_columns:

            values = split_df[column].to_numpy()

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid feature values: {column}"
                )

        print("[PASS] Missing and infinite values")

        # 8. Target validation

        if not split_df[TARGET].isin([0, 1]).all():
            raise ValueError("Invalid target values!")

        keys = pd.MultiIndex.from_frame(
            split_df[["cell_id", "date"]]
        )

        expected_target = (
            master_lookup[TARGET]
            .reindex(keys)
            .to_numpy()
        )

        if not np.array_equal(
            split_df[TARGET].to_numpy(),
            expected_target
        ):
            raise ValueError("Target alignment error!")

        print("[PASS] Target alignment")

        # 9. Historical data availability

        earliest_source_date = (
            split_df["date"].min()
            - pd.Timedelta(
                days=horizon + max(WINDOWS) - 1
            )
        )

        if earliest_source_date < df["date"].min():
            raise ValueError("Insufficient historical data!")

        print("[PASS] Historical data availability")

        split_keys[split_name] = keys

        total_rows += len(split_df)

    # 10. Total row count

    if total_rows != EXPECTED_TOTAL_ROWS:
        raise ValueError("Incorrect total split row count!")

    print("\n[PASS] Total row count")

    # 11. Split overlap

    split_names = list(splits.keys())

    for i, first in enumerate(split_names):

        for second in split_names[i + 1:]:

            overlap = split_keys[first].intersection(
                split_keys[second]
            )

            if len(overlap) > 0:
                raise ValueError(
                    f"Overlap between {first} and {second}!"
                )

    print("[PASS] No overlapping cell-date records")

    # 12. Chronological and forecast boundary checks

    for previous, current in [
        ("train", "validation"),
        ("validation", "test")
    ]:

        previous_end = splits[previous]["date"].max()

        current_start = splits[current]["date"].min()

        if previous_end >= current_start:
            raise ValueError("Invalid chronological order!")

        first_forecast_date = (
            current_start
            - pd.Timedelta(days=horizon)
        )

        if first_forecast_date < previous_end:
            raise ValueError(
                f"Forecast boundary leakage: "
                f"{previous} -> {current}"
            )

    print("[PASS] Chronological order")
    print("[PASS] Forecast boundary checks")

    print("\nAll temporal split validation checks passed.")

def print_split_summary(splits):

    print("\n" + "=" * 60)
    print("TEMPORAL SPLIT SUMMARY")
    print("=" * 60)

    for split_name, split_df in splits.items():

        total = len(split_df)

        positive = int(
            (split_df[TARGET] == 1).sum()
        )

        negative = int(
            (split_df[TARGET] == 0).sum()
        )

        positive_rate = positive / total * 100

        print(f"\n{split_name.upper()}")

        print(f"Total records: {total:,}")
        print(f"Negative records: {negative:,}")
        print(f"Positive records: {positive:,}")
        print(f"Positive rate: {positive_rate:.4f}%")

        if positive > 0:

            imbalance_ratio = negative / positive

            print(
                f"Imbalance ratio: "
                f"{imbalance_ratio:.2f}:1"
            )

    print("\nTotal model-ready records:")

    print(
        f"{sum(len(s) for s in splits.values()):,}"
    )

def save_model_ready_datasets(splits, horizon):

    print(f"\nSaving horizon {horizon}d datasets...")

    horizon_dir = OUTPUT_DIR / f"horizon_{horizon}d"

    horizon_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    total_size_mb = 0

    for split_name, split_df in splits.items():

        output_path = horizon_dir / f"{split_name}.parquet"

        temp_path = output_path.with_suffix(".parquet.tmp")

        split_df.to_parquet(
            temp_path,
            engine="pyarrow",
            compression="zstd",
            compression_level=3,
            index=False
        )

        temp_path.replace(output_path)

        file_size_mb = (
            output_path.stat().st_size / 1024 ** 2
        )

        total_size_mb += file_size_mb

        print(
            f"Saved: {output_path.name} | "
            f"Rows: {len(split_df):,} | "
            f"Size: {file_size_mb:.2f} MB"
        )

    print(f"Total horizon size: {total_size_mb:.2f} MB")

    print(
        f"Horizon {horizon}d datasets saved successfully."
    )


def validate_cross_horizon_consistency(
    splits,
    reference_splits,
    horizon
):

    print(f"\nChecking cross-horizon consistency for {horizon}d...")

    comparison_columns = [
        "cell_id",
        "date",
        TARGET
    ]

    for split_name, split_df in splits.items():

        current = split_df[
            comparison_columns
        ].reset_index(drop=True)

        reference = reference_splits[split_name]

        if not current.equals(reference):

            raise ValueError(
                f"Horizon {horizon}d: "
                f"{split_name} differs from reference!"
            )

        print(
            f"[PASS] {split_name.upper()} "
            f"keys and targets match"
        )

    print("Cross-horizon consistency checks passed.")

def validate_saved_datasets(horizon):

    print(
        f"\nValidating saved files for horizon {horizon}d..."
    )

    horizon_dir = OUTPUT_DIR / f"horizon_{horizon}d"

    expected_columns = (
        METADATA_COLUMNS
        + get_feature_columns(horizon)
        + [TARGET]
    )

    for split_name, config in SPLIT_CONFIG.items():

        file_path = horizon_dir / f"{split_name}.parquet"

        # 1. File existence

        if not file_path.is_file():

            raise FileNotFoundError(file_path)

        # Read Parquet metadata

        parquet_file = pq.ParquetFile(file_path)

        metadata = parquet_file.metadata

        # 2. Column schema

        actual_columns = parquet_file.schema_arrow.names

        if actual_columns != expected_columns:

            raise ValueError(
                f"Invalid saved schema: {file_path}"
            )

        # 3. Row count

        row_count = metadata.num_rows

        if row_count != config["expected_rows"]:

            raise ValueError(
                f"Invalid saved row count: {file_path}"
            )

        # 4. Column count

        if metadata.num_columns != len(expected_columns):

            raise ValueError(
                f"Invalid column count: {file_path}"
            )

        # 5. Compression validation

        for row_group_index in range(
            metadata.num_row_groups
        ):

            row_group = metadata.row_group(
                row_group_index
            )

            for column_index in range(
                row_group.num_columns
            ):

                compression = row_group.column(
                    column_index
                ).compression

                if compression != "ZSTD":

                    raise ValueError(
                        f"Invalid compression: {file_path}"
                    )

        print(
            f"[PASS] {file_path.name}: "
            f"{row_count:,} rows | "
            f"{metadata.num_columns} columns | "
            f"ZSTD compression"
        )

    print("All saved file checks passed.")

def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def print_storage_summary():

    print("\n" + "=" * 60)
    print("STORAGE SUMMARY")
    print("=" * 60)

    total_bytes = 0
    total_files = 0

    for horizon in HORIZONS:

        horizon_dir = OUTPUT_DIR / f"horizon_{horizon}d"

        horizon_bytes = 0

        for split_name in SPLIT_CONFIG:

            file_path = horizon_dir / f"{split_name}.parquet"

            size = file_path.stat().st_size

            horizon_bytes += size
            total_files += 1

        total_bytes += horizon_bytes

        print(
            f"Horizon {horizon:2d}d: "
            f"{horizon_bytes / 1024**2:.2f} MB"
        )

    print("-" * 60)

    print(f"Total files: {total_files}")

    print(
        f"Total size: {total_bytes / 1024**2:.2f} MB"
    )

    print(
        f"Total size: {total_bytes / 1024**3:.3f} GB"
    )


def main():

    start_time = time.perf_counter()

    original_hash = calculate_file_hash(INPUT_PATH)

    df = load_data()

    # Önceden eklediysen aktif et.
    # validate_data(df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    free_disk_gb = (
        shutil.disk_usage(OUTPUT_DIR).free / 1024 ** 3
    )

    print(f"\nAvailable disk space: {free_disk_gb:.2f} GB")

    # Calendar Features

    calendar_df = create_calendar_features(df)

    validate_calendar_features(df, calendar_df)

    # Static Features

    static_df = create_static_features(df)

    validate_static_features(df, static_df)

    reference_splits = None

    # Process all horizons

    for horizon in HORIZONS:

        horizon_start = time.perf_counter()

        print("\n" + "=" * 60)
        print(f"HORIZON: {horizon} DAYS")
        print("=" * 60)

        # Lag Features

        lag_df = create_lag_features(df, horizon)

        validate_lag_features(
            df,
            lag_df,
            horizon
        )

        # Rolling Features

        rolling_df = create_rolling_features(
            df,
            horizon
        )

        validate_rolling_features(
            df,
            rolling_df,
            horizon
        )

        # Combine Features

        combined_df = combine_features(
            df,
            lag_df,
            rolling_df,
            calendar_df,
            static_df,
            horizon
        )

        del lag_df, rolling_df

        gc.collect()

        validate_combined_features(
            df,
            combined_df,
            horizon
        )

        # Temporal Split

        splits = create_temporal_splits(
            combined_df,
            horizon
        )

        del combined_df

        gc.collect()

        validate_temporal_splits(
            df,
            splits,
            horizon
        )

        # Cross-horizon Consistency

        if reference_splits is None:

            reference_splits = {
                split_name: split_df[
                    ["cell_id", "date", TARGET]
                ].copy().reset_index(drop=True)

                for split_name, split_df in splits.items()
            }

            print(
                f"\nHorizon {horizon}d "
                "selected as reference."
            )

        else:

            validate_cross_horizon_consistency(
                splits,
                reference_splits,
                horizon
            )

        # Print Summary

        print_split_summary(splits)

        # Save Model-ready Datasets

        save_model_ready_datasets(
            splits,
            horizon
        )

        validate_saved_datasets(horizon)

        # Free Memory

        del splits

        gc.collect()

        elapsed = (
            time.perf_counter() - horizon_start
        )

        print(
            f"\nHorizon {horizon}d completed "
            f"in {elapsed:.2f} seconds."
        )

    # Original Master Table Integrity

    final_hash = calculate_file_hash(INPUT_PATH)

    if original_hash != final_hash:

        raise ValueError(
            "Original master dataset was modified!"
        )

    print("\n[PASS] Original master dataset unchanged.")

    total_elapsed = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING PIPELINE COMPLETED")
    print("=" * 60)

    print(f"Completed horizons: {HORIZONS}")

    print(
        f"Generated datasets: "
        f"{len(HORIZONS) * len(SPLIT_CONFIG)}"
    )

    print(f"Features per horizon: 180")

    print(
        f"Total execution time: "
        f"{total_elapsed / 60:.2f} minutes"
    )

    print_storage_summary()


if __name__ == "__main__":
    main()