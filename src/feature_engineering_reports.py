from pathlib import Path

import pandas as pd
import numpy as np

from feature_engineering import (
    INPUT_PATH,
    OUTPUT_DIR,
    REPORT_DIR,
    HORIZONS,
    WINDOWS,
    TARGET,
    ROLLING_CONFIG,
    DYNAMIC_FEATURES,
    STATIC_FEATURES,
    CALENDAR_FEATURES,
    METADATA_COLUMNS,
    SPLIT_CONFIG,
    get_feature_columns,
    load_data,
    create_lag_features,
    create_rolling_features,
    create_calendar_features,
    create_static_features,
    EXCLUDED_COLUMNS,
    validate_data,
    validate_lag_features,
    validate_rolling_features,
    validate_calendar_features,
    validate_static_features,
    calculate_file_hash
)

import pyarrow.parquet as pq
import gc

def create_feature_inventory():

    print("\nCreating feature inventory...")

    records = []

    calendar_descriptions = {
        "month": "Target date month (1-12)",
        "day_of_year": "Target date day of year (1-366)",
        "season": "Winter=0, Spring=1, Summer=2, Autumn=3",
        "month_sin": "Cyclical month sine encoding",
        "month_cos": "Cyclical month cosine encoding",
        "day_of_year_sin": "Cyclical day of year sine encoding",
        "day_of_year_cos": "Cyclical day of year cosine encoding"
    }

    for horizon in HORIZONS:

        # Lag Features

        for feature in DYNAMIC_FEATURES:

            records.append({
                "horizon_days": horizon,
                "feature_name": f"{feature}_lag_{horizon}",
                "feature_type": "lag",
                "source_column": feature,
                "statistic": None,
                "window_days": None,
                "lag_days": horizon,
                "earliest_source_offset_days": horizon,
                "latest_source_offset_days": horizon,
                "dtype": "float32",
                "description": (
                    f"{feature} observed at t-{horizon}"
                )
            })

        # Rolling Features

        for feature, statistics in ROLLING_CONFIG.items():

            for window in WINDOWS:

                for statistic in statistics:

                    records.append({
                        "horizon_days": horizon,
                        "feature_name": (
                            f"{feature}_roll_{statistic}_{window}"
                        ),
                        "feature_type": "rolling",
                        "source_column": feature,
                        "statistic": statistic,
                        "window_days": window,
                        "lag_days": horizon,
                        "earliest_source_offset_days": (
                            horizon + window - 1
                        ),
                        "latest_source_offset_days": horizon,
                        "dtype": "float32",
                        "description": (
                            f"{window}-day {statistic} of "
                            f"{feature} from "
                            f"t-{horizon + window - 1} "
                            f"to t-{horizon}"
                        )
                    })

        # Calendar Features

        for feature in CALENDAR_FEATURES:

            if feature in ["month", "season"]:
                dtype = "int8"

            elif feature == "day_of_year":
                dtype = "int16"

            else:
                dtype = "float32"

            records.append({
                "horizon_days": horizon,
                "feature_name": feature,
                "feature_type": "calendar",
                "source_column": "date",
                "statistic": None,
                "window_days": None,
                "lag_days": None,
                "earliest_source_offset_days": None,
                "latest_source_offset_days": None,
                "dtype": dtype,
                "description": calendar_descriptions[feature]
            })

        # Static Features

        for feature in STATIC_FEATURES:

            records.append({
                "horizon_days": horizon,
                "feature_name": feature,
                "feature_type": "static",
                "source_column": feature,
                "statistic": None,
                "window_days": None,
                "lag_days": None,
                "earliest_source_offset_days": None,
                "latest_source_offset_days": None,
                "dtype": "float32",
                "description": (
                    "Time-invariant grid elevation obtained "
                    "during soil data collection"
                )
            })

    inventory_df = pd.DataFrame(records)

    print(
        f"Created {len(inventory_df):,} inventory records."
    )

    return inventory_df

def validate_feature_inventory(inventory_df):

    print("\nValidating feature inventory...")

    expected_counts = {
        "lag": 12,
        "rolling": 160,
        "calendar": 7,
        "static": 1
    }

    if inventory_df.duplicated(
        ["horizon_days", "feature_name"]
    ).any():

        raise ValueError("Duplicate inventory records!")

    print("[PASS] Unique inventory records")

    for horizon in HORIZONS:

        horizon_df = inventory_df[
            inventory_df["horizon_days"] == horizon
        ]

        if len(horizon_df) != 180:

            raise ValueError(
                f"Horizon {horizon}d: Invalid feature count!"
            )

        actual_features = (
            horizon_df["feature_name"].tolist()
        )

        expected_features = get_feature_columns(horizon)

        if actual_features != expected_features:

            raise ValueError(
                f"Horizon {horizon}d: Feature schema mismatch!"
            )

        actual_counts = (
            horizon_df["feature_type"]
            .value_counts()
            .to_dict()
        )

        if actual_counts != expected_counts:

            raise ValueError(
                f"Horizon {horizon}d: "
                "Invalid feature type counts!"
            )

        dynamic_df = horizon_df[
            horizon_df["feature_type"].isin(
                ["lag", "rolling"]
            )
        ]

        if not dynamic_df[
            "latest_source_offset_days"
        ].eq(horizon).all():

            raise ValueError(
                f"Horizon {horizon}d: "
                "Invalid source date offset!"
            )

        print(
            f"[PASS] Horizon {horizon}d: "
            "180 features, valid schema and offsets"
        )

    expected_total = len(HORIZONS) * 180

    if len(inventory_df) != expected_total:

        raise ValueError("Invalid inventory size!")

    print("All feature inventory checks passed.")


def save_report(report_df, filename):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = REPORT_DIR / filename

    temp_path = output_path.with_suffix(".csv.tmp")

    report_df.to_csv(
        temp_path,
        index=False,
        encoding="utf-8"
    )

    temp_path.replace(output_path)

    print(
        f"Saved report: {filename} | "
        f"Rows: {len(report_df):,} | "
        f"Columns: {report_df.shape[1]}"
    )

def create_feature_generation_summary(inventory_df):

    print("\nCreating feature generation summary...")

    master_df = pd.read_csv(
        INPUT_PATH,
        usecols=["cell_id", "date"],
        parse_dates=["date"]
    )

    master_rows = len(master_df)

    cell_count = master_df["cell_id"].nunique()

    first_date = master_df["date"].min()

    last_date = master_df["date"].max()

    records = []

    for horizon in HORIZONS:

        print(f"Processing horizon {horizon}d...")

        horizon_inventory = inventory_df[
            inventory_df["horizon_days"] == horizon
        ]

        feature_counts = (
            horizon_inventory["feature_type"]
            .value_counts()
            .to_dict()
        )

        # Historical data requirements

        max_lookback = horizon + max(WINDOWS) - 1

        first_complete_date = (
            first_date
            + pd.Timedelta(days=max_lookback)
        )

        warmup_rows = int(
            (master_df["date"] < first_complete_date).sum()
        )

        complete_rows = master_rows - warmup_rows

        # Saved datasets

        horizon_dir = (
            OUTPUT_DIR / f"horizon_{horizon}d"
        )

        split_counts = {}

        total_bytes = 0

        for split_name in SPLIT_CONFIG:

            file_path = (
                horizon_dir / f"{split_name}.parquet"
            )

            if not file_path.is_file():

                raise FileNotFoundError(file_path)

            metadata = pq.read_metadata(file_path)

            split_counts[split_name] = metadata.num_rows

            total_bytes += file_path.stat().st_size

        model_ready_rows = sum(split_counts.values())

        excluded_rows = master_rows - model_ready_rows

        additional_excluded_rows = (
            complete_rows - model_ready_rows
        )

        records.append({

            "horizon_days": horizon,

            "grid_cells": cell_count,

            "master_start_date": first_date.date(),

            "master_end_date": last_date.date(),

            "master_rows": master_rows,

            "lag_features": feature_counts.get("lag", 0),

            "rolling_features": feature_counts.get(
                "rolling", 0
            ),

            "calendar_features": feature_counts.get(
                "calendar", 0
            ),

            "static_features": feature_counts.get(
                "static", 0
            ),

            "total_features": len(horizon_inventory),

            "metadata_columns": len(METADATA_COLUMNS),

            "target_columns": 1,

            "total_columns": (
                len(horizon_inventory)
                + len(METADATA_COLUMNS)
                + 1
            ),

            "max_lookback_days": max_lookback,

            "first_complete_feature_date": (
                first_complete_date.date()
            ),

            "warmup_rows": warmup_rows,

            "complete_feature_rows": complete_rows,

            "train_rows": split_counts["train"],

            "validation_rows": split_counts["validation"],

            "test_rows": split_counts["test"],

            "model_ready_rows": model_ready_rows,

            "additional_excluded_rows": (
                additional_excluded_rows
            ),

            "total_excluded_rows": excluded_rows,

            "retention_rate_pct": round(
                model_ready_rows / master_rows * 100,
                4
            ),

            "file_count": len(SPLIT_CONFIG),

            "file_format": "parquet",

            "compression": "zstd",

            "total_size_mib": round(
                total_bytes / 1024**2,
                4
            )
        })

    summary_df = pd.DataFrame(records)

    print(
        f"Created {len(summary_df)} generation summary records."
    )

    return summary_df

def validate_feature_generation_summary(summary_df):

    print("\nValidating feature generation summary...")

    if len(summary_df) != len(HORIZONS):

        raise ValueError("Invalid summary row count!")

    if summary_df["horizon_days"].tolist() != HORIZONS:

        raise ValueError("Invalid horizon coverage!")

    print("[PASS] Horizon coverage")

    for _, row in summary_df.iterrows():

        horizon = row["horizon_days"]

        expected_values = {

            "grid_cells": 325,

            "master_rows": 831025,

            "lag_features": 12,

            "rolling_features": 160,

            "calendar_features": 7,

            "static_features": 1,

            "total_features": 180,

            "metadata_columns": 6,

            "target_columns": 1,

            "total_columns": 187,

            "train_rows": 574275,

            "validation_rows": 109200,

            "test_rows": 108875,

            "model_ready_rows": 792350,

            "total_excluded_rows": 38675,

            "file_count": 3
        }

        for column, expected in expected_values.items():

            if row[column] != expected:

                raise ValueError(
                    f"Horizon {horizon}d: "
                    f"Invalid {column}!"
                )

        expected_lookback = (
            horizon + max(WINDOWS) - 1
        )

        if row["max_lookback_days"] != expected_lookback:

            raise ValueError("Invalid lookback period!")

        expected_warmup = (
            expected_lookback * row["grid_cells"]
        )

        if row["warmup_rows"] != expected_warmup:

            raise ValueError("Invalid warmup row count!")

        if (
            row["warmup_rows"]
            + row["additional_excluded_rows"]
            != row["total_excluded_rows"]
        ):

            raise ValueError("Excluded row mismatch!")

        if (
            row["complete_feature_rows"]
            + row["warmup_rows"]
            != row["master_rows"]
        ):

            raise ValueError("Complete row count mismatch!")

        if row["additional_excluded_rows"] < 0:

            raise ValueError("Invalid excluded row count!")

        if row["total_size_mib"] <= 0:

            raise ValueError("Invalid dataset size!")

        print(
            f"[PASS] Horizon {horizon}d: "
            "Feature counts, lookback, rows and storage"
        )

    print("All generation summary checks passed.")


def get_expected_missing_count(
    feature_info,
    horizon,
    cell_count
):

    feature_type = feature_info["feature_type"]

    if feature_type == "lag":

        return cell_count * horizon

    elif feature_type == "rolling":

        window = int(feature_info["window_days"])

        return cell_count * (
            horizon + window - 1
        )

    elif feature_type in ["calendar", "static"]:

        return 0

    else:

        raise ValueError(
            f"Unknown feature type: {feature_type}"
        )

def create_missing_value_summary(inventory_df):

    print("\nCreating missing value summary...")

    df = load_data()

    cell_count = df["cell_id"].nunique()

    records = []

    # Calendar and static features are shared

    calendar_df = create_calendar_features(df)

    static_df = create_static_features(df)

    for horizon in HORIZONS:

        print("\n" + "-" * 60)

        print(f"Processing horizon {horizon}d...")

        horizon_inventory = inventory_df[
            inventory_df["horizon_days"] == horizon
        ].set_index("feature_name")

        feature_columns = get_feature_columns(horizon)

        # ----------------------------------------
        # BEFORE SPLIT
        # ----------------------------------------

        lag_df = create_lag_features(df, horizon)

        rolling_df = create_rolling_features(df, horizon)

        for feature_df in [
            lag_df,
            rolling_df,
            calendar_df,
            static_df
        ]:

            for column in feature_df.columns:

                feature_info = horizon_inventory.loc[
                    column
                ]

                values = feature_df[column].to_numpy()

                total_rows = len(values)

                missing_count = int(
                    pd.isna(values).sum()
                )

                infinite_count = int(
                    np.isinf(values).sum()
                )

                expected_missing = (
                    get_expected_missing_count(
                        feature_info,
                        horizon,
                        cell_count
                    )
                )

                records.append({

                    "horizon_days": horizon,

                    "stage": "before_split",

                    "feature_name": column,

                    "feature_type": (
                        feature_info["feature_type"]
                    ),

                    "total_rows": total_rows,

                    "missing_count": missing_count,

                    "missing_pct": round(
                        missing_count / total_rows * 100,
                        6
                    ),

                    "expected_missing_count": (
                        expected_missing
                    ),

                    "infinite_count": infinite_count,

                    "status": (
                        "PASS"
                        if missing_count == expected_missing
                        and infinite_count == 0
                        else "FAIL"
                    )
                })

        del lag_df, rolling_df, feature_df

        gc.collect()

        print("[DONE] Before-split missing value scan")

        # ----------------------------------------
        # AFTER SPLIT
        # ----------------------------------------

        horizon_dir = (
            OUTPUT_DIR / f"horizon_{horizon}d"
        )

        for split_name in SPLIT_CONFIG:

            file_path = (
                horizon_dir / f"{split_name}.parquet"
            )

            print(f"Scanning {split_name}.parquet...")

            parquet_file = pq.ParquetFile(file_path)

            total_rows = 0

            missing_counts = {
                column: 0
                for column in feature_columns
            }

            infinite_counts = {
                column: 0
                for column in feature_columns
            }

            # Read in batches to limit memory usage

            for batch in parquet_file.iter_batches(
                batch_size=50000,
                columns=feature_columns
            ):

                batch_df = batch.to_pandas()

                total_rows += len(batch_df)

                for column in feature_columns:

                    values = batch_df[column].to_numpy()

                    missing_counts[column] += int(
                        pd.isna(values).sum()
                    )

                    infinite_counts[column] += int(
                        np.isinf(values).sum()
                    )

                del batch_df

            for column in feature_columns:

                missing_count = missing_counts[column]

                infinite_count = infinite_counts[column]

                feature_info = horizon_inventory.loc[
                    column
                ]

                records.append({

                    "horizon_days": horizon,

                    "stage": split_name,

                    "feature_name": column,

                    "feature_type": (
                        feature_info["feature_type"]
                    ),

                    "total_rows": total_rows,

                    "missing_count": missing_count,

                    "missing_pct": round(
                        missing_count / total_rows * 100,
                        6
                    ),

                    "expected_missing_count": 0,

                    "infinite_count": infinite_count,

                    "status": (
                        "PASS"
                        if missing_count == 0
                        and infinite_count == 0
                        else "FAIL"
                    )
                })

            print(
                f"[DONE] {split_name.upper()} | "
                f"Rows: {total_rows:,} | "
                f"Missing: {sum(missing_counts.values()):,} | "
                f"Infinite: {sum(infinite_counts.values()):,}"
            )

            gc.collect()

    missing_df = pd.DataFrame(records)

    print(
        f"\nCreated {len(missing_df):,} "
        "missing value summary records."
    )

    return missing_df

def validate_missing_value_summary(missing_df):

    print("\nValidating missing value summary...")

    stages = [
        "before_split",
        "train",
        "validation",
        "test"
    ]

    expected_rows = (
        len(HORIZONS) * len(stages) * 180
    )

    if len(missing_df) != expected_rows:

        raise ValueError(
            "Invalid missing value summary size!"
        )

    print("[PASS] Report row count")

    if missing_df.duplicated(
        [
            "horizon_days",
            "stage",
            "feature_name"
        ]
    ).any():

        raise ValueError(
            "Duplicate missing value records!"
        )

    print("[PASS] Unique report records")

    for horizon in HORIZONS:

        for stage in stages:

            stage_df = missing_df[
                (missing_df["horizon_days"] == horizon)
                & (missing_df["stage"] == stage)
            ]

            if len(stage_df) != 180:

                raise ValueError(
                    f"Horizon {horizon}d, {stage}: "
                    "Invalid feature count!"
                )

            expected_features = set(
                get_feature_columns(horizon)
            )

            if set(stage_df["feature_name"]) != expected_features:

                raise ValueError(
                    "Missing or unexpected features!"
                )

            if stage == "before_split":

                expected_total_rows = 831025

            else:

                expected_total_rows = (
                    SPLIT_CONFIG[stage]["expected_rows"]
                )

            if not stage_df["total_rows"].eq(
                expected_total_rows
            ).all():

                raise ValueError(
                    f"Invalid row count: {horizon}d, {stage}"
                )

            if not stage_df["missing_count"].eq(
                stage_df["expected_missing_count"]
            ).all():

                raise ValueError(
                    f"Unexpected missing values: "
                    f"{horizon}d, {stage}"
                )

            if not stage_df["infinite_count"].eq(0).all():

                raise ValueError(
                    f"Infinite values detected: "
                    f"{horizon}d, {stage}"
                )

            print(
                f"[PASS] Horizon {horizon}d | "
                f"{stage.upper()} | "
                "180 features validated"
            )

    if not missing_df["status"].eq("PASS").all():

        raise ValueError(
            "Missing value validation failed!"
        )

    print("\nAll missing value checks passed.")

def create_horizon_split_summary():

    print("\nCreating horizon split summary...")

    records = []

    master_df = pd.read_csv(
        INPUT_PATH,
        usecols=["cell_id", "date", TARGET],
        parse_dates=["date"]
    )

    master_df = master_df.sort_values(
        ["cell_id", "date"]
    ).reset_index(drop=True)

    if master_df.duplicated(["cell_id", "date"]).any():
        raise ValueError("Duplicate master keys!")

    master_lookup = master_df.set_index(
        ["cell_id", "date"]
    )[TARGET]

    reference_splits = {}

    for horizon in HORIZONS:

        print(f"\nProcessing horizon {horizon}d...")

        horizon_dir = (
            OUTPUT_DIR / f"horizon_{horizon}d"
        )

        feature_columns = get_feature_columns(horizon)

        for split_name in SPLIT_CONFIG:

            file_path = (
                horizon_dir / f"{split_name}.parquet"
            )

            # Read only keys and target

            split_df = pd.read_parquet(
                file_path,
                columns=["cell_id", "date", TARGET]
            )

            split_df = split_df.sort_values(
                ["cell_id", "date"]
            ).reset_index(drop=True)

            total_rows = len(split_df)

            if total_rows == 0:
                raise ValueError("Empty split!")

            # Validate keys

            if split_df[["cell_id", "date"]].isna().any().any():
                raise ValueError("Missing split keys!")

            if split_df.duplicated(
                ["cell_id", "date"]
            ).any():
                raise ValueError("Duplicate split keys!")

            # Validate target

            if not split_df[TARGET].isin([0, 1]).all():
                raise ValueError("Invalid target values!")

            split_keys = pd.MultiIndex.from_frame(
                split_df[["cell_id", "date"]]
            )

            expected_target = master_lookup.reindex(
                split_keys
            )

            if not np.array_equal(
                split_df[TARGET].to_numpy(),
                expected_target.to_numpy()
            ):
                raise ValueError(
                    "Target mismatch with master dataset!"
                )

            # Cross-horizon consistency

            if horizon == HORIZONS[0]:

                reference_splits[split_name] = (
                    split_df.copy()
                )

            else:

                if not split_df.equals(
                    reference_splits[split_name]
                ):
                    raise ValueError(
                        f"Cross-horizon mismatch: "
                        f"{horizon}d, {split_name}"
                    )

            # Date and grid information

            start_date = split_df["date"].min()

            end_date = split_df["date"].max()

            unique_dates = split_df["date"].nunique()

            grid_cells = split_df["cell_id"].nunique()

            expected_days = (
                end_date - start_date
            ).days + 1

            daily_counts = (
                split_df.groupby("date")
                ["cell_id"].nunique()
            )

            if unique_dates != expected_days:
                raise ValueError("Missing target dates!")

            if not daily_counts.eq(325).all():
                raise ValueError(
                    "Incomplete daily grid coverage!"
                )

            # Forecast issue dates

            forecast_start_date = (
                start_date
                - pd.Timedelta(days=horizon)
            )

            forecast_end_date = (
                end_date
                - pd.Timedelta(days=horizon)
            )

            # Class distribution

            positive_count = int(
                split_df[TARGET].eq(1).sum()
            )

            negative_count = int(
                split_df[TARGET].eq(0).sum()
            )

            positive_rate = (
                positive_count / total_rows
            )

            negative_rate = (
                negative_count / total_rows
            )

            imbalance_ratio = (
                negative_count / positive_count
                if positive_count > 0
                else np.inf
            )

            records.append({

                "horizon_days": horizon,

                "split": split_name,

                "target_start_date": start_date.date(),

                "target_end_date": end_date.date(),

                "forecast_start_date": (
                    forecast_start_date.date()
                ),

                "forecast_end_date": (
                    forecast_end_date.date()
                ),

                "unique_target_dates": unique_dates,

                "grid_cells": grid_cells,

                "total_rows": total_rows,

                "feature_count": len(feature_columns),

                "positive_count": positive_count,

                "negative_count": negative_count,

                "positive_rate_pct": round(
                    positive_rate * 100, 6
                ),

                "negative_rate_pct": round(
                    negative_rate * 100, 6
                ),

                "imbalance_ratio": round(
                    imbalance_ratio, 6
                ),

                "duplicate_keys": 0,

                "target_matches_master": True,

                "cross_horizon_consistent": True

            })

            print(
                f"[DONE] {split_name.upper()} | "
                f"Rows: {total_rows:,} | "
                f"Positive: {positive_count:,} | "
                f"Negative: {negative_count:,} | "
                f"Rate: {positive_rate * 100:.4f}%"
            )

            del split_df

    summary_df = pd.DataFrame(records)

    print(
        f"\nCreated {len(summary_df)} "
        "horizon split summary records."
    )

    return summary_df

def validate_horizon_split_summary(summary_df):

    print("\nValidating horizon split summary...")

    expected_rows = (
        len(HORIZONS) * len(SPLIT_CONFIG)
    )

    if len(summary_df) != expected_rows:
        raise ValueError("Invalid summary row count!")

    if summary_df.duplicated(
        ["horizon_days", "split"]
    ).any():
        raise ValueError("Duplicate summary records!")

    expected_distribution = {

        "train": {
            "positive": 59388,
            "negative": 514887
        },

        "validation": {
            "positive": 14773,
            "negative": 94427
        },

        "test": {
            "positive": 12067,
            "negative": 96808
        }
    }

    for horizon in HORIZONS:

        horizon_df = summary_df[
            summary_df["horizon_days"] == horizon
        ].set_index("split")

        if set(horizon_df.index) != set(SPLIT_CONFIG):
            raise ValueError("Invalid split coverage!")

        for split_name, config in SPLIT_CONFIG.items():

            row = horizon_df.loc[split_name]

            expected_start = pd.Timestamp(
                config["start"]
            )

            expected_end = pd.Timestamp(
                config["end"]
            )

            if pd.Timestamp(
                row["target_start_date"]
            ) != expected_start:

                raise ValueError("Invalid start date!")

            if pd.Timestamp(
                row["target_end_date"]
            ) != expected_end:

                raise ValueError("Invalid end date!")

            if row["total_rows"] != config["expected_rows"]:
                raise ValueError("Invalid split size!")

            if row["grid_cells"] != 325:
                raise ValueError("Invalid grid count!")

            if row["feature_count"] != 180:
                raise ValueError("Invalid feature count!")

            if row["duplicate_keys"] != 0:
                raise ValueError("Duplicate keys detected!")

            if not row["target_matches_master"]:
                raise ValueError("Target mismatch!")

            if not row["cross_horizon_consistent"]:
                raise ValueError("Horizon mismatch!")

            distribution = expected_distribution[
                split_name
            ]

            if row["positive_count"] != distribution["positive"]:
                raise ValueError("Invalid positive count!")

            if row["negative_count"] != distribution["negative"]:
                raise ValueError("Invalid negative count!")

            if (
                row["positive_count"]
                + row["negative_count"]
                != row["total_rows"]
            ):
                raise ValueError("Class count mismatch!")

            if not np.isclose(
                row["positive_rate_pct"]
                + row["negative_rate_pct"],
                100
            ):
                raise ValueError("Invalid class percentages!")

            expected_ratio = (
                row["negative_count"]
                / row["positive_count"]
            )

            if not np.isclose(
                row["imbalance_ratio"],
                expected_ratio
            ):
                raise ValueError("Invalid imbalance ratio!")

            # Validate forecast dates

            expected_forecast_start = (
                expected_start
                - pd.Timedelta(days=horizon)
            )

            expected_forecast_end = (
                expected_end
                - pd.Timedelta(days=horizon)
            )

            if pd.Timestamp(
                row["forecast_start_date"]
            ) != expected_forecast_start:

                raise ValueError(
                    "Invalid forecast start date!"
                )

            if pd.Timestamp(
                row["forecast_end_date"]
            ) != expected_forecast_end:

                raise ValueError(
                    "Invalid forecast end date!"
                )

            print(
                f"[PASS] Horizon {horizon}d | "
                f"{split_name.upper()} | "
                "Dates, rows, grids and target distribution"
            )

        # Temporal boundaries

        for previous, current in [
            ("train", "validation"),
            ("validation", "test")
        ]:

            previous_end = pd.Timestamp(
                horizon_df.loc[
                    previous, "target_end_date"
                ]
            )

            current_start = pd.Timestamp(
                horizon_df.loc[
                    current, "target_start_date"
                ]
            )

            current_forecast_start = pd.Timestamp(
                horizon_df.loc[
                    current, "forecast_start_date"
                ]
            )

            if previous_end >= current_start:
                raise ValueError("Temporal overlap!")

            if current_forecast_start < previous_end:
                raise ValueError(
                    "Forecast boundary violation!"
                )

        if horizon_df["total_rows"].sum() != 792350:
            raise ValueError("Invalid total horizon rows!")

        print(
            f"[PASS] Horizon {horizon}d: "
            "Temporal boundaries and total rows"
        )

    print("\nAll horizon split checks passed.")


def create_feature_validation_checks(
    inventory_df,
    generation_df,
    missing_df,
    split_summary_df
):

    print("\nCreating feature validation checks...")

    records = []

    def add_check(
        horizon,
        scope,
        check_name,
        passed,
        details
    ):

        records.append({
            "horizon_days": horizon,
            "scope": scope,
            "check_name": check_name,
            "status": "PASS" if passed else "FAIL",
            "details": details
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{scope} | {check_name}"
        )

    initial_hash = calculate_file_hash(INPUT_PATH)

    df = load_data()

    validate_data(df)

    add_check(
        None,
        "master",
        "master_data_validation",
        True,
        "Master dataset validation completed successfully"
    )

    calendar_df = create_calendar_features(df)

    validate_calendar_features(df, calendar_df)

    add_check(
        None,
        "shared",
        "calendar_validation",
        True,
        "Seven target-date calendar features validated"
    )

    static_df = create_static_features(df)

    validate_static_features(df, static_df)

    add_check(
        None,
        "shared",
        "static_validation",
        True,
        "Elevation is finite and constant within each grid cell"
    )

    master_index = pd.MultiIndex.from_frame(
        df[["cell_id", "date"]]
    )

    for horizon in HORIZONS:

        print("\n" + "=" * 60)

        print(f"Validating horizon {horizon}d...")

        feature_columns = get_feature_columns(horizon)

        expected_columns = (
            METADATA_COLUMNS
            + feature_columns
            + [TARGET]
        )

        # ----------------------------------------
        # FEATURE INVENTORY
        # ----------------------------------------

        horizon_inventory = inventory_df[
            inventory_df["horizon_days"] == horizon
        ]

        add_check(
            horizon,
            "horizon",
            "feature_inventory",
            (
                horizon_inventory["feature_name"].tolist()
                == feature_columns
                and len(feature_columns) == 180
            ),
            "Expected 180 model features"
        )

        # ----------------------------------------
        # LEAKAGE COLUMN CHECK
        # ----------------------------------------

        forbidden_columns = set(
            METADATA_COLUMNS
            + DYNAMIC_FEATURES
            + EXCLUDED_COLUMNS
            + [TARGET]
        )

        leakage_columns = (
            set(feature_columns)
            & forbidden_columns
        )

        add_check(
            horizon,
            "horizon",
            "forbidden_feature_columns",
            not leakage_columns,
            f"Forbidden columns found: {sorted(leakage_columns)}"
        )

        # ----------------------------------------
        # LAG VALIDATION
        # ----------------------------------------

        lag_df = create_lag_features(df, horizon)

        validate_lag_features(
            df,
            lag_df,
            horizon
        )

        add_check(
            horizon,
            "horizon",
            "lag_date_validation",
            True,
            "All lag values matched date-based master lookup"
        )

        # ----------------------------------------
        # ROLLING VALIDATION
        # ----------------------------------------

        rolling_df = create_rolling_features(
            df,
            horizon
        )

        validate_rolling_features(
            df,
            rolling_df,
            horizon
        )

        add_check(
            horizon,
            "horizon",
            "rolling_date_validation",
            True,
            "Missing counts and independent sampled rolling "
            "window calculations validated"
        )

        # ----------------------------------------
        # EXPECTED FEATURE VALUES
        # ----------------------------------------

        expected_features = pd.concat(
            [
                lag_df,
                rolling_df,
                calendar_df,
                static_df
            ],
            axis=1
        )

        del lag_df, rolling_df

        gc.collect()

        horizon_dir = (
            OUTPUT_DIR / f"horizon_{horizon}d"
        )

        for split_name in SPLIT_CONFIG:

            print(f"\nChecking {split_name}.parquet...")

            file_path = (
                horizon_dir / f"{split_name}.parquet"
            )

            parquet_file = pq.ParquetFile(file_path)

            metadata = parquet_file.metadata

            # ------------------------------------
            # PARQUET SCHEMA
            # ------------------------------------

            actual_columns = (
                parquet_file.schema_arrow.names
            )

            add_check(
                horizon,
                split_name,
                "parquet_schema",
                actual_columns == expected_columns,
                f"Expected 187 columns, found "
                f"{len(actual_columns)}"
            )

            # ------------------------------------
            # ROW COUNT
            # ------------------------------------

            expected_rows = SPLIT_CONFIG[
                split_name
            ]["expected_rows"]

            add_check(
                horizon,
                split_name,
                "parquet_row_count",
                metadata.num_rows == expected_rows,
                f"Expected {expected_rows:,}, "
                f"found {metadata.num_rows:,}"
            )

            # ------------------------------------
            # COMPRESSION
            # ------------------------------------

            compression_valid = all(
                metadata.row_group(i).column(j).compression
                == "ZSTD"
                for i in range(metadata.num_row_groups)
                for j in range(metadata.num_columns)
            )

            add_check(
                horizon,
                split_name,
                "parquet_compression",
                compression_valid,
                "All Parquet column chunks use ZSTD"
            )

            # ------------------------------------
            # MISSING AND INFINITE VALUES
            # ------------------------------------

            stage_missing = missing_df[
                (missing_df["horizon_days"] == horizon)
                & (missing_df["stage"] == split_name)
            ]

            add_check(
                horizon,
                split_name,
                "missing_values",
                (
                    len(stage_missing) == 180
                    and stage_missing["missing_count"].eq(0).all()
                ),
                f"Missing values: "
                f"{stage_missing['missing_count'].sum()}"
            )

            add_check(
                horizon,
                split_name,
                "infinite_values",
                (
                    len(stage_missing) == 180
                    and stage_missing["infinite_count"].eq(0).all()
                ),
                f"Infinite values: "
                f"{stage_missing['infinite_count'].sum()}"
            )

            # ------------------------------------
            # TARGET AND HORIZON CONSISTENCY
            # ------------------------------------

            split_info = split_summary_df[
                (split_summary_df["horizon_days"] == horizon)
                & (split_summary_df["split"] == split_name)
            ].iloc[0]

            add_check(
                horizon,
                split_name,
                "target_consistency",
                bool(split_info["target_matches_master"]),
                "Target values match master dataset"
            )

            add_check(
                horizon,
                split_name,
                "cross_horizon_consistency",
                bool(split_info["cross_horizon_consistent"]),
                "Target keys and labels match reference horizon"
            )

            add_check(
                horizon,
                split_name,
                "duplicate_keys",
                split_info["duplicate_keys"] == 0,
                "No duplicate cell_id/date keys"
            )

            # ------------------------------------
            # FULL FEATURE VALUE COMPARISON
            # ------------------------------------

            values_match = True

            checked_rows = 0

            for batch in parquet_file.iter_batches(
                batch_size=50000,
                columns=[
                    "cell_id",
                    "date"
                ] + feature_columns
            ):

                batch_df = batch.to_pandas()

                batch_keys = pd.MultiIndex.from_frame(
                    batch_df[["cell_id", "date"]]
                )

                positions = master_index.get_indexer(
                    batch_keys
                )

                if (positions < 0).any():

                    values_match = False

                    break

                expected_batch = expected_features.iloc[
                    positions
                ]

                actual_values = batch_df[
                    feature_columns
                ].to_numpy()

                expected_values = expected_batch[
                    feature_columns
                ].to_numpy()

                if not np.array_equal(
                    actual_values,
                    expected_values
                ):

                    values_match = False

                    break

                checked_rows += len(batch_df)

                del (
                    batch_df,
                    expected_batch,
                    actual_values,
                    expected_values
                )

            add_check(
                horizon,
                split_name,
                "saved_feature_value_integrity",
                (
                    values_match
                    and checked_rows == expected_rows
                ),
                f"Compared {checked_rows:,} rows "
                f"and {checked_rows * 180:,} feature values"
            )

        # ----------------------------------------
        # TEMPORAL BOUNDARIES
        # ----------------------------------------

        horizon_splits = split_summary_df[
            split_summary_df["horizon_days"] == horizon
        ].set_index("split")

        boundaries_valid = True

        for previous, current in [
            ("train", "validation"),
            ("validation", "test")
        ]:

            previous_end = pd.Timestamp(
                horizon_splits.loc[
                    previous, "target_end_date"
                ]
            )

            current_start = pd.Timestamp(
                horizon_splits.loc[
                    current, "target_start_date"
                ]
            )

            current_forecast_start = pd.Timestamp(
                horizon_splits.loc[
                    current, "forecast_start_date"
                ]
            )

            if (
                previous_end >= current_start
                or current_forecast_start < previous_end
            ):

                boundaries_valid = False

        add_check(
            horizon,
            "horizon",
            "temporal_boundaries",
            boundaries_valid,
            "No target overlap or forecast boundary violation"
        )

        generation_info = generation_df[
            generation_df["horizon_days"] == horizon
        ].iloc[0]

        add_check(
            horizon,
            "horizon",
            "total_model_ready_rows",
            generation_info["model_ready_rows"] == 792350,
            "Expected 792,350 model-ready rows"
        )

        del expected_features

        gc.collect()

    # ----------------------------------------
    # MASTER FILE INTEGRITY
    # ----------------------------------------

    final_hash = calculate_file_hash(INPUT_PATH)

    add_check(
        None,
        "master",
        "master_file_integrity",
        initial_hash == final_hash,
        "SHA-256 unchanged during reporting"
    )

    # ----------------------------------------
    # METHODOLOGICAL LIMITATIONS
    # ----------------------------------------

    records.append({
        "horizon_days": None,
        "scope": "methodology",
        "check_name": "meteorological_publication_delay",
        "status": "NOT_VERIFIED",
        "details": (
            "Open-Meteo historical data publication delays "
            "were not verified. Results represent retrospective "
            "forecasting under an end-of-day availability assumption."
        )
    })

    records.append({
        "horizon_days": None,
        "scope": "methodology",
        "check_name": "initial_warmup_period",
        "status": "INFO",
        "details": (
            "The first 59 days of 2019 are used as historical "
            "context. Common target dates begin on 2019-03-01."
        )
    })

    records.append({
        "horizon_days": None,
        "scope": "methodology",
        "check_name": "target_definition",
        "status": "INFO",
        "details": (
            "fire_detected represents FIRMS active fire "
            "detections, not independently confirmed wildfires."
        )
    })

    records.append({
        "horizon_days": None,
        "scope": "methodology",
        "check_name": "elevation_provenance",
        "status": "NOT_VERIFIED",
        "details": (
            "Elevation was obtained during soil data collection. "
            "Its exact underlying source was not independently verified."
        )
    })

    validation_df = pd.DataFrame(records)

    print(
        f"\nCreated {len(validation_df):,} "
        "validation records."
    )

    return validation_df

def validate_feature_validation_checks(validation_df):

    print("\nValidating final validation report...")

    allowed_statuses = {
        "PASS",
        "FAIL",
        "INFO",
        "NOT_VERIFIED"
    }

    if not validation_df["status"].isin(
        allowed_statuses
    ).all():

        raise ValueError("Unknown validation status!")

    if validation_df.duplicated(
        [
            "horizon_days",
            "scope",
            "check_name"
        ]
    ).any():

        raise ValueError("Duplicate validation checks!")

    for horizon in HORIZONS:

        horizon_checks = validation_df[
            validation_df["horizon_days"] == horizon
        ]

        if len(horizon_checks) != 33:

            raise ValueError(
                f"Horizon {horizon}d: "
                "Invalid validation check count!"
            )

    failed_checks = validation_df[
        validation_df["status"] == "FAIL"
    ]

    print("\nValidation status summary:")

    print(
        validation_df["status"].value_counts()
    )

    if not failed_checks.empty:

        print("\nFailed checks:")

        print(
            failed_checks.to_string(index=False)
        )

        raise ValueError(
            "Feature engineering validation failed!"
        )

    print("\nAll implemented validation checks passed.")

    print(
        "Methodological limitations are documented separately."
    )


def main():

    print("=" * 60)
    print("FEATURE ENGINEERING REPORTS")
    print("=" * 60)

    # REPORT 1: Feature Inventory

    inventory_df = create_feature_inventory()

    validate_feature_inventory(inventory_df)

    save_report(
        inventory_df,
        "feature_inventory.csv"
    )

    # REPORT 2: Feature Generation Summary

    generation_df = create_feature_generation_summary(
        inventory_df
    )

    validate_feature_generation_summary(
        generation_df
    )

    save_report(
        generation_df,
        "feature_generation_summary.csv"
    )

    print("\nFeature generation summary:")

    print(
        generation_df[
            [
                "horizon_days",
                "total_features",
                "max_lookback_days",
                "warmup_rows",
                "model_ready_rows",
                "total_size_mib"
            ]
        ].to_string(index=False)
    )
    # REPORT 3: Missing Value Summary

    missing_df = create_missing_value_summary(
        inventory_df
    )

    validate_missing_value_summary(missing_df)

    save_report(
        missing_df,
        "missing_value_summary.csv"
    )

    print("\nMissing value summary:")

    print(
        missing_df.groupby(
            ["horizon_days", "stage"]
        )[
            [
                "missing_count",
                "expected_missing_count",
                "infinite_count"
            ]
        ].sum().to_string()
    )

    # REPORT 4: Horizon Split Summary

    split_summary_df = create_horizon_split_summary()

    validate_horizon_split_summary(
        split_summary_df
    )

    save_report(
        split_summary_df,
        "horizon_split_summary.csv"
    )

    print("\nHorizon split summary:")

    print(
        split_summary_df[
            [
                "horizon_days",
                "split",
                "total_rows",
                "positive_count",
                "negative_count",
                "positive_rate_pct",
                "imbalance_ratio"
            ]
        ].to_string(index=False)
    )

    # REPORT 5: Feature Validation Checks

    validation_df = create_feature_validation_checks(
        inventory_df,
        generation_df,
        missing_df,
        split_summary_df
    )

    save_report(
        validation_df,
        "feature_validation_checks.csv"
    )

    validate_feature_validation_checks(
        validation_df
    )

    print("\n" + "=" * 60)

    print("B4 - FEATURE ENGINEERING COMPLETED")

    print("=" * 60)

    print("Horizons: 1, 3, 7, 14, 30 days")

    print("Features per horizon: 180")

    print("Model-ready rows per horizon: 792,350")

    print("Parquet datasets: 15")

    print("CSV reports: 5")

    print("=" * 60)

    print("\nFeature engineering reports completed.")
    


if __name__ == "__main__":
    main()