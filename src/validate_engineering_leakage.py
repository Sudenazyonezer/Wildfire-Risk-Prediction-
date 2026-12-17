
from pathlib import Path
import gc
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from numpy.lib.stride_tricks import sliding_window_view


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
    / "Leakage_Validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 7, 14, 30]

WINDOWS = [3, 7, 14, 30]

SPLITS = ["train", "validation", "test"]

TARGET = "fire_detected"

METADATA = [
    "cell_id",
    "date",
    "latitude",
    "longitude",
    "province",
    "block_id"
]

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
    "vpd_max": ["mean", "min", "max", "std"]
}

DYNAMIC_FEATURES = list(ROLLING_CONFIG)

CALENDAR_FEATURES = [
    "month",
    "day_of_year",
    "season",
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos"
]

STATIC_FEATURES = ["elevation"]

RTOL = 1e-5
ATOL = 1e-6

EXPECTED_ROWS = {
    "train": 574275,
    "validation": 109200,
    "test": 108875
}

EXPECTED_DATES = {
    "train": ("2019-03-01", "2023-12-31"),
    "validation": ("2024-01-31", "2024-12-31"),
    "test": ("2025-01-31", "2025-12-31")
}

CHECKS = []
COMPARISONS = []
MISMATCH_EXAMPLES = []
SOURCE_WINDOWS = []


# ============================================================
# CHECK LOGGER
# ============================================================

def check(horizon, split, name, condition, detail=""):

    status = "PASS" if bool(condition) else "FAIL"

    CHECKS.append({
        "horizon": horizon,
        "split": split,
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {name}: {detail}")

    return status == "PASS"


# ============================================================
# LOAD AND VALIDATE MASTER
# ============================================================

def load_master():

    print("\nLoading final cleaned master dataset...")

    master = pd.read_csv(
        MASTER_PATH,
        usecols=(
            ["cell_id", "date", TARGET]
            + DYNAMIC_FEATURES
            + STATIC_FEATURES
        ),
        parse_dates=["date"]
    )

    master = master.sort_values(
        ["cell_id", "date"]
    ).reset_index(drop=True)

    if len(master) != 831025:
        raise ValueError("Unexpected master row count")

    if master["cell_id"].nunique() != 325:
        raise ValueError("Unexpected cell count")

    if master[["cell_id", "date"]].isna().any().any():
        raise ValueError("Missing master keys")

    if master.duplicated(["cell_id", "date"]).any():
        raise ValueError("Duplicate master keys")

    if not master[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid master target")

    if not np.isfinite(
        master[DYNAMIC_FEATURES + STATIC_FEATURES]
        .to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Invalid master feature values")

    dates = pd.date_range(
        "2019-01-01",
        "2025-12-31",
        freq="D"
    )

    cells = sorted(master["cell_id"].unique())

    expected_index = pd.MultiIndex.from_product(
        [cells, dates],
        names=["cell_id", "date"]
    )

    actual_index = pd.MultiIndex.from_frame(
        master[["cell_id", "date"]]
    )

    if not actual_index.equals(expected_index):
        raise ValueError("Incomplete master cell-date grid")

    cell_count = len(cells)
    day_count = len(dates)

    arrays = {}

    for feature in DYNAMIC_FEATURES + STATIC_FEATURES:

        arrays[feature] = (
            master[feature]
            .to_numpy(dtype=np.float64)
            .reshape(cell_count, day_count)
        )

    arrays[TARGET] = (
        master[TARGET]
        .to_numpy(dtype=np.int8)
        .reshape(cell_count, day_count)
    )

    print(f"Master rows: {len(master):,}")
    print(f"Cells: {cell_count}")
    print(f"Days per cell: {day_count}")
    print("[PASS] Complete daily master grid")

    return arrays, cells, dates


# ============================================================
# EXPECTED FEATURE SCHEMA
# ============================================================

def expected_feature_columns(horizon):

    lag = [
        f"{feature}_lag_{horizon}"
        for feature in DYNAMIC_FEATURES
    ]

    rolling = [
        f"{feature}_roll_{statistic}_{window}"
        for feature, statistics in ROLLING_CONFIG.items()
        for window in WINDOWS
        for statistic in statistics
    ]

    return (
        lag
        + rolling
        + CALENDAR_FEATURES
        + STATIC_FEATURES
    )


# ============================================================
# LOAD SPLIT KEYS
# ============================================================

def load_split_info(horizon, split, cells, dates, arrays):

    path = (
        MODEL_DIR
        / f"horizon_{horizon}d"
        / f"{split}.parquet"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    parquet = pq.ParquetFile(path)

    expected_columns = (
        METADATA
        + expected_feature_columns(horizon)
        + [TARGET]
    )

    actual_columns = parquet.schema_arrow.names

    if actual_columns != expected_columns:
        raise ValueError(
            f"Incorrect feature schema: {path}"
        )

    check(
        horizon, split,
        "Exact feature schema",
        True,
        "180 features + 6 metadata + 1 target"
    )

    keys = pd.read_parquet(
        path,
        columns=["cell_id", "date", TARGET]
    )

    keys["date"] = pd.to_datetime(keys["date"])

    if len(keys) != EXPECTED_ROWS[split]:
        raise ValueError("Unexpected split row count")

    if keys.duplicated(["cell_id", "date"]).any():
        raise ValueError("Duplicate split keys")

    cell_indices = pd.Index(cells).get_indexer(
        keys["cell_id"]
    )

    day_indices = dates.get_indexer(
        keys["date"]
    )

    if (cell_indices < 0).any():
        raise ValueError("Unknown cell ID")

    if (day_indices < 0).any():
        raise ValueError("Unknown target date")

    expected_start, expected_end = EXPECTED_DATES[split]

    expected_days = pd.date_range(
        expected_start,
        expected_end,
        freq="D"
    )

    actual_index = pd.MultiIndex.from_frame(
        keys[["cell_id", "date"]]
    ).sort_values()

    expected_index = pd.MultiIndex.from_product(
        [cells, expected_days],
        names=["cell_id", "date"]
    )

    if not actual_index.equals(expected_index):
        raise ValueError("Incorrect split cell-date coverage")

    expected_target = arrays[TARGET][
        cell_indices, day_indices
    ]

    if not np.array_equal(
        keys[TARGET].to_numpy(),
        expected_target
    ):
        raise ValueError("Target alignment error")

    origin_indices = day_indices - horizon

    earliest_indices = (
        origin_indices - max(WINDOWS) + 1
    )

    if (earliest_indices < 0).any():
        raise ValueError("Insufficient historical data")

    check(
        horizon, split,
        "Master key and target alignment",
        True,
        len(keys)
    )

    check(
        horizon, split,
        "Historical window availability",
        True,
        str(dates[earliest_indices.min()].date())
    )

    check(
        horizon, split,
        "Forecast origin before target",
        np.all(origin_indices < day_indices)
    )

    if split != "train":

        previous = (
            "train"
            if split == "validation"
            else "validation"
        )

        previous_end = pd.Timestamp(
            EXPECTED_DATES[previous][1]
        )

        first_origin = dates[origin_indices.min()]

        if not check(
            horizon, split,
            "Strict forecast boundary",
            first_origin > previous_end,
            f"{first_origin.date()} > {previous_end.date()}"
        ):
            raise ValueError("Forecast boundary violation")

    return {
        "path": path,
        "keys": keys,
        "cell_indices": cell_indices,
        "day_indices": day_indices,
        "origin_indices": origin_indices
    }


# ============================================================
# COMPARE ACTUAL AND EXPECTED VALUES
# ============================================================


def compare_values(
    horizon,
    split,
    feature,
    feature_type,
    actual,
    expected,
    info
):

    actual = np.asarray(actual, dtype=np.float64)

    expected = np.asarray(
        expected,
        dtype=np.float32
    ).astype(np.float64)

    if actual.shape != expected.shape:
        raise ValueError(
            f"Shape mismatch: {feature}"
        )

    finite = (
        np.isfinite(actual)
        & np.isfinite(expected)
    )

    # Original tolerance
    matches = finite & np.isclose(
        actual,
        expected,
        rtol=RTOL,
        atol=ATOL
    )

    # Near-zero numerical noise tolerance
    if feature.endswith("_roll_std_3"):

        numerical_noise = (
            finite
            & (np.abs(expected) <= 1e-12)
            & (np.abs(actual - expected) <= 2e-6)
        )

        matches = matches | numerical_noise

    mismatches = int((~matches).sum())

    differences = np.abs(actual - expected)

    max_error = (
        float(differences[finite].max())
        if finite.any()
        else np.nan
    )

    mean_error = (
        float(differences[finite].mean())
        if finite.any()
        else np.nan
    )

    COMPARISONS.append({
        "horizon": horizon,
        "split": split,
        "feature": feature,
        "feature_type": feature_type,
        "compared_values": len(actual),
        "matched_values": int(matches.sum()),
        "mismatched_values": mismatches,
        "max_absolute_error": max_error,
        "mean_absolute_error": mean_error,
        "status": "PASS" if mismatches == 0 else "FAIL"
    })

    if mismatches:

        print(
            f"[FAIL] {horizon}d | {split} | "
            f"{feature}: {mismatches:,} mismatches"
        )

        for i in np.flatnonzero(~matches)[:5]:

            row = info["keys"].iloc[i]

            MISMATCH_EXAMPLES.append({
                "horizon": horizon,
                "split": split,
                "feature": feature,
                "cell_id": row["cell_id"],
                "target_date": row["date"],
                "forecast_origin": (
                    row["date"]
                    - pd.Timedelta(days=horizon)
                ),
                "actual": actual[i],
                "expected": expected[i],
                "absolute_error": differences[i]
            })



# ============================================================
# INDEPENDENT ROLLING CALCULATIONS
# ============================================================

def calculate_rolling(values, window, statistic):

    # Each row represents one cell.
    # Windows are created along the time axis only.

    windows = sliding_window_view(
        values,
        window_shape=window,
        axis=1
    )

    if statistic == "mean":
        return np.mean(windows, axis=-1)

    if statistic == "min":
        return np.min(windows, axis=-1)

    if statistic == "max":
        return np.max(windows, axis=-1)

    if statistic == "sum":
        return np.sum(windows, axis=-1)

    if statistic == "std":

        # Pandas rolling.std uses sample standard
        # deviation by default (ddof=1).

        return np.std(
            windows,
            axis=-1,
            ddof=1
        )

    raise ValueError(
        f"Unknown statistic: {statistic}"
    )


# ============================================================
# SOURCE DATE AUDIT
# ============================================================

def record_source_window(
    horizon,
    split,
    feature,
    feature_type,
    window,
    info,
    dates
):

    latest = info["origin_indices"]

    earliest = latest - window + 1

    target_days = info["day_indices"]

    valid = bool(
        np.all(earliest >= 0)
        and np.all(latest < target_days)
        and np.all(target_days - latest == horizon)
        and np.all(latest - earliest + 1 == window)
    )

    SOURCE_WINDOWS.append({
        "horizon": horizon,
        "split": split,
        "feature": feature,
        "feature_type": feature_type,
        "window_days": window,
        "earliest_source_offset_days": (
            horizon + window - 1
        ),
        "latest_source_offset_days": horizon,
        "minimum_source_date": (
            dates[earliest.min()]
        ),
        "maximum_source_date": (
            dates[latest.max()]
        ),
        "status": "PASS" if valid else "FAIL"
    })


# ============================================================
# DYNAMIC FEATURE VALIDATION
# ============================================================

def validate_dynamic_features(
    horizon,
    split_info,
    arrays,
    dates
):

    print("\nValidating lag and rolling features...")

    for feature, statistics in ROLLING_CONFIG.items():

        print(f"Processing: {feature}")

        values = arrays[feature]

        lag_column = f"{feature}_lag_{horizon}"

        rolling_columns = [
            f"{feature}_roll_{statistic}_{window}"
            for window in WINDOWS
            for statistic in statistics
        ]

        columns = [lag_column] + rolling_columns

        # Load only one source variable's features
        # rather than all 180 features at once.

        actual_frames = {
            split: pd.read_parquet(
                info["path"],
                columns=columns
            )
            for split, info in split_info.items()
        }

        # ----------------------------------------------------
        # LAG FEATURES
        # ----------------------------------------------------

        for split, info in split_info.items():

            expected = values[
                info["cell_indices"],
                info["origin_indices"]
            ]

            compare_values(
                horizon,
                split,
                lag_column,
                "lag",
                actual_frames[split][lag_column],
                expected,
                info
            )

            record_source_window(
                horizon,
                split,
                lag_column,
                "lag",
                1,
                info,
                dates
            )

        # ----------------------------------------------------
        # ROLLING FEATURES
        # ----------------------------------------------------

        for window in WINDOWS:

            for statistic in statistics:

                column = (
                    f"{feature}_roll_{statistic}_{window}"
                )

                rolling = calculate_rolling(
                    values,
                    window,
                    statistic
                )

                for split, info in split_info.items():

                    # The first NumPy rolling value
                    # corresponds to day window - 1.

                    rolling_indices = (
                        info["origin_indices"]
                        - window + 1
                    )

                    expected = rolling[
                        info["cell_indices"],
                        rolling_indices
                    ]

                    compare_values(
                        horizon,
                        split,
                        column,
                        "rolling",
                        actual_frames[split][column],
                        expected,
                        info
                    )

                    record_source_window(
                        horizon,
                        split,
                        column,
                        "rolling",
                        window,
                        info,
                        dates
                    )

                del rolling

        del actual_frames

        gc.collect()

        print(f"[DONE] {feature}")


# ============================================================
# CALENDAR AND STATIC FEATURE VALIDATION
# ============================================================

def validate_calendar_static(
    horizon,
    split_info,
    arrays
):

    print("\nValidating calendar and static features...")

    for split, info in split_info.items():

        actual = pd.read_parquet(
            info["path"],
            columns=(
                CALENDAR_FEATURES + STATIC_FEATURES
            )
        )

        target_dates = pd.DatetimeIndex(
            info["keys"]["date"]
        )

        month = target_dates.month.to_numpy()

        day_of_year = (
            target_dates.dayofyear.to_numpy()
        )

        days_in_year = np.where(
            target_dates.is_leap_year,
            366,
            365
        )

        season = np.select(
            [
                np.isin(month, [12, 1, 2]),
                np.isin(month, [3, 4, 5]),
                np.isin(month, [6, 7, 8])
            ],
            [0, 1, 2],
            default=3
        )

        month_angle = (
            2 * np.pi * (month - 1) / 12
        )

        day_angle = (
            2 * np.pi
            * (day_of_year - 1)
            / days_in_year
        )

        expected_calendar = {
            "month": month,
            "day_of_year": day_of_year,
            "season": season,
            "month_sin": np.sin(month_angle),
            "month_cos": np.cos(month_angle),
            "day_of_year_sin": np.sin(day_angle),
            "day_of_year_cos": np.cos(day_angle)
        }

        for feature, expected in expected_calendar.items():

            compare_values(
                horizon,
                split,
                feature,
                "calendar",
                actual[feature],
                expected,
                info
            )

        for feature in STATIC_FEATURES:

            expected = arrays[feature][
                info["cell_indices"],
                info["day_indices"]
            ]

            compare_values(
                horizon,
                split,
                feature,
                "static",
                actual[feature],
                expected,
                info
            )

        print(f"[DONE] {split.upper()} calendar/static")

        del actual

        gc.collect()


# ============================================================
# SAVE REPORTS
# ============================================================

def save_reports():

    checks = pd.DataFrame(CHECKS)

    comparisons = pd.DataFrame(COMPARISONS)

    windows = pd.DataFrame(SOURCE_WINDOWS)

    examples = pd.DataFrame(
        MISMATCH_EXAMPLES,
        columns=[
            "horizon",
            "split",
            "feature",
            "cell_id",
            "target_date",
            "forecast_origin",
            "actual",
            "expected",
            "absolute_error"
        ]
    )

    checks.to_csv(
        OUTPUT_DIR / "leakage_validation_checks.csv",
        index=False
    )

    comparisons.to_csv(
        OUTPUT_DIR / "feature_value_comparison.csv",
        index=False
    )

    windows.to_csv(
        OUTPUT_DIR / "source_date_window_audit.csv",
        index=False
    )

    examples.to_csv(
        OUTPUT_DIR / "mismatch_examples.csv",
        index=False
    )

    if comparisons.empty:
        return False

    summary = (
        comparisons.groupby(
            ["horizon", "split", "feature_type"]
        )
        .agg(
            feature_count=("feature", "count"),
            compared_values=("compared_values", "sum"),
            matched_values=("matched_values", "sum"),
            mismatched_values=("mismatched_values", "sum"),
            max_absolute_error=("max_absolute_error", "max")
        )
        .reset_index()
    )

    summary["status"] = np.where(
        summary["mismatched_values"] == 0,
        "PASS",
        "FAIL"
    )

    summary.to_csv(
        OUTPUT_DIR / "leakage_validation_summary.csv",
        index=False
    )

    failed_features = comparisons[
        comparisons["status"] == "FAIL"
    ]

    failed_features.to_csv(
        OUTPUT_DIR / "failed_features.csv",
        index=False
    )

    total_values = int(
        comparisons["compared_values"].sum()
    )

    total_mismatches = int(
        comparisons["mismatched_values"].sum()
    )

    expected_values = (
        len(HORIZONS)
        * sum(EXPECTED_ROWS.values())
        * 180
    )

    complete = (
        len(comparisons) == 2700
        and len(windows) == 2580
        and total_values == expected_values
        and not comparisons.duplicated(
            ["horizon", "split", "feature"]
        ).any()
    )

    checks_passed = checks["status"].eq("PASS").all()

    windows_passed = windows["status"].eq("PASS").all()

    passed = bool(
        complete
        and checks_passed
        and windows_passed
        and total_mismatches == 0
    )

    print("\n" + "=" * 70)
    print("FINAL LEAKAGE VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Feature comparisons: {len(comparisons):,}/2,700")
    print(f"Source window checks: {len(windows):,}/2,580")
    print(f"Compared values: {total_values:,}")
    print(f"Expected values: {expected_values:,}")
    print(f"Mismatched values: {total_mismatches:,}")
    print(f"Failed features: {len(failed_features):,}")

    print(
        f"Failed structural checks: "
        f"{checks['status'].eq('FAIL').sum()}"
    )

    print(
        f"Failed source window checks: "
        f"{windows['status'].eq('FAIL').sum()}"
    )

    print(f"\nReports saved to:\n{OUTPUT_DIR}")

    if passed:

        print(
            "\nALL FEATURE VALUE AND TEMPORAL "
            "LEAKAGE CHECKS PASSED"
        )

    else:

        print("\nLEAKAGE VALIDATION FAILED")

    return passed


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 70)
    print("POST-FE INDEPENDENT LEAKAGE VALIDATION")
    print("=" * 70)

    arrays, cells, dates = load_master()

    for horizon in HORIZONS:

        print("\n" + "=" * 70)
        print(f"HORIZON: {horizon} DAYS")
        print("=" * 70)

        try:

            split_info = {
                split: load_split_info(
                    horizon,
                    split,
                    cells,
                    dates,
                    arrays
                )
                for split in SPLITS
            }

            validate_dynamic_features(
                horizon,
                split_info,
                arrays,
                dates
            )

            validate_calendar_static(
                horizon,
                split_info,
                arrays
            )

            check(
                horizon,
                "all",
                "Horizon validation completed",
                True
            )

            del split_info

        except Exception as exc:

            check(
                horizon,
                "all",
                "Horizon validation completed",
                False,
                repr(exc)
            )

        gc.collect()

    passed = save_reports()

    elapsed = time.perf_counter() - start_time

    print(f"\nElapsed time: {elapsed / 60:.2f} minutes")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
