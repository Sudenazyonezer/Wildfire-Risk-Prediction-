
"""
Analyze alternative calibration and threshold validation protocols.

No predictive model training.
No sampling.
No calibration fitting.
No threshold optimization.
No test dataset access.
No modification of model-ready datasets.
"""

from pathlib import Path
from itertools import combinations
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from model_config import (
    HORIZONS,
    MODEL_READY_DIR,
    MODELING_DIR,
    TARGET_COLUMN,
    EXPECTED_CELL_COUNT,
    EXPECTED_SPLIT_ROWS,
    EXPECTED_POSITIVE_COUNTS,
)


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = (
    MODELING_DIR
    / "Pipeline_Validation"
    / "Calibration_Split_Analysis"
)

TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

VALIDATION_START = pd.Timestamp("2024-01-31")
VALIDATION_END = pd.Timestamp("2024-12-31")

TRAIN_END = pd.Timestamp("2023-12-31")

MAX_HORIZON = max(HORIZONS)

MIN_POSITIVE_SAMPLES = 1000
MIN_NEGATIVE_SAMPLES = 1000

PROTOCOLS = {
    "A": {
        "description": "Three-stage validation",
        "model_selection_source": "validation",
        "periods": {
            "model_selection": (
                "2024-01-31",
                "2024-06-30",
            ),
            "calibration": (
                "2024-07-31",
                "2024-09-30",
            ),
            "threshold_validation": (
                "2024-10-31",
                "2024-12-31",
            ),
        },
    },
    "B": {
        "description": "Extended calibration period",
        "model_selection_source": "validation",
        "periods": {
            "model_selection": (
                "2024-01-31",
                "2024-04-30",
            ),
            "calibration": (
                "2024-05-31",
                "2024-09-30",
            ),
            "threshold_validation": (
                "2024-10-31",
                "2024-12-31",
            ),
        },
    },
    "C": {
        "description": "Temporal CV model selection",
        "model_selection_source": "temporal_cv",
        "periods": {
            "calibration": (
                "2024-01-31",
                "2024-07-31",
            ),
            "threshold_validation": (
                "2024-08-31",
                "2024-12-31",
            ),
        },
    },
}

PERIOD_ORDER = [
    "model_selection",
    "calibration",
    "threshold_validation",
    "gap",
]

COLORS = {
    "model_selection": "#4C78A8",
    "calibration": "#9467BD",
    "threshold_validation": "#E3A34F",
    "gap": "#BDBDBD",
}

CHECKS = []


# ============================================================
# UTILITIES
# ============================================================

def create_directories():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def add_check(name, passed, horizon=None,
              protocol=None, details=""):

    CHECKS.append({
        "check": name,
        "horizon": horizon,
        "protocol": protocol,
        "status": "PASS" if bool(passed) else "FAIL",
        "details": str(details),
    })


def safe_divide(a, b):
    return float(a / b) if b else np.nan


def get_season(month):
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def save_figure(fig, filename):
    fig.savefig(
        FIGURE_DIR / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


# ============================================================
# VALIDATION DATA LOADING
# ============================================================

def load_validation_metadata(horizon):

    path = (
        MODEL_READY_DIR
        / f"horizon_{horizon}d"
        / "validation.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    # Read only metadata and target.
    # No engineered features are required.

    df = pd.read_parquet(
        path,
        columns=[
            "cell_id",
            "date",
            TARGET_COLUMN,
        ],
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise",
    )

    df = df.sort_values(
        ["cell_id", "date"]
    ).reset_index(drop=True)

    expected_dates = pd.date_range(
        VALIDATION_START,
        VALIDATION_END,
        freq="D",
    )

    daily_counts = df.groupby("date").size()

    cell_date_counts = (
        df.groupby("cell_id")["date"].nunique()
    )

    expected_rows = EXPECTED_SPLIT_ROWS["validation"]

    expected_positive = (
        EXPECTED_POSITIVE_COUNTS["validation"]
    )

    conditions = {
        "expected_validation_rows":
            len(df) == expected_rows,

        "no_missing_values":
            not df.isna().any().any(),

        "no_duplicate_cell_dates":
            not df.duplicated(
                ["cell_id", "date"]
            ).any(),

        "binary_target":
            set(df[TARGET_COLUMN].unique()) == {0, 1},

        "expected_positive_count":
            int(df[TARGET_COLUMN].sum())
            == expected_positive,

        "expected_cell_count":
            df["cell_id"].nunique()
            == EXPECTED_CELL_COUNT,

        "expected_date_range":
            df["date"].min() == VALIDATION_START
            and df["date"].max() == VALIDATION_END,

        "complete_daily_dates":
            pd.DatetimeIndex(
                daily_counts.index
            ).equals(expected_dates),

        "complete_daily_cell_coverage":
            bool(
                (daily_counts == EXPECTED_CELL_COUNT)
                .all()
            ),

        "complete_cell_date_coverage":
            bool(
                (
                    cell_date_counts
                    == len(expected_dates)
                ).all()
            ),

        "normalized_dates":
            bool(
                df["date"].eq(
                    df["date"].dt.normalize()
                ).all()
            ),
    }

    for name, passed in conditions.items():
        add_check(name, passed, horizon=horizon)

    if not all(conditions.values()):
        raise ValueError(
            f"Invalid validation dataset: H{horizon}"
        )

    df["forecast_origin"] = (
        df["date"]
        - pd.to_timedelta(horizon, unit="D")
    )

    df["month"] = df["date"].dt.month

    df["season"] = (
        df["month"].map(get_season)
    )

    return df


# ============================================================
# PERIOD ASSIGNMENT
# ============================================================

def assign_periods(df, protocol_name, horizon):

    result = df.copy()

    result["period"] = "gap"

    membership = np.zeros(
        len(result),
        dtype=np.int8,
    )

    protocol = PROTOCOLS[protocol_name]

    for period, dates in protocol["periods"].items():

        start = pd.Timestamp(dates[0])
        end = pd.Timestamp(dates[1])

        valid_range = (
            VALIDATION_START <= start <= end
            <= VALIDATION_END
        )

        add_check(
            f"{period}_date_range",
            valid_range,
            horizon,
            protocol_name,
        )

        if not valid_range:
            raise ValueError(
                f"Invalid period: {period}"
            )

        mask = result["date"].between(start, end)

        membership += mask.to_numpy(
            dtype=np.int8
        )

        result.loc[mask, "period"] = period

    no_overlap = bool((membership <= 1).all())

    add_check(
        "no_period_overlap",
        no_overlap,
        horizon,
        protocol_name,
    )

    if not no_overlap:
        raise ValueError(
            f"Overlapping periods: {protocol_name}"
        )

    add_check(
        "all_rows_assigned",
        result["period"].notna().all()
        and len(result) == len(df),
        horizon,
        protocol_name,
    )

    return result


# ============================================================
# TEMPORAL CHECKS
# ============================================================

def validate_temporal_boundaries(
    df,
    horizon,
    protocol_name,
):

    periods = PROTOCOLS[protocol_name]["periods"]

    ordered_periods = sorted(
        periods.items(),
        key=lambda item: pd.Timestamp(item[1][0]),
    )

    previous_end = TRAIN_END
    previous_name = "training"

    rows = []

    for period, dates in ordered_periods:

        start = pd.Timestamp(dates[0])
        end = pd.Timestamp(dates[1])

        first_origin = (
            start - pd.Timedelta(days=horizon)
        )

        last_origin = (
            end - pd.Timedelta(days=horizon)
        )

        gap_days = (
            start - previous_end
        ).days - 1

        origin_margin = (
            first_origin - previous_end
        ).days

        strict_origin_valid = (
            first_origin > previous_end
        )

        common_gap_valid = (
            gap_days >= MAX_HORIZON
        )

        subset = df.loc[
            df["period"] == period
        ]

        actual_origin_valid = (
            len(subset) > 0
            and subset["forecast_origin"].min()
            == first_origin
            and subset["forecast_origin"].max()
            == last_origin
            and bool(
                (
                    subset["forecast_origin"]
                    > previous_end
                ).all()
            )
        )

        add_check(
            f"{period}_strict_forecast_origin",
            strict_origin_valid,
            horizon,
            protocol_name,
        )

        add_check(
            f"{period}_common_gap",
            common_gap_valid,
            horizon,
            protocol_name,
            details=f"Gap days: {gap_days}",
        )

        add_check(
            f"{period}_actual_origin_dates",
            actual_origin_valid,
            horizon,
            protocol_name,
        )

        rows.append({
            "horizon": horizon,
            "protocol": protocol_name,
            "previous_period": previous_name,
            "previous_end": previous_end,
            "current_period": period,
            "current_start": start,
            "current_end": end,
            "first_forecast_origin": first_origin,
            "last_forecast_origin": last_origin,
            "gap_days": gap_days,
            "origin_margin_days": origin_margin,
            "strict_origin_valid": strict_origin_valid,
            "common_gap_valid": common_gap_valid,
            "actual_origin_valid": actual_origin_valid,
        })

        previous_end = end
        previous_name = period

    return rows


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def summarize_periods(df, horizon, protocol_name):

    rows = []

    for period in PERIOD_ORDER:

        subset = df.loc[
            df["period"] == period
        ]

        if subset.empty:
            continue

        total = len(subset)

        positive = int(
            subset[TARGET_COLUMN].sum()
        )

        negative = total - positive

        positive_cells = subset.loc[
            subset[TARGET_COLUMN] == 1,
            "cell_id",
        ].nunique()

        unique_cells = subset["cell_id"].nunique()

        unique_days = subset["date"].nunique()

        positive_days = subset.loc[
            subset[TARGET_COLUMN] == 1,
            "date",
        ].nunique()

        enough_samples = (
            positive >= MIN_POSITIVE_SAMPLES
            and negative >= MIN_NEGATIVE_SAMPLES
        )

        row = {
            "horizon": horizon,
            "protocol": protocol_name,
            "period": period,
            "start_date": subset["date"].min(),
            "end_date": subset["date"].max(),
            "unique_days": unique_days,
            "total_rows": total,
            "positive_rows": positive,
            "negative_rows": negative,
            "positive_rate": safe_divide(
                positive, total
            ),
            "positive_percentage": (
                100 * safe_divide(positive, total)
            ),
            "imbalance_ratio": safe_divide(
                negative, positive
            ),
            "unique_cells": unique_cells,
            "positive_cells": positive_cells,
            "positive_cell_coverage": safe_divide(
                positive_cells, unique_cells
            ),
            "positive_days": positive_days,
            "positive_day_coverage": safe_divide(
                positive_days, unique_days
            ),
            "validation_utilization": safe_divide(
                total, len(df)
            ),
            "both_classes_present":
                positive > 0 and negative > 0,
            "minimum_sample_guideline":
                enough_samples,
        }

        rows.append(row)

        add_check(
            f"{period}_complete_grid",
            total == unique_days * EXPECTED_CELL_COUNT
            and unique_cells == EXPECTED_CELL_COUNT,
            horizon,
            protocol_name,
        )

        if period != "gap":

            add_check(
                f"{period}_both_classes",
                positive > 0 and negative > 0,
                horizon,
                protocol_name,
            )

            add_check(
                f"{period}_minimum_sample_guideline",
                enough_samples,
                horizon,
                protocol_name,
                details=(
                    f"Positive={positive}, "
                    f"negative={negative}"
                ),
            )

    add_check(
        "period_row_conservation",
        sum(r["total_rows"] for r in rows)
        == len(df),
        horizon,
        protocol_name,
    )

    add_check(
        "period_target_conservation",
        sum(r["positive_rows"] for r in rows)
        == int(df[TARGET_COLUMN].sum()),
        horizon,
        protocol_name,
    )

    return rows


# ============================================================
# MONTHLY AND SEASONAL DISTRIBUTIONS
# ============================================================

def summarize_groups(
    df,
    horizon,
    protocol_name,
    group_column,
):

    result = (
        df.groupby(
            ["period", group_column],
            observed=True,
        )[TARGET_COLUMN]
        .agg(
            total_rows="size",
            positive_rows="sum",
        )
        .reset_index()
    )

    result["negative_rows"] = (
        result["total_rows"]
        - result["positive_rows"]
    )

    result["positive_rate"] = (
        result["positive_rows"]
        / result["total_rows"]
    )

    result["positive_percentage"] = (
        result["positive_rate"] * 100
    )

    result["horizon"] = horizon
    result["protocol"] = protocol_name

    return result


# ============================================================
# DISTRIBUTION DIFFERENCES
# ============================================================

def jensen_shannon_divergence(p, q):

    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    p = p / p.sum()
    q = q / q.sum()

    midpoint = (p + q) / 2

    p_mask = p > 0
    q_mask = q > 0

    kl_p = np.sum(
        p[p_mask]
        * np.log2(
            p[p_mask] / midpoint[p_mask]
        )
    )

    kl_q = np.sum(
        q[q_mask]
        * np.log2(
            q[q_mask] / midpoint[q_mask]
        )
    )

    return float((kl_p + kl_q) / 2)


def compare_period_distributions(
    df,
    horizon,
    protocol_name,
):

    rows = []

    periods = list(
        PROTOCOLS[protocol_name]["periods"]
    )

    for first, second in combinations(periods, 2):

        a = df.loc[df["period"] == first]
        b = df.loc[df["period"] == second]

        rate_a = float(a[TARGET_COLUMN].mean())
        rate_b = float(b[TARGET_COLUMN].mean())

        seasons = [
            "Winter",
            "Spring",
            "Summer",
            "Autumn",
        ]

        season_a = (
            a["season"]
            .value_counts(normalize=True)
            .reindex(seasons, fill_value=0)
            .to_numpy()
        )

        season_b = (
            b["season"]
            .value_counts(normalize=True)
            .reindex(seasons, fill_value=0)
            .to_numpy()
        )

        positive_cells_a = set(
            a.loc[
                a[TARGET_COLUMN] == 1,
                "cell_id",
            ]
        )

        positive_cells_b = set(
            b.loc[
                b[TARGET_COLUMN] == 1,
                "cell_id",
            ]
        )

        intersection = (
            positive_cells_a & positive_cells_b
        )

        union = (
            positive_cells_a | positive_cells_b
        )

        rows.append({
            "horizon": horizon,
            "protocol": protocol_name,
            "period_a": first,
            "period_b": second,
            "positive_rate_a": rate_a,
            "positive_rate_b": rate_b,
            "absolute_rate_difference": abs(
                rate_a - rate_b
            ),
            "difference_percentage_points": (
                abs(rate_a - rate_b) * 100
            ),
            "positive_rate_ratio_b_to_a":
                safe_divide(rate_b, rate_a),
            "target_js_divergence":
                jensen_shannon_divergence(
                    [1 - rate_a, rate_a],
                    [1 - rate_b, rate_b],
                ),
            "season_js_divergence":
                jensen_shannon_divergence(
                    season_a,
                    season_b,
                ),
            "positive_cell_jaccard":
                safe_divide(
                    len(intersection),
                    len(union),
                ),
        })

    return rows


# ============================================================
# CROSS-HORIZON TARGET CONSISTENCY
# ============================================================

def compare_horizon_targets(
    reference,
    current,
    reference_horizon,
    current_horizon,
):

    same_keys = reference[
        ["cell_id", "date"]
    ].equals(
        current[["cell_id", "date"]]
    )

    same_targets = reference[
        TARGET_COLUMN
    ].equals(
        current[TARGET_COLUMN]
    )

    add_check(
        "cross_horizon_cell_date_consistency",
        same_keys,
        current_horizon,
        details=f"Reference H{reference_horizon}",
    )

    add_check(
        "cross_horizon_target_consistency",
        same_keys and same_targets,
        current_horizon,
        details=f"Reference H{reference_horizon}",
    )

    if same_keys:

        mismatches = int(
            (
                reference[TARGET_COLUMN].to_numpy()
                != current[TARGET_COLUMN].to_numpy()
            ).sum()
        )

    else:
        mismatches = None

    return {
        "reference_horizon": reference_horizon,
        "compared_horizon": current_horizon,
        "reference_rows": len(reference),
        "compared_rows": len(current),
        "same_cell_date_keys": same_keys,
        "same_target_values": same_targets,
        "target_mismatches": mismatches,
    }


# ============================================================
# PROTOCOL SUMMARY
# ============================================================

def build_protocol_summary(
    period_summary,
    distribution_summary,
    temporal_summary,
):

    rows = []

    for horizon in HORIZONS:

        for protocol in PROTOCOLS:

            subset = period_summary.loc[
                (period_summary["horizon"] == horizon)
                & (
                    period_summary["protocol"]
                    == protocol
                )
            ]

            cal = subset.loc[
                subset["period"] == "calibration"
            ].iloc[0]

            threshold = subset.loc[
                subset["period"]
                == "threshold_validation"
            ].iloc[0]

            gap = subset.loc[
                subset["period"] == "gap"
            ]

            model_selection = subset.loc[
                subset["period"] == "model_selection"
            ]

            comparison = distribution_summary.loc[
                (
                    distribution_summary["horizon"]
                    == horizon
                )
                & (
                    distribution_summary["protocol"]
                    == protocol
                )
                & (
                    distribution_summary["period_a"]
                    == "calibration"
                )
                & (
                    distribution_summary["period_b"]
                    == "threshold_validation"
                )
            ].iloc[0]

            temporal = temporal_summary.loc[
                (
                    temporal_summary["horizon"]
                    == horizon
                )
                & (
                    temporal_summary["protocol"]
                    == protocol
                )
            ]

            total = int(subset["total_rows"].sum())

            gap_rows = int(gap["total_rows"].sum())

            rows.append({
                "horizon": horizon,
                "protocol": protocol,
                "description":
                    PROTOCOLS[protocol]["description"],
                "model_selection_source":
                    PROTOCOLS[protocol][
                        "model_selection_source"
                    ],
                "model_selection_rows": int(
                    model_selection["total_rows"].sum()
                ),
                "calibration_rows":
                    int(cal["total_rows"]),
                "calibration_positive":
                    int(cal["positive_rows"]),
                "calibration_negative":
                    int(cal["negative_rows"]),
                "calibration_positive_percentage":
                    cal["positive_percentage"],
                "threshold_rows":
                    int(threshold["total_rows"]),
                "threshold_positive":
                    int(threshold["positive_rows"]),
                "threshold_negative":
                    int(threshold["negative_rows"]),
                "threshold_positive_percentage":
                    threshold["positive_percentage"],
                "gap_rows": gap_rows,
                "gap_positive_rows": int(
                    gap["positive_rows"].sum()
                ),
                "used_validation_rows":
                    total - gap_rows,
                "validation_utilization_percentage":
                    100 * (total - gap_rows) / total,
                "calibration_threshold_rate_gap_pp":
                    comparison[
                        "difference_percentage_points"
                    ],
                "target_js_divergence":
                    comparison["target_js_divergence"],
                "season_js_divergence":
                    comparison["season_js_divergence"],
                "positive_cell_jaccard":
                    comparison["positive_cell_jaccard"],
                "minimum_sample_guideline": bool(
                    cal["minimum_sample_guideline"]
                    and threshold[
                        "minimum_sample_guideline"
                    ]
                ),
                "all_temporal_checks_pass": bool(
                    temporal[
                        [
                            "strict_origin_valid",
                            "common_gap_valid",
                            "actual_origin_valid",
                        ]
                    ].all().all()
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# FIGURES
# ============================================================

def plot_protocol_sizes(period_summary, horizon):

    data = period_summary.loc[
        period_summary["horizon"] == horizon
    ]

    pivot = (
        data.pivot(
            index="protocol",
            columns="period",
            values="total_rows",
        )
        .reindex(
            index=list(PROTOCOLS),
            columns=PERIOD_ORDER,
        )
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    bottom = np.zeros(len(pivot))

    for period in PERIOD_ORDER:

        values = pivot[period].to_numpy()

        bars = ax.bar(
            pivot.index,
            values,
            bottom=bottom,
            color=COLORS[period],
            label=period.replace("_", " ").title(),
        )

        for bar, value, base in zip(
            bars, values, bottom
        ):
            if value > 0:
                ax.text(
                    bar.get_x()
                    + bar.get_width() / 2,
                    base + value / 2,
                    f"{int(value):,}",
                    ha="center",
                    va="center",
                    fontsize=9,
                )

        bottom += values

    ax.set_title(
        "Validation Data Allocation by Protocol"
    )

    ax.set_xlabel("Protocol")
    ax.set_ylabel("Number of cell-days")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "01_protocol_data_allocation.png",
    )


def plot_class_rates(period_summary, horizon):

    data = period_summary.loc[
        (period_summary["horizon"] == horizon)
        & (period_summary["period"] != "gap")
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(PROTOCOLS))
    width = 0.23

    for i, period in enumerate(PERIOD_ORDER[:3]):

        subset = (
            data.loc[data["period"] == period]
            .set_index("protocol")
            .reindex(list(PROTOCOLS))
        )

        values = subset[
            "positive_percentage"
        ].to_numpy()

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=period.replace("_", " ").title(),
            color=COLORS[period],
        )

        for bar, value in zip(bars, values):

            if np.isfinite(value):
                ax.text(
                    bar.get_x()
                    + bar.get_width() / 2,
                    value + 0.25,
                    f"{value:.1f}%",
                    ha="center",
                    fontsize=9,
                )

    ax.set_xticks(x, list(PROTOCOLS))

    ax.set_ylabel("Positive class (%)")
    ax.set_xlabel("Protocol")
    ax.set_title("Class Prevalence Across Periods")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "02_protocol_class_distribution.png",
    )


def plot_monthly_rates(reference):

    monthly = (
        reference.groupby("month")[TARGET_COLUMN]
        .agg(
            total="size",
            positive="sum",
        )
        .reset_index()
    )

    monthly["rate"] = (
        monthly["positive"]
        / monthly["total"]
        * 100
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    bars = ax.bar(
        monthly["month"],
        monthly["rate"],
        color="#4C78A8",
    )

    for bar, value in zip(
        bars, monthly["rate"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.3,
            f"{value:.1f}%",
            ha="center",
            fontsize=8,
        )

    overall = (
        reference[TARGET_COLUMN].mean() * 100
    )

    ax.axhline(
        overall,
        color="#D95F02",
        linestyle="--",
        label=f"Overall: {overall:.2f}%",
    )

    ax.set_xticks(
        range(1, 13),
        [
            "Jan", "Feb", "Mar", "Apr",
            "May", "Jun", "Jul", "Aug",
            "Sep", "Oct", "Nov", "Dec",
        ],
    )

    ax.set_ylabel("Positive cell-days (%)")
    ax.set_title("2024 Monthly Fire Detection Rates")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "03_monthly_fire_detection_rates.png",
    )


def plot_protocol_shift(protocol_summary, horizon):

    data = (
        protocol_summary.loc[
            protocol_summary["horizon"] == horizon
        ]
        .set_index("protocol")
        .reindex(list(PROTOCOLS))
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    values = data[
        "calibration_threshold_rate_gap_pp"
    ]

    bars = ax.bar(
        data.index,
        values,
        color="#9375B5",
    )

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.1,
            f"{value:.2f}",
            ha="center",
        )

    ax.set_title(
        "Calibration–Threshold Prevalence Difference"
    )

    ax.set_ylabel("Absolute difference (percentage points)")
    ax.set_xlabel("Protocol")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "04_calibration_threshold_distribution_shift.png",
    )


def plot_protocol_timelines(reference):

    fig, ax = plt.subplots(figsize=(13, 4))

    for i, (name, protocol) in enumerate(
        PROTOCOLS.items()
    ):

        total_days = (
            VALIDATION_END - VALIDATION_START
        ).days + 1

        ax.barh(
            i,
            total_days,
            left=0,
            color=COLORS["gap"],
            height=0.55,
        )

        for period, dates in (
            protocol["periods"].items()
        ):

            start = pd.Timestamp(dates[0])
            end = pd.Timestamp(dates[1])

            left = (
                start - VALIDATION_START
            ).days

            duration = (end - start).days + 1

            ax.barh(
                i,
                duration,
                left=left,
                color=COLORS[period],
                height=0.55,
            )

            ax.text(
                left + duration / 2,
                i,
                period.replace("_", " ").title(),
                ha="center",
                va="center",
                fontsize=8,
                color="white",
            )

    month_dates = pd.date_range(
        "2024-02-01",
        "2024-12-01",
        freq="MS",
    )

    ax.set_xticks(
        [
            (date - VALIDATION_START).days
            for date in month_dates
        ],
        [
            date.strftime("%b")
            for date in month_dates
        ],
    )

    ax.set_yticks(
        range(len(PROTOCOLS)),
        list(PROTOCOLS),
    )

    ax.invert_yaxis()
    ax.set_xlabel("2024")
    ax.set_ylabel("Protocol")

    ax.set_title(
        "Alternative Calibration Protocol Timelines"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "05_protocol_timelines.png",
    )


def plot_positive_cell_coverage(
    period_summary,
    horizon,
):

    data = period_summary.loc[
        (period_summary["horizon"] == horizon)
        & period_summary["period"].isin([
            "calibration",
            "threshold_validation",
        ])
    ]

    pivot = (
        data.pivot(
            index="protocol",
            columns="period",
            values="positive_cells",
        )
        .reindex(list(PROTOCOLS))
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(pivot))
    width = 0.35

    for i, period in enumerate([
        "calibration",
        "threshold_validation",
    ]):

        values = pivot[period].to_numpy()

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=period.replace("_", " ").title(),
            color=COLORS[period],
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x()
                + bar.get_width() / 2,
                value + 2,
                f"{int(value)}",
                ha="center",
                fontsize=9,
            )

    ax.set_xticks(x, pivot.index)

    ax.set_ylim(
        0,
        EXPECTED_CELL_COUNT * 1.12,
    )

    ax.axhline(
        EXPECTED_CELL_COUNT,
        linestyle="--",
        color="gray",
        label="Total grid cells",
    )

    ax.set_title("Spatial Coverage of Positive Samples")
    ax.set_ylabel("Cells with at least one positive day")
    ax.set_xlabel("Protocol")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "06_positive_cell_coverage.png",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.perf_counter()

    CHECKS.clear()

    create_directories()

    print("=" * 80)
    print("CALIBRATION SPLIT ANALYSIS")
    print("=" * 80)

    print("\nHorizons:", HORIZONS)
    print("Protocols:", list(PROTOCOLS))
    print("Maximum horizon:", MAX_HORIZON)

    print("\nNo model training.")
    print("No test dataset access.")
    print("No dataset modification.")

    period_rows = []
    temporal_rows = []
    monthly_tables = []
    seasonal_tables = []
    distribution_rows = []
    consistency_rows = []

    reference = None
    reference_horizon = None

    for horizon in HORIZONS:

        print("\n" + "=" * 80)
        print(f"HORIZON: {horizon} DAYS")
        print("=" * 80)

        df = load_validation_metadata(horizon)

        print(f"Validation rows: {len(df):,}")
        print(
            "Positive rows:",
            f"{int(df[TARGET_COLUMN].sum()):,}",
        )

        print(
            "Positive rate:",
            f"{df[TARGET_COLUMN].mean():.4%}",
        )

        if reference is None:

            reference = df.copy()
            reference_horizon = horizon

        else:

            consistency_rows.append(
                compare_horizon_targets(
                    reference,
                    df,
                    reference_horizon,
                    horizon,
                )
            )

        for protocol_name in PROTOCOLS:

            print(
                f"\nProtocol {protocol_name}: "
                f"{PROTOCOLS[protocol_name]['description']}"
            )

            assigned = assign_periods(
                df,
                protocol_name,
                horizon,
            )

            temporal_rows.extend(
                validate_temporal_boundaries(
                    assigned,
                    horizon,
                    protocol_name,
                )
            )

            summary = summarize_periods(
                assigned,
                horizon,
                protocol_name,
            )

            period_rows.extend(summary)

            monthly_tables.append(
                summarize_groups(
                    assigned,
                    horizon,
                    protocol_name,
                    "month",
                )
            )

            seasonal_tables.append(
                summarize_groups(
                    assigned,
                    horizon,
                    protocol_name,
                    "season",
                )
            )

            distribution_rows.extend(
                compare_period_distributions(
                    assigned,
                    horizon,
                    protocol_name,
                )
            )

            display = pd.DataFrame(summary)[[
                "period",
                "unique_days",
                "total_rows",
                "positive_rows",
                "negative_rows",
                "positive_percentage",
                "positive_cells",
            ]]

            print(
                display.to_string(
                    index=False,
                    float_format=lambda x: f"{x:.4f}",
                )
            )

    period_summary = pd.DataFrame(period_rows)

    temporal_summary = pd.DataFrame(temporal_rows)

    monthly_summary = pd.concat(
        monthly_tables,
        ignore_index=True,
    )

    seasonal_summary = pd.concat(
        seasonal_tables,
        ignore_index=True,
    )

    distribution_summary = pd.DataFrame(
        distribution_rows
    )

    consistency_summary = pd.DataFrame(
        consistency_rows
    )

    protocol_summary = build_protocol_summary(
        period_summary,
        distribution_summary,
        temporal_summary,
    )

    checks = pd.DataFrame(CHECKS)

    failed_checks = checks.loc[
        checks["status"] == "FAIL"
    ].copy()

    # --------------------------------------------------------
    # SAVE TABLES
    # --------------------------------------------------------

    tables = {
        "period_summary.csv":
            period_summary,

        "monthly_distribution.csv":
            monthly_summary,

        "seasonal_distribution.csv":
            seasonal_summary,

        "temporal_boundary_checks.csv":
            temporal_summary,

        "distribution_comparison.csv":
            distribution_summary,

        "cross_horizon_consistency.csv":
            consistency_summary,

        "protocol_comparison.csv":
            protocol_summary,

        "validation_checks.csv":
            checks,

        "failed_checks.csv":
            failed_checks,
    }

    for filename, table in tables.items():

        table.to_csv(
            TABLE_DIR / filename,
            index=False,
        )

    # --------------------------------------------------------
    # SAVE FIGURES
    # --------------------------------------------------------

    # All horizons share the same target dates.
    # Use one reference horizon to avoid duplicate figures.
    # Cross-horizon consistency is checked separately.

    plot_protocol_sizes(
        period_summary,
        reference_horizon,
    )

    plot_class_rates(
        period_summary,
        reference_horizon,
    )

    plot_monthly_rates(reference)

    plot_protocol_shift(
        protocol_summary,
        reference_horizon,
    )

    plot_protocol_timelines(reference)

    plot_positive_cell_coverage(
        period_summary,
        reference_horizon,
    )

    elapsed = time.perf_counter() - start_time

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary = {
        "horizons": list(HORIZONS),
        "protocols": list(PROTOCOLS),
        "horizon_protocol_combinations":
            len(HORIZONS) * len(PROTOCOLS),
        "total_checks": len(checks),
        "passed_checks": int(
            (checks["status"] == "PASS").sum()
        ),
        "failed_checks": len(failed_checks),
        "minimum_positive_sample_guideline":
            MIN_POSITIVE_SAMPLES,
        "minimum_negative_sample_guideline":
            MIN_NEGATIVE_SAMPLES,
        "csv_reports_generated": len(tables),
        "png_figures_generated": 6,
        "reference_plot_horizon":
            reference_horizon,
        "models_trained": 0,
        "sampling_operations": 0,
        "calibration_models_fitted": 0,
        "threshold_optimizations": 0,
        "test_datasets_accessed": 0,
        "datasets_modified": 0,
        "selected_protocol": None,
        "elapsed_seconds": round(elapsed, 3),
    }

    with open(
        OUTPUT_DIR / "analysis_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 80)
    print("FINAL PROTOCOL COMPARISON")
    print("=" * 80)

    display_columns = [
        "protocol",
        "model_selection_rows",
        "calibration_rows",
        "calibration_positive",
        "calibration_positive_percentage",
        "threshold_rows",
        "threshold_positive",
        "threshold_positive_percentage",
        "gap_rows",
        "validation_utilization_percentage",
        "calibration_threshold_rate_gap_pp",
        "positive_cell_jaccard",
        "all_temporal_checks_pass",
    ]

    print(
        protocol_summary.loc[
            protocol_summary["horizon"]
            == reference_horizon,
            display_columns,
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 80)
    print("CROSS-HORIZON CONSISTENCY")
    print("=" * 80)

    print(
        consistency_summary.to_string(index=False)
    )

    print("\n" + "=" * 80)
    print("VALIDATION CHECK SUMMARY")
    print("=" * 80)

    print(
        checks["status"]
        .value_counts()
        .to_string()
    )

    if not failed_checks.empty:

        print("\nFAILED CHECKS:")

        print(
            failed_checks.to_string(index=False)
        )

    print("\n" + "=" * 80)
    print("FINAL ANALYSIS SUMMARY")
    print("=" * 80)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    if not failed_checks.empty:

        print(
            "\nWARNING: Some checks failed. "
            "Review the reports before choosing a protocol."
        )

    else:

        print(
            "\nAll configured checks passed."
        )

    print(
        "\nProtocol selection is intentionally pending."
    )

    print(
        "Review class distribution, temporal boundaries, "
        "seasonal shift and spatial coverage before "
        "finalizing calibration."
    )


if __name__ == "__main__":
    main()
