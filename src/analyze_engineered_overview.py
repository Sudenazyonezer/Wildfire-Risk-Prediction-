
from pathlib import Path
import re
import gc
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "data/processed/model_ready"

OUTPUT_DIR = (
    ROOT / "outputs/EDA/Post_Feature_Engineering"
    / "Feature_Overview"
)

TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 7, 14, 30]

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

FEATURE_TYPES = [
    "Lag",
    "Rolling",
    "Calendar",
    "Static"
]

COLORS = {
    "Lag": "#25A18E",
    "Rolling": "#4785D1",
    "Calendar": "#E4AC43",
    "Static": "#A47AD1"
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ============================================================
# HELPERS
# ============================================================

def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {path.name}")


def get_path(horizon, split):

    return (
        MODEL_DIR
        / f"horizon_{horizon}d"
        / f"{split}.parquet"
    )


def get_feature_columns(path):

    columns = pq.ParquetFile(
        path
    ).schema_arrow.names

    features = [
        column
        for column in columns
        if column not in METADATA + [TARGET]
    ]

    if len(features) != 180:
        raise ValueError(
            f"Unexpected feature count: {path}"
        )

    return features


# ============================================================
# FEATURE CLASSIFICATION
# ============================================================

def classify_feature(feature):

    lag_match = re.fullmatch(
        r"(.+)_lag_(\d+)",
        feature
    )

    rolling_match = re.fullmatch(
        r"(.+)_roll_(mean|min|max|std|sum)_(\d+)",
        feature
    )

    if lag_match:

        return {
            "feature_type": "Lag",
            "source_variable": lag_match.group(1),
            "statistic": "lag",
            "window_days": None,
            "lag_days": int(lag_match.group(2))
        }

    if rolling_match:

        return {
            "feature_type": "Rolling",
            "source_variable": rolling_match.group(1),
            "statistic": rolling_match.group(2),
            "window_days": int(rolling_match.group(3)),
            "lag_days": None
        }

    if feature in CALENDAR_FEATURES:

        return {
            "feature_type": "Calendar",
            "source_variable": "target_date",
            "statistic": None,
            "window_days": None,
            "lag_days": None
        }

    if feature in STATIC_FEATURES:

        return {
            "feature_type": "Static",
            "source_variable": feature,
            "statistic": None,
            "window_days": None,
            "lag_days": None
        }

    raise ValueError(
        f"Unknown feature: {feature}"
    )


# ============================================================
# FEATURE INVENTORY
# ============================================================

def create_feature_inventory():

    records = []

    for horizon in HORIZONS:

        path = get_path(horizon, "train")

        schema = pq.ParquetFile(path).schema_arrow

        features = get_feature_columns(path)

        for feature in features:

            classification = classify_feature(
                feature
            )

            records.append({
                "horizon": horizon,
                "feature": feature,
                "dtype": str(
                    schema.field(feature).type
                ),
                **classification
            })

    inventory = pd.DataFrame(records)

    inventory.to_csv(
        TABLE_DIR / "engineered_feature_inventory.csv",
        index=False
    )

    return inventory


# ============================================================
# DATASET OVERVIEW
# ============================================================

def analyze_dataset_overview():

    records = []

    for horizon in HORIZONS:

        for split in SPLITS:

            path = get_path(horizon, split)

            parquet = pq.ParquetFile(path)

            keys = pd.read_parquet(
                path,
                columns=["cell_id", "date", TARGET]
            )

            dates = pd.to_datetime(keys["date"])

            positive = int(
                keys[TARGET].eq(1).sum()
            )

            negative = int(
                keys[TARGET].eq(0).sum()
            )

            total = len(keys)

            if positive + negative != total:
                raise ValueError("Invalid target")

            records.append({
                "horizon": horizon,
                "split": split,
                "rows": total,
                "total_columns": len(
                    parquet.schema_arrow.names
                ),
                "feature_count": len(
                    get_feature_columns(path)
                ),
                "unique_cells": keys[
                    "cell_id"
                ].nunique(),
                "unique_dates": dates.nunique(),
                "target_start": dates.min().date(),
                "target_end": dates.max().date(),
                "forecast_origin_start": (
                    dates.min()
                    - pd.Timedelta(days=horizon)
                ).date(),
                "forecast_origin_end": (
                    dates.max()
                    - pd.Timedelta(days=horizon)
                ).date(),
                "positive_count": positive,
                "negative_count": negative,
                "positive_percent": (
                    positive / total * 100
                ),
                "negative_percent": (
                    negative / total * 100
                ),
                "imbalance_ratio": (
                    negative / positive
                    if positive > 0
                    else np.nan
                ),
                "file_size_mib": (
                    path.stat().st_size
                    / 1024 ** 2
                )
            })

            del keys

    overview = pd.DataFrame(records)

    overview.to_csv(
        TABLE_DIR / "dataset_overview.csv",
        index=False
    )

    return overview


# ============================================================
# TRAINING FEATURE STATISTICS
# ============================================================

def analyze_training_statistics(inventory):

    records = []

    for horizon in HORIZONS:

        print(
            f"\nAnalyzing training features: "
            f"{horizon}d"
        )

        path = get_path(horizon, "train")

        horizon_inventory = inventory[
            inventory["horizon"] == horizon
        ]

        features = horizon_inventory[
            "feature"
        ].tolist()

        feature_info = (
            horizon_inventory
            .set_index("feature")
            .to_dict("index")
        )

        # Read small groups of columns to reduce
        # memory consumption.

        batch_size = 15

        for start in range(
            0, len(features), batch_size
        ):

            batch = features[
                start:start + batch_size
            ]

            frame = pd.read_parquet(
                path,
                columns=batch
            )

            for feature in batch:

                values = frame[feature].to_numpy(
                    dtype=np.float64
                )

                finite_mask = np.isfinite(values)

                valid = values[finite_mask]

                if len(valid) == 0:
                    raise ValueError(
                        f"No valid values: {feature}"
                    )

                quantiles = np.quantile(
                    valid,
                    [0.01, 0.25, 0.50, 0.75, 0.99]
                )

                minimum = float(valid.min())
                maximum = float(valid.max())

                records.append({
                    "horizon": horizon,
                    "feature": feature,
                    "feature_type": feature_info[
                        feature
                    ]["feature_type"],
                    "source_variable": feature_info[
                        feature
                    ]["source_variable"],
                    "count": len(values),
                    "valid_count": len(valid),
                    "missing_count": int(
                        np.isnan(values).sum()
                    ),
                    "infinite_count": int(
                        np.isinf(values).sum()
                    ),
                    "mean": float(valid.mean()),
                    "std": float(
                        valid.std(ddof=1)
                    ),
                    "min": minimum,
                    "p01": float(quantiles[0]),
                    "q1": float(quantiles[1]),
                    "median": float(quantiles[2]),
                    "q3": float(quantiles[3]),
                    "p99": float(quantiles[4]),
                    "max": maximum,
                    "range": maximum - minimum,
                    "iqr": float(
                        quantiles[3] - quantiles[1]
                    ),
                    "unique_values": int(
                        pd.Series(valid).nunique()
                    ),
                    "zero_count": int(
                        (valid == 0).sum()
                    ),
                    "zero_percent": float(
                        (valid == 0).mean() * 100
                    ),
                    "constant_feature": (
                        minimum == maximum
                    )
                })

            del frame

            gc.collect()

        print(
            f"[DONE] {horizon}d: "
            f"{len(features)} features"
        )

    statistics = pd.DataFrame(records)

    statistics.to_csv(
        TABLE_DIR / "training_feature_statistics.csv",
        index=False
    )

    constant_features = statistics[
        statistics["constant_feature"]
    ]

    constant_features.to_csv(
        TABLE_DIR / "constant_features.csv",
        index=False
    )

    return statistics


# ============================================================
# FEATURE SUMMARY TABLES
# ============================================================

def create_summary_tables(inventory):

    type_summary = (
        inventory.groupby(
            ["horizon", "feature_type"]
        )
        .size()
        .reset_index(name="feature_count")
    )

    type_summary["percentage"] = (
        type_summary["feature_count"]
        / type_summary.groupby("horizon")[
            "feature_count"
        ].transform("sum")
        * 100
    )

    type_summary.to_csv(
        TABLE_DIR / "feature_type_summary.csv",
        index=False
    )

    rolling = inventory[
        inventory["feature_type"] == "Rolling"
    ]

    window_summary = (
        rolling.groupby(
            ["horizon", "window_days"]
        )
        .size()
        .reset_index(name="feature_count")
    )

    window_summary.to_csv(
        TABLE_DIR / "rolling_window_summary.csv",
        index=False
    )

    statistic_summary = (
        rolling.groupby(
            ["horizon", "statistic"]
        )
        .size()
        .reset_index(name="feature_count")
    )

    statistic_summary.to_csv(
        TABLE_DIR / "rolling_statistic_summary.csv",
        index=False
    )

    dynamic = inventory[
        inventory["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    source_summary = (
        dynamic.groupby(
            [
                "horizon",
                "source_variable",
                "feature_type"
            ]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    source_summary["total_features"] = (
        source_summary["Lag"]
        + source_summary["Rolling"]
    )

    source_summary.to_csv(
        TABLE_DIR / "source_variable_summary.csv",
        index=False
    )

    return (
        type_summary,
        window_summary,
        statistic_summary,
        source_summary
    )


# ============================================================
# FIGURE 1 - FEATURE TYPE DISTRIBUTION
# ============================================================

def plot_feature_types(type_summary):

    data = (
        type_summary[
            type_summary["horizon"] == 1
        ]
        .set_index("feature_type")
        .reindex(FEATURE_TYPES)
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    wedges, _ = ax.pie(
        data["feature_count"],
        colors=[
            COLORS[t] for t in FEATURE_TYPES
        ],
        startangle=90,
        wedgeprops={
            "width": 0.38,
            "edgecolor": "white"
        }
    )

    ax.text(
        0, 0.06,
        str(data["feature_count"].sum()),
        ha="center",
        va="center",
        fontsize=30,
        fontweight="bold"
    )

    ax.text(
        0, -0.12,
        "Total Features",
        ha="center",
        va="center",
        fontsize=11
    )

    labels = [
        f"{name}: {int(row['feature_count'])} "
        f"({row['percentage']:.2f}%)"
        for name, row in data.iterrows()
    ]

    ax.legend(
        wedges,
        labels,
        loc="center left",
        bbox_to_anchor=(1, 0.5)
    )

    ax.set_title(
        "Engineered Feature Type Distribution"
    )

    save_figure(
        fig,
        "01_feature_type_distribution.png"
    )


# ============================================================
# FIGURE 2 - FEATURE COUNTS BY HORIZON
# ============================================================

def plot_horizon_feature_counts(type_summary):

    pivot = (
        type_summary.pivot(
            index="horizon",
            columns="feature_type",
            values="feature_count"
        )
        .reindex(
            index=HORIZONS,
            columns=FEATURE_TYPES
        )
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bottom = np.zeros(len(pivot))

    labels = [
        f"{h}d" for h in pivot.index
    ]

    for feature_type in FEATURE_TYPES:

        values = pivot[
            feature_type
        ].to_numpy()

        ax.bar(
            labels,
            values,
            bottom=bottom,
            label=feature_type,
            color=COLORS[feature_type]
        )

        bottom += values

    for i, total in enumerate(bottom):

        ax.text(
            i,
            total + 3,
            str(int(total)),
            ha="center",
            fontweight="bold"
        )

    ax.set_ylim(0, bottom.max() * 1.15)

    ax.set_title(
        "Feature Counts Across Forecast Horizons"
    )

    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Number of Features")
    ax.legend(ncol=4, loc="upper center")

    save_figure(
        fig,
        "02_feature_counts_by_horizon.png"
    )


# ============================================================
# FIGURE 3 - ROLLING WINDOW DISTRIBUTION
# ============================================================

def plot_rolling_windows(window_summary):

    data = window_summary[
        window_summary["horizon"] == 1
    ].sort_values("window_days")

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        [
            f"{int(w)} days"
            for w in data["window_days"]
        ],
        data["feature_count"],
        color="#4785D1"
    )

    ax.bar_label(bars, padding=4)

    ax.set_ylim(
        0,
        data["feature_count"].max() * 1.2
    )

    ax.set_title(
        "Rolling Features by Window Size"
    )

    ax.set_xlabel("Rolling Window")
    ax.set_ylabel("Number of Features")

    save_figure(
        fig,
        "03_rolling_window_distribution.png"
    )


# ============================================================
# FIGURE 4 - ROLLING STATISTIC DISTRIBUTION
# ============================================================

def plot_rolling_statistics(statistic_summary):

    data = statistic_summary[
        statistic_summary["horizon"] == 1
    ].sort_values(
        "feature_count",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        data["statistic"].str.upper(),
        data["feature_count"],
        color="#25A18E"
    )

    ax.bar_label(bars, padding=4)

    ax.set_ylim(
        0,
        data["feature_count"].max() * 1.2
    )

    ax.set_title(
        "Rolling Features by Statistical Operation"
    )

    ax.set_xlabel("Rolling Statistic")
    ax.set_ylabel("Number of Features")

    save_figure(
        fig,
        "04_rolling_statistic_distribution.png"
    )


# ============================================================
# FIGURE 5 - SOURCE VARIABLE CONTRIBUTION
# ============================================================

def plot_source_contribution(source_summary):

    data = source_summary[
        source_summary["horizon"] == 1
    ].sort_values("total_features")

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        data["source_variable"],
        data["Lag"],
        color=COLORS["Lag"],
        label="Lag"
    )

    ax.barh(
        data["source_variable"],
        data["Rolling"],
        left=data["Lag"],
        color=COLORS["Rolling"],
        label="Rolling"
    )

    for i, total in enumerate(
        data["total_features"]
    ):

        ax.text(
            total + 0.2,
            i,
            str(total),
            va="center"
        )

    ax.set_xlim(
        0,
        data["total_features"].max() * 1.15
    )

    ax.set_title(
        "Dynamic Features by Source Variable"
    )

    ax.set_xlabel("Number of Features")
    ax.legend()

    save_figure(
        fig,
        "05_source_variable_contribution.png"
    )


# ============================================================
# FIGURE 6 - DATASET SPLIT SIZES
# ============================================================

def plot_split_sizes(overview):

    pivot = (
        overview.pivot(
            index="horizon",
            columns="split",
            values="rows"
        )
        .reindex(
            index=HORIZONS,
            columns=SPLITS
        )
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(HORIZONS))
    width = 0.25

    colors = [
        "#4785D1",
        "#E4AC43",
        "#25A18E"
    ]

    for i, split in enumerate(SPLITS):

        bars = ax.bar(
            x + (i - 1) * width,
            pivot[split],
            width=width,
            label=split.capitalize(),
            color=colors[i]
        )

        ax.bar_label(
            bars,
            labels=[
                f"{v:,}"
                for v in pivot[split]
            ],
            padding=3,
            fontsize=8,
            rotation=90
        )

    ax.set_xticks(
        x,
        [f"{h}d" for h in HORIZONS]
    )

    ax.set_ylim(
        0,
        pivot.to_numpy().max() * 1.25
    )

    ax.set_title(
        "Dataset Sizes Across Forecast Horizons"
    )

    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Number of Cell-Days")
    ax.legend()

    save_figure(
        fig,
        "06_dataset_split_sizes.png"
    )


# ============================================================
# FIGURE 7 - CLASS DISTRIBUTION
# ============================================================

def plot_class_distribution(overview):

    # All horizons have identical target keys
    # and labels. Use one horizon to avoid
    # counting the same target observations
    # five times.

    data = (
        overview[overview["horizon"] == 1]
        .set_index("split")
        .reindex(SPLITS)
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    labels = [
        s.capitalize() for s in SPLITS
    ]

    negative = data["negative_percent"]

    positive = data["positive_percent"]

    ax.bar(
        labels,
        negative,
        label="No Detection (0)",
        color="#4785D1"
    )

    ax.bar(
        labels,
        positive,
        bottom=negative,
        label="Fire Detection (1)",
        color="#E76F51"
    )

    for i in range(len(labels)):

        ax.text(
            i,
            negative.iloc[i] / 2,
            f"{negative.iloc[i]:.2f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold"
        )

        ax.text(
            i,
            negative.iloc[i]
            + positive.iloc[i] / 2,
            f"{positive.iloc[i]:.2f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold"
        )

    ax.set_ylim(0, 110)

    ax.set_ylabel("Percentage (%)")

    ax.set_title(
        "Target Class Distribution by Dataset Split"
    )

    ax.legend(
        loc="upper center",
        ncol=2
    )

    save_figure(
        fig,
        "07_class_distribution_by_split.png"
    )


# ============================================================
# FIGURE 8 - DATASET STORAGE SIZE
# ============================================================

def plot_storage_sizes(overview):

    data = (
        overview.groupby("horizon")[
            "file_size_mib"
        ]
        .sum()
        .reindex(HORIZONS)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [f"{h}d" for h in data.index],
        data.values,
        color="#A47AD1"
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.2f}" for v in data.values
        ],
        padding=4
    )

    ax.set_ylim(
        0,
        data.max() * 1.2
    )

    ax.set_title(
        "Parquet Storage Size by Horizon"
    )

    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Storage Size (MiB)")

    save_figure(
        fig,
        "08_parquet_storage_sizes.png"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

def print_summary(
    inventory,
    overview,
    statistics,
    type_summary,
    statistic_summary,
    source_summary
):

    print("\n" + "=" * 70)
    print("ENGINEERED FEATURE OVERVIEW")
    print("=" * 70)

    print(f"Horizons: {len(HORIZONS)}")

    print(f"Dataset files: {len(overview)}")

    print(
        f"Feature inventory rows: "
        f"{len(inventory):,}"
    )

    print(
        f"Training statistics rows: "
        f"{len(statistics):,}"
    )

    print(
        f"Total stored dataset rows: "
        f"{overview['rows'].sum():,}"
    )

    print(
        f"Total Parquet size: "
        f"{overview['file_size_mib'].sum():.2f} MiB"
    )

    print("\nFEATURE TYPE DISTRIBUTION")

    print(
        type_summary[
            type_summary["horizon"] == 1
        ].to_string(index=False)
    )

    print("\nROLLING STATISTIC DISTRIBUTION")

    print(
        statistic_summary[
            statistic_summary["horizon"] == 1
        ].to_string(index=False)
    )

    print("\nSOURCE VARIABLE CONTRIBUTION")

    print(
        source_summary[
            source_summary["horizon"] == 1
        ].to_string(index=False)
    )

    print("\nDATASET SPLIT SUMMARY")

    columns = [
        "split",
        "rows",
        "positive_count",
        "negative_count",
        "positive_percent",
        "imbalance_ratio"
    ]

    print(
        overview[
            overview["horizon"] == 1
        ][columns].to_string(index=False)
    )

    print("\nTRAINING FEATURE QUALITY")

    quality = (
        statistics.groupby("horizon")
        .agg(
            features=("feature", "count"),
            missing_values=("missing_count", "sum"),
            infinite_values=("infinite_count", "sum"),
            constant_features=("constant_feature", "sum")
        )
        .reset_index()
    )

    print(quality.to_string(index=False))

    quality.to_csv(
        TABLE_DIR / "training_feature_quality_summary.csv",
        index=False
    )

    print("\nCONSTANT FEATURES")

    constant = statistics[
        statistics["constant_feature"]
    ]

    if constant.empty:

        print("No constant features found.")

    else:

        print(
            constant[
                ["horizon", "feature", "min", "max"]
            ].to_string(index=False)
        )

    print(f"\nTables saved to: {TABLE_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 70)
    print("POST-FE EDA - FEATURE OVERVIEW")
    print("=" * 70)

    inventory = create_feature_inventory()

    overview = analyze_dataset_overview()

    statistics = analyze_training_statistics(
        inventory
    )

    (
        type_summary,
        window_summary,
        statistic_summary,
        source_summary
    ) = create_summary_tables(inventory)

    print("\nGenerating figures...")

    plot_feature_types(type_summary)

    plot_horizon_feature_counts(type_summary)

    plot_rolling_windows(window_summary)

    plot_rolling_statistics(statistic_summary)

    plot_source_contribution(source_summary)

    plot_split_sizes(overview)

    plot_class_distribution(overview)

    plot_storage_sizes(overview)

    print_summary(
        inventory,
        overview,
        statistics,
        type_summary,
        statistic_summary,
        source_summary
    )

    elapsed = time.perf_counter() - start_time

    print(
        f"\nElapsed time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        "\nFEATURE OVERVIEW COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
