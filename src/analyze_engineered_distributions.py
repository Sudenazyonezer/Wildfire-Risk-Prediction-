
from pathlib import Path
import re
import gc
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "data/processed/model_ready"

OUTPUT_DIR = (
    ROOT / "outputs/EDA/Post_Feature_Engineering"
    / "Feature_Distributions"
)

HORIZONS = [1, 3, 7, 14, 30]

WINDOWS = [3, 7, 14, 30]

RANDOM_STATE = 42

PLOT_SAMPLE_SIZE = 50000

COLUMN_BATCH_SIZE = 15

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

SOURCE_VARIABLES = [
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

# Descriptive screening thresholds.
# These are not automatic removal rules.

NEAR_CONSTANT_FREQUENCY = 0.99

SKEWNESS_MODERATE = 0.5
SKEWNESS_HIGH = 1.0

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ============================================================
# HELPERS
# ============================================================

def get_training_path(horizon):

    return (
        MODEL_DIR
        / f"horizon_{horizon}d"
        / "train.parquet"
    )


def get_output_paths(horizon):

    base = OUTPUT_DIR / f"horizon_{horizon}d"

    table_dir = base / "tables"
    figure_dir = base / "figures"

    table_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figure_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return table_dir, figure_dir


def save_figure(fig, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {path.name}")


def get_features(path):

    columns = pq.ParquetFile(
        path
    ).schema_arrow.names

    features = [
        c for c in columns
        if c not in METADATA + [TARGET]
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

        return (
            "Lag",
            lag_match.group(1),
            "lag",
            None
        )

    if rolling_match:

        return (
            "Rolling",
            rolling_match.group(1),
            rolling_match.group(2),
            int(rolling_match.group(3))
        )

    if feature in CALENDAR_FEATURES:

        return (
            "Calendar",
            "target_date",
            None,
            None
        )

    if feature in STATIC_FEATURES:

        return (
            "Static",
            feature,
            None,
            None
        )

    raise ValueError(
        f"Unknown feature: {feature}"
    )


# ============================================================
# SKEWNESS CLASSIFICATION
# ============================================================

def classify_skewness(skewness):

    if not np.isfinite(skewness):
        return "Undefined"

    absolute = abs(skewness)

    if absolute < SKEWNESS_MODERATE:
        return "Approximately symmetric"

    if absolute < SKEWNESS_HIGH:

        if skewness > 0:
            return "Moderate right skew"

        return "Moderate left skew"

    if skewness > 0:
        return "High right skew"

    return "High left skew"


# ============================================================
# INDIVIDUAL FEATURE STATISTICS
# ============================================================

def calculate_statistics(
    horizon,
    feature,
    values
):

    (
        feature_type,
        source_variable,
        statistic,
        window_days
    ) = classify_feature(feature)

    values = np.asarray(
        values,
        dtype=np.float64
    )

    finite_mask = np.isfinite(values)

    valid = values[finite_mask]

    if len(valid) == 0:
        raise ValueError(
            f"No finite values: {feature}"
        )

    series = pd.Series(valid)

    quantiles = np.quantile(
        valid,
        [
            0.01,
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99
        ]
    )

    minimum = float(valid.min())
    maximum = float(valid.max())

    mean = float(valid.mean())

    std = float(
        valid.std(ddof=1)
    )

    variance = float(
        valid.var(ddof=1)
    )

    constant = minimum == maximum

    skewness = (
        float(series.skew())
        if not constant
        else np.nan
    )

    # Pandas uses excess kurtosis.
    # Normal distribution reference = 0.

    kurtosis = (
        float(series.kurt())
        if not constant
        else np.nan
    )

    value_counts = series.value_counts()

    mode_value = float(
        value_counts.index[0]
    )

    mode_count = int(
        value_counts.iloc[0]
    )

    mode_frequency = (
        mode_count / len(valid)
    )

    zero_count = int(
        (valid == 0).sum()
    )

    negative_count = int(
        (valid < 0).sum()
    )

    positive_count = int(
        (valid > 0).sum()
    )

    return {
        "horizon": horizon,
        "feature": feature,
        "feature_type": feature_type,
        "source_variable": source_variable,
        "statistic": statistic,
        "window_days": window_days,

        "total_count": len(values),
        "valid_count": len(valid),

        "missing_count": int(
            np.isnan(values).sum()
        ),

        "infinite_count": int(
            np.isinf(values).sum()
        ),

        "mean": mean,
        "std": std,
        "variance": variance,

        "min": minimum,
        "p01": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "q1": float(quantiles[2]),
        "median": float(quantiles[3]),
        "q3": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "p99": float(quantiles[6]),
        "max": maximum,

        "range": maximum - minimum,

        "iqr": float(
            quantiles[4] - quantiles[2]
        ),

        "skewness": skewness,

        "absolute_skewness": (
            abs(skewness)
            if np.isfinite(skewness)
            else np.nan
        ),

        "skewness_category": (
            classify_skewness(skewness)
        ),

        "excess_kurtosis": kurtosis,

        "unique_values": len(value_counts),

        "mode_value": mode_value,
        "mode_count": mode_count,

        "mode_frequency": mode_frequency,

        "mode_percent": (
            mode_frequency * 100
        ),

        "zero_count": zero_count,

        "zero_percent": (
            zero_count / len(valid) * 100
        ),

        "negative_count": negative_count,

        "negative_percent": (
            negative_count / len(valid) * 100
        ),

        "positive_count": positive_count,

        "positive_percent": (
            positive_count / len(valid) * 100
        ),

        "constant_feature": constant,

        "near_constant_candidate": (
            not constant
            and mode_frequency
            >= NEAR_CONSTANT_FREQUENCY
        )
    }


# ============================================================
# ANALYZE ONE HORIZON
# ============================================================

def analyze_horizon(horizon):

    path = get_training_path(horizon)

    parquet = pq.ParquetFile(path)

    total_rows = parquet.metadata.num_rows

    features = get_features(path)

    if total_rows != 574275:
        raise ValueError(
            f"Unexpected training rows: {total_rows}"
        )

    # Use the same sampled row positions for
    # every feature and every horizon.
    # Dataset key alignment was validated earlier.

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    sample_indices = np.sort(
        rng.choice(
            total_rows,
            size=min(
                PLOT_SAMPLE_SIZE,
                total_rows
            ),
            replace=False
        )
    )

    records = []

    sampled_columns = {}

    for start in range(
        0,
        len(features),
        COLUMN_BATCH_SIZE
    ):

        batch = features[
            start:start + COLUMN_BATCH_SIZE
        ]

        frame = pd.read_parquet(
            path,
            columns=batch
        )

        for feature in batch:

            values = frame[feature].to_numpy()

            records.append(
                calculate_statistics(
                    horizon,
                    feature,
                    values
                )
            )

            sampled_columns[feature] = (
                values[sample_indices].copy()
            )

        print(
            f"[DONE] "
            f"{min(start + len(batch), len(features))}"
            f"/{len(features)} features"
        )

        del frame

        gc.collect()

    statistics = pd.DataFrame(records)

    samples = pd.DataFrame(
        sampled_columns
    )

    if statistics[
        "missing_count"
    ].sum() != 0:

        raise ValueError(
            "Unexpected missing values"
        )

    if statistics[
        "infinite_count"
    ].sum() != 0:

        raise ValueError(
            "Unexpected infinite values"
        )

    return statistics, samples


# ============================================================
# SAVE HORIZON TABLES
# ============================================================

def save_horizon_tables(
    statistics,
    table_dir
):

    statistics.to_csv(
        table_dir / "feature_distribution_statistics.csv",
        index=False
    )

    skewness_summary = (
        statistics.groupby(
            "skewness_category"
        )
        .size()
        .reset_index(name="feature_count")
    )

    skewness_summary["percentage"] = (
        skewness_summary["feature_count"]
        / len(statistics)
        * 100
    )

    skewness_summary.to_csv(
        table_dir / "skewness_summary.csv",
        index=False
    )

    kurtosis_summary = statistics[
        [
            "feature",
            "feature_type",
            "source_variable",
            "excess_kurtosis"
        ]
    ].sort_values(
        "excess_kurtosis",
        ascending=False
    )

    kurtosis_summary.to_csv(
        table_dir / "kurtosis_summary.csv",
        index=False
    )

    statistics[
        [
            "feature",
            "feature_type",
            "source_variable",
            "zero_count",
            "zero_percent"
        ]
    ].sort_values(
        "zero_percent",
        ascending=False
    ).to_csv(
        table_dir / "zero_value_summary.csv",
        index=False
    )

    statistics[
        [
            "feature",
            "feature_type",
            "min",
            "max",
            "range",
            "std",
            "variance",
            "iqr"
        ]
    ].sort_values(
        "std",
        ascending=False
    ).to_csv(
        table_dir / "feature_scale_summary.csv",
        index=False
    )

    near_constant = statistics[
        statistics["near_constant_candidate"]
    ]

    near_constant.to_csv(
        table_dir / "near_constant_candidates.csv",
        index=False
    )

    highly_skewed = statistics[
        statistics["absolute_skewness"]
        >= SKEWNESS_HIGH
    ].sort_values(
        "absolute_skewness",
        ascending=False
    )

    highly_skewed.to_csv(
        table_dir / "highly_skewed_features.csv",
        index=False
    )


# ============================================================
# FIGURE 1 - LAG FEATURE HISTOGRAMS
# ============================================================

def plot_lag_histograms(
    horizon,
    statistics,
    samples,
    figure_dir
):

    features = statistics.loc[
        statistics["feature_type"] == "Lag",
        "feature"
    ].tolist()

    fig, axes = plt.subplots(
        4, 3,
        figsize=(16, 13)
    )

    info = statistics.set_index("feature")

    for ax, feature in zip(
        axes.flat,
        features
    ):

        ax.hist(
            samples[feature],
            bins=50,
            color=COLORS["Lag"],
            edgecolor="white",
            linewidth=0.3
        )

        ax.axvline(
            info.loc[feature, "median"],
            color="#D1495B",
            linestyle="--",
            linewidth=1.4,
            label="Full-train median"
        )

        ax.set_title(
            feature,
            fontsize=10
        )

        ax.set_xlabel("Value")
        ax.set_ylabel("Sample frequency")

        ax.legend(fontsize=7)

    fig.suptitle(
        f"Lag Feature Distributions - {horizon}d",
        fontsize=16
    )

    save_figure(
        fig,
        figure_dir / "01_lag_feature_histograms.png"
    )


# ============================================================
# FIGURE 2 - ALL ROLLING FEATURE HISTOGRAMS
# ============================================================

def plot_rolling_histograms(
    horizon,
    statistics,
    samples,
    figure_dir
):

    rolling_dir = (
        figure_dir / "rolling_histograms"
    )

    rolling_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    info = statistics.set_index("feature")

    for source in SOURCE_VARIABLES:

        features = statistics.loc[
            (
                statistics["feature_type"]
                == "Rolling"
            )
            & (
                statistics["source_variable"]
                == source
            ),
            "feature"
        ].tolist()

        rows = int(
            np.ceil(len(features) / 4)
        )

        fig, axes = plt.subplots(
            rows,
            4,
            figsize=(17, 3.4 * rows),
            squeeze=False
        )

        for ax, feature in zip(
            axes.flat,
            features
        ):

            ax.hist(
                samples[feature],
                bins=40,
                color=COLORS["Rolling"],
                edgecolor="white",
                linewidth=0.3
            )

            ax.axvline(
                info.loc[feature, "median"],
                color="#D1495B",
                linestyle="--",
                linewidth=1.2
            )

            skew = info.loc[
                feature,
                "skewness"
            ]

            short_name = feature.replace(
                source + "_",
                ""
            )

            ax.set_title(
                f"{short_name}\n"
                f"Skewness: {skew:.2f}",
                fontsize=10
            )

            ax.set_xlabel("Value")

            ax.set_ylabel(
                "Sample frequency"
            )

        for ax in list(
            axes.flat
        )[len(features):]:

            ax.set_visible(False)

        fig.suptitle(
            f"{source} Rolling Distributions"
            f" - {horizon}d",
            fontsize=16
        )

        save_figure(
            fig,
            rolling_dir / f"{source}.png"
        )


# ============================================================
# FIGURE 3 - CALENDAR AND STATIC FEATURES
# ============================================================

def plot_calendar_static(
    horizon,
    samples,
    figure_dir
):

    features = (
        CALENDAR_FEATURES
        + STATIC_FEATURES
    )

    fig, axes = plt.subplots(
        2, 4,
        figsize=(17, 8)
    )

    for ax, feature in zip(
        axes.flat,
        features
    ):

        values = samples[feature]

        if feature in ["month", "season"]:

            counts = (
                values.value_counts()
                .sort_index()
            )

            ax.bar(
                counts.index,
                counts.values,
                color=COLORS["Calendar"]
            )

            ax.set_xticks(counts.index)

        else:

            color = (
                COLORS["Static"]
                if feature == "elevation"
                else COLORS["Calendar"]
            )

            ax.hist(
                values,
                bins=40,
                color=color,
                edgecolor="white",
                linewidth=0.3
            )

        ax.set_title(feature)

        ax.set_xlabel("Value")
        ax.set_ylabel("Sample frequency")

    fig.suptitle(
        f"Calendar and Static Features - {horizon}d",
        fontsize=16
    )

    save_figure(
        fig,
        figure_dir / "02_calendar_static_distributions.png"
    )


# ============================================================
# FIGURE 4 - SOURCE VARIABLE BOXPLOTS
# ============================================================

def plot_source_boxplots(
    horizon,
    statistics,
    samples,
    figure_dir
):

    boxplot_dir = figure_dir / "source_boxplots"

    boxplot_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for source in SOURCE_VARIABLES:

        source_info = statistics[
            statistics["source_variable"]
            == source
        ]

        # Group comparable statistical operations.
        # SUM is kept separate because its scale
        # depends on the window length.

        groups = []

        lag_features = source_info.loc[
            source_info["feature_type"] == "Lag",
            "feature"
        ].tolist()

        for operation in [
            "mean",
            "min",
            "max",
            "std",
            "sum"
        ]:

            rolling = source_info[
                source_info["statistic"]
                == operation
            ].sort_values("window_days")

            if rolling.empty:
                continue

            columns = rolling[
                "feature"
            ].tolist()

            if operation == "mean":

                columns = (
                    lag_features + columns
                )

            groups.append(
                (operation, columns)
            )

        fig, axes = plt.subplots(
            len(groups),
            1,
            figsize=(
                12,
                3.1 * len(groups)
            ),
            squeeze=False
        )

        for ax, (operation, columns) in zip(
            axes.flat,
            groups
        ):

            data = [
                samples[c].to_numpy()
                for c in columns
            ]

            labels = [
                c.replace(source + "_", "")
                for c in columns
            ]

            box = ax.boxplot(
                data,
                orientation="horizontal",
                patch_artist=True,
                showfliers=False,
                whis=1.5
            )

            ax.set_yticks(
                range(1, len(labels) + 1)
            )

            ax.set_yticklabels(labels)

            for patch in box["boxes"]:

                patch.set_facecolor(
                    "#4785D1"
                )

                patch.set_alpha(0.35)

            for median in box["medians"]:

                median.set_color(
                    "#D1495B"
                )

                median.set_linewidth(2)

            ax.set_title(
                operation.upper()
            )

            ax.set_xlabel("Feature value")

            ax.grid(
                axis="x",
                alpha=0.2
            )

        fig.suptitle(
            f"{source} Boxplots - {horizon}d\n"
            "Fliers hidden for readability",
            fontsize=14
        )

        save_figure(
            fig,
            boxplot_dir / f"{source}_boxplots.png"
        )


# ============================================================
# FIGURE 5 - SKEWNESS CATEGORY DISTRIBUTION
# ============================================================

def plot_skewness_categories(
    horizon,
    statistics,
    figure_dir
):

    categories = [
        "High left skew",
        "Moderate left skew",
        "Approximately symmetric",
        "Moderate right skew",
        "High right skew",
        "Undefined"
    ]

    counts = (
        statistics["skewness_category"]
        .value_counts()
        .reindex(categories, fill_value=0)
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.barh(
        counts.index,
        counts.values,
        color=[
            "#4785D1",
            "#8AB4E8",
            "#25A18E",
            "#E4AC43",
            "#E76F51",
            "#999999"
        ]
    )

    ax.bar_label(
        bars,
        padding=4
    )

    ax.set_xlim(
        0,
        max(counts.max() * 1.2, 1)
    )

    ax.set_title(
        f"Skewness Categories - {horizon}d"
    )

    ax.set_xlabel("Number of Features")

    save_figure(
        fig,
        figure_dir / "03_skewness_categories.png"
    )


# ============================================================
# FIGURE 6 - MOST SKEWED FEATURES
# ============================================================

def plot_top_skewness(
    horizon,
    statistics,
    figure_dir
):

    data = (
        statistics.dropna(
            subset=["skewness"]
        )
        .nlargest(
            20,
            "absolute_skewness"
        )
        .sort_values("skewness")
    )

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    colors = [
        "#E76F51" if v > 0 else "#4785D1"
        for v in data["skewness"]
    ]

    ax.barh(
        data["feature"],
        data["skewness"],
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.axvline(
        1,
        color="gray",
        linestyle="--"
    )

    ax.axvline(
        -1,
        color="gray",
        linestyle="--"
    )

    ax.set_title(
        f"Top 20 Features by Absolute Skewness"
        f" - {horizon}d"
    )

    ax.set_xlabel("Signed Skewness")

    save_figure(
        fig,
        figure_dir / "04_top_skewed_features.png"
    )


# ============================================================
# FIGURE 7 - KURTOSIS
# ============================================================

def plot_top_kurtosis(
    horizon,
    statistics,
    figure_dir
):

    data = (
        statistics.dropna(
            subset=["excess_kurtosis"]
        )
        .nlargest(
            20,
            "excess_kurtosis"
        )
        .sort_values(
            "excess_kurtosis"
        )
    )

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        data["feature"],
        data["excess_kurtosis"],
        color="#A47AD1"
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_title(
        f"Top 20 Features by Excess Kurtosis"
        f" - {horizon}d"
    )

    ax.set_xlabel("Excess Kurtosis")

    save_figure(
        fig,
        figure_dir / "05_top_kurtosis_features.png"
    )


# ============================================================
# FIGURE 8 - ZERO VALUE CONCENTRATION
# ============================================================

def plot_zero_concentration(
    horizon,
    statistics,
    figure_dir
):

    data = (
        statistics.nlargest(
            20,
            "zero_percent"
        )
        .sort_values("zero_percent")
    )

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    bars = ax.barh(
        data["feature"],
        data["zero_percent"],
        color=[
            COLORS[t]
            for t in data["feature_type"]
        ]
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.1f}%"
            for v in data["zero_percent"]
        ],
        padding=3,
        fontsize=8
    )

    ax.set_xlim(0, 115)

    ax.set_title(
        f"Top 20 Features by Zero Concentration"
        f" - {horizon}d"
    )

    ax.set_xlabel("Zero Values (%)")

    save_figure(
        fig,
        figure_dir / "06_zero_value_concentration.png"
    )


# ============================================================
# FIGURE 9 - FEATURE SCALE DIFFERENCES
# ============================================================

def plot_feature_scales(
    horizon,
    statistics,
    figure_dir
):

    data = statistics[
        statistics["std"] > 0
    ].sort_values("std")

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(len(data))

    for feature_type in FEATURE_TYPES:

        mask = (
            data["feature_type"]
            == feature_type
        ).to_numpy()

        ax.scatter(
            x[mask],
            data.loc[mask, "std"],
            color=COLORS[feature_type],
            label=feature_type,
            s=20,
            alpha=0.8
        )

    ax.set_yscale("log")

    ax.set_title(
        f"Feature Scale Differences - {horizon}d"
    )

    ax.set_xlabel(
        "Features Ordered by Standard Deviation"
    )

    ax.set_ylabel(
        "Standard Deviation (Log Scale)"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        figure_dir / "07_feature_scale_differences.png"
    )


# ============================================================
# FIGURE 10 - MOST FREQUENT VALUE CONCENTRATION
# ============================================================

def plot_mode_concentration(
    horizon,
    statistics,
    figure_dir
):

    data = (
        statistics.nlargest(
            20,
            "mode_percent"
        )
        .sort_values("mode_percent")
    )

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        data["feature"],
        data["mode_percent"],
        color="#25A18E"
    )

    ax.axvline(
        NEAR_CONSTANT_FREQUENCY * 100,
        color="#D1495B",
        linestyle="--",
        label="99% screening threshold"
    )

    ax.set_xlim(0, 105)

    ax.set_title(
        f"Most Frequent Value Concentration"
        f" - {horizon}d"
    )

    ax.set_xlabel(
        "Frequency of Most Common Value (%)"
    )

    ax.legend()

    save_figure(
        fig,
        figure_dir / "08_mode_concentration.png"
    )


# ============================================================
# CROSS-HORIZON SUMMARY
# ============================================================

def create_cross_horizon_summary(
    all_statistics
):

    summary_dir = (
        OUTPUT_DIR / "Horizon_Comparison"
    )

    table_dir = summary_dir / "tables"
    figure_dir = summary_dir / "figures"

    table_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figure_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    all_statistics.to_csv(
        table_dir / "all_horizon_distribution_statistics.csv",
        index=False
    )

    records = []

    for horizon in HORIZONS:

        data = all_statistics[
            all_statistics["horizon"]
            == horizon
        ]

        dynamic = data[
            data["feature_type"].isin(
                ["Lag", "Rolling"]
            )
        ]

        records.append({
            "horizon": horizon,
            "features": len(data),

            "approximately_symmetric": int(
                (
                    data["absolute_skewness"]
                    < 0.5
                ).sum()
            ),

            "moderately_skewed": int(
                (
                    (
                        data["absolute_skewness"]
                        >= 0.5
                    )
                    & (
                        data["absolute_skewness"]
                        < 1
                    )
                ).sum()
            ),

            "highly_skewed": int(
                (
                    data["absolute_skewness"]
                    >= 1
                ).sum()
            ),

            "highly_right_skewed": int(
                (data["skewness"] >= 1).sum()
            ),

            "highly_left_skewed": int(
                (data["skewness"] <= -1).sum()
            ),

            "undefined_skewness": int(
                data["skewness"].isna().sum()
            ),

            "median_absolute_skewness": (
                data["absolute_skewness"].median()
            ),

            "dynamic_median_absolute_skewness": (
                dynamic["absolute_skewness"].median()
            ),

            "median_excess_kurtosis": (
                data["excess_kurtosis"].median()
            ),

            "features_zero_over_50_percent": int(
                (data["zero_percent"] >= 50).sum()
            ),

            "constant_features": int(
                data["constant_feature"].sum()
            ),

            "near_constant_candidates": int(
                data[
                    "near_constant_candidate"
                ].sum()
            )
        })

    summary = pd.DataFrame(records)

    summary.to_csv(
        table_dir / "horizon_distribution_summary.csv",
        index=False
    )

    # Compare skewness categories across horizons.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    labels = [
        f"{h}d"
        for h in summary["horizon"]
    ]

    bottom = np.zeros(len(summary))

    for column, label, color in [
        (
            "approximately_symmetric",
            "Approximately symmetric",
            "#25A18E"
        ),
        (
            "moderately_skewed",
            "Moderately skewed",
            "#E4AC43"
        ),
        (
            "highly_skewed",
            "Highly skewed",
            "#E76F51"
        ),
        (
            "undefined_skewness",
            "Undefined",
            "#999999"
        )
    ]:

        values = summary[column].to_numpy()

        ax.bar(
            labels,
            values,
            bottom=bottom,
            label=label,
            color=color
        )

        bottom += values

    ax.set_title(
        "Feature Skewness Across Horizons"
    )

    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Number of Features")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2
    )

    save_figure(
        fig,
        figure_dir / "01_horizon_skewness_comparison.png"
    )

    # Compare rolling windows using dimensionless
    # absolute skewness, not raw feature values.

    rolling = all_statistics[
        all_statistics["feature_type"]
        == "Rolling"
    ]

    window_summary = (
        rolling.groupby(
            ["horizon", "window_days"]
        )["absolute_skewness"]
        .median()
        .reset_index(
            name="median_absolute_skewness"
        )
    )

    window_summary.to_csv(
        table_dir / "rolling_window_skewness_comparison.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for window in WINDOWS:

        data = window_summary[
            window_summary["window_days"]
            == window
        ].sort_values("horizon")

        ax.plot(
            data["horizon"],
            data["median_absolute_skewness"],
            marker="o",
            label=f"{window}-day window"
        )

    ax.set_xticks(HORIZONS)

    ax.set_title(
        "Rolling Window Skewness Across Horizons"
    )

    ax.set_xlabel("Forecast Horizon (Days)")

    ax.set_ylabel(
        "Median Absolute Skewness"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figure_dir / "02_rolling_window_skewness.png"
    )

    return summary


# ============================================================
# PRINT RESULTS
# ============================================================

def print_horizon_summary(
    horizon,
    statistics
):

    print("\n" + "-" * 70)

    print(
        f"DISTRIBUTION SUMMARY - {horizon}d"
    )

    print("-" * 70)

    print(
        statistics["skewness_category"]
        .value_counts()
        .to_string()
    )

    print("\nTOP 5 MOST SKEWED FEATURES")

    print(
        statistics.nlargest(
            5,
            "absolute_skewness"
        )[
            [
                "feature",
                "skewness",
                "excess_kurtosis"
            ]
        ].to_string(index=False)
    )

    print("\nTOP 5 HIGHEST ZERO CONCENTRATIONS")

    print(
        statistics.nlargest(
            5,
            "zero_percent"
        )[
            [
                "feature",
                "zero_percent"
            ]
        ].to_string(index=False)
    )

    print("\nNEAR-CONSTANT CANDIDATES")

    candidates = statistics[
        statistics["near_constant_candidate"]
    ]

    if candidates.empty:

        print(
            "No near-constant candidates found."
        )

    else:

        print(
            candidates[
                [
                    "feature",
                    "mode_value",
                    "mode_percent"
                ]
            ].to_string(index=False)
        )


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.perf_counter()

    print("=" * 70)
    print("POST-FE EDA - FEATURE DISTRIBUTION ANALYSIS")
    print("=" * 70)

    print("Dataset: TRAIN ONLY")

    print(
        f"Plot sample size: {PLOT_SAMPLE_SIZE:,}"
    )

    print(
        f"Random state: {RANDOM_STATE}"
    )

    all_statistics = []

    for horizon in HORIZONS:

        print("\n" + "=" * 70)

        print(
            f"HORIZON: {horizon} DAYS"
        )

        print("=" * 70)

        table_dir, figure_dir = (
            get_output_paths(horizon)
        )

        statistics, samples = (
            analyze_horizon(horizon)
        )

        save_horizon_tables(
            statistics,
            table_dir
        )

        print("\nGenerating figures...")

        plot_lag_histograms(
            horizon,
            statistics,
            samples,
            figure_dir
        )

        plot_rolling_histograms(
            horizon,
            statistics,
            samples,
            figure_dir
        )

        plot_calendar_static(
            horizon,
            samples,
            figure_dir
        )

        plot_source_boxplots(
            horizon,
            statistics,
            samples,
            figure_dir
        )

        plot_skewness_categories(
            horizon,
            statistics,
            figure_dir
        )

        plot_top_skewness(
            horizon,
            statistics,
            figure_dir
        )

        plot_top_kurtosis(
            horizon,
            statistics,
            figure_dir
        )

        plot_zero_concentration(
            horizon,
            statistics,
            figure_dir
        )

        plot_feature_scales(
            horizon,
            statistics,
            figure_dir
        )

        plot_mode_concentration(
            horizon,
            statistics,
            figure_dir
        )

        print_horizon_summary(
            horizon,
            statistics
        )

        all_statistics.append(statistics)

        del samples

        gc.collect()

    combined = pd.concat(
        all_statistics,
        ignore_index=True
    )

    if len(combined) != 900:

        raise ValueError(
            "Unexpected total feature count"
        )

    summary = create_cross_horizon_summary(
        combined
    )

    print("\n" + "=" * 70)

    print("FINAL DISTRIBUTION ANALYSIS SUMMARY")

    print("=" * 70)

    print(
        f"Horizons: {len(HORIZONS)}"
    )

    print(
        f"Feature statistics rows: {len(combined)}"
    )

    print(
        f"Analyzed training feature values: "
        f"{combined['total_count'].sum():,}"
    )

    print(
        f"Missing values: "
        f"{combined['missing_count'].sum():,}"
    )

    print(
        f"Infinite values: "
        f"{combined['infinite_count'].sum():,}"
    )

    print("\nHORIZON DISTRIBUTION SUMMARY")

    print(
        summary.to_string(index=False)
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print(f"\nReports saved to: {OUTPUT_DIR}")

    print(
        f"Elapsed time: {elapsed / 60:.2f} minutes"
    )

    print(
        "\nFEATURE DISTRIBUTION ANALYSIS "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
