
from pathlib import Path
import gc
import re
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "data/processed/model_ready"

OUTPUT_DIR = (
    ROOT
    / "outputs/EDA/Post_Feature_Engineering"
    / "Feature_Outliers"
)

HORIZONS = [1, 3, 7, 14, 30]
WINDOWS = [3, 7, 14, 30]

EXPECTED_ROWS = 574275
EXPECTED_FEATURES = 180

TARGET = "fire_detected"

METADATA = [
    "cell_id",
    "date",
    "latitude",
    "longitude",
    "province",
    "block_id"
]

CALENDAR = [
    "month",
    "day_of_year",
    "season",
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos"
]

STATIC = ["elevation"]

IQR_MULTIPLIER = 1.5
EXTREME_IQR_MULTIPLIER = 3.0

Z_THRESHOLD = 3.0
MODIFIED_Z_THRESHOLD = 3.5

EPS = 1e-12
PHYSICAL_TOLERANCE = 1e-5

TOP_N = 20

METHODS = [
    "iqr",
    "extreme_iqr",
    "zscore",
    "modified_zscore"
]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10
})


# ============================================================
# HELPERS
# ============================================================

def classify_feature(feature):

    if feature in CALENDAR:
        return "Calendar"

    if feature in STATIC:
        return "Static"

    if "_roll_" in feature:
        return "Rolling"

    if "_lag_" in feature:
        return "Lag"

    raise ValueError(
        f"Unknown feature: {feature}"
    )


def get_source_variable(feature):

    if "_roll_" in feature:
        return feature.split("_roll_")[0]

    if "_lag_" in feature:
        return feature.split("_lag_")[0]

    return feature


def normalize_feature(feature):

    return re.sub(
        r"_lag_\d+$",
        "_lag",
        feature
    )


def get_window(feature):

    match = re.search(
        r"_roll_[a-z]+_(\d+)$",
        feature
    )

    return int(match.group(1)) if match else 0


def percentage(count, total):

    if total == 0:
        return np.nan

    return count / total * 100


def save_figure(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {path.name}")


def get_paths(horizon):

    base = OUTPUT_DIR / f"horizon_{horizon}d"

    tables = base / "tables"
    figures = base / "figures"

    for path in [tables, figures]:

        path.mkdir(
            parents=True,
            exist_ok=True
        )

    return tables, figures


# ============================================================
# LOAD TRAINING DATA
# ============================================================

def load_training_data(horizon):

    path = (
        MODEL_DIR
        / f"horizon_{horizon}d"
        / "train.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    parquet = pq.ParquetFile(path)

    features = [
        column
        for column in parquet.schema_arrow.names
        if column not in METADATA + [TARGET]
    ]

    if len(features) != EXPECTED_FEATURES:

        raise ValueError(
            f"Expected 180 features, got {len(features)}"
        )

    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names")

    frame = pd.read_parquet(
        path,
        columns=[
            "cell_id",
            "date",
            TARGET
        ] + features
    )

    if len(frame) != EXPECTED_ROWS:
        raise ValueError("Unexpected training row count")

    if frame[
        ["cell_id", "date"]
    ].duplicated().any():

        raise ValueError(
            "Duplicate cell-date keys"
        )

    if not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid target values")

    if frame[TARGET].nunique() != 2:
        raise ValueError("Both target classes required")

    for feature in features:

        values = frame[feature].to_numpy()

        if not np.isfinite(values).all():

            raise ValueError(
                f"NaN or infinity: {feature}"
            )

    print(
        f"[LOADED] {len(frame):,} rows, "
        f"{len(features)} features"
    )

    print(
        "[PASS] Missing and infinite value checks"
    )

    return frame, features


# ============================================================
# OUTLIER STATISTICS
# ============================================================

def analyze_feature_outliers(
    horizon,
    feature,
    values,
    y
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    n = len(values)

    positive = y == 1
    negative = y == 0

    n_positive = int(positive.sum())
    n_negative = int(negative.sum())

    mean = float(values.mean())
    std = float(values.std(ddof=0))

    q1, median, q3 = np.quantile(
        values,
        [0.25, 0.50, 0.75]
    )

    iqr = float(q3 - q1)

    mad = float(
        np.median(
            np.abs(values - median)
        )
    )

    iqr_valid = iqr > EPS
    zscore_valid = std > EPS
    mad_valid = mad > EPS

    iqr_lower = (
        q1 - IQR_MULTIPLIER * iqr
    )

    iqr_upper = (
        q3 + IQR_MULTIPLIER * iqr
    )

    extreme_lower = (
        q1 - EXTREME_IQR_MULTIPLIER * iqr
    )

    extreme_upper = (
        q3 + EXTREME_IQR_MULTIPLIER * iqr
    )

    masks = {}

    # --------------------------------------------------------
    # IQR
    # --------------------------------------------------------

    if iqr_valid:

        masks["iqr"] = (
            values < iqr_lower,
            values > iqr_upper
        )

        masks["extreme_iqr"] = (
            values < extreme_lower,
            values > extreme_upper
        )

    else:

        masks["iqr"] = None
        masks["extreme_iqr"] = None

    # --------------------------------------------------------
    # Z-SCORE
    # --------------------------------------------------------

    if zscore_valid:

        zscore = (
            values - mean
        ) / std

        masks["zscore"] = (
            zscore < -Z_THRESHOLD,
            zscore > Z_THRESHOLD
        )

    else:

        masks["zscore"] = None

    # --------------------------------------------------------
    # MODIFIED Z-SCORE
    # --------------------------------------------------------

    if mad_valid:

        modified_z = (
            0.67448975
            * (values - median)
            / mad
        )

        masks["modified_zscore"] = (
            modified_z < -MODIFIED_Z_THRESHOLD,
            modified_z > MODIFIED_Z_THRESHOLD
        )

    else:

        masks["modified_zscore"] = None

    # --------------------------------------------------------
    # GENERAL STATISTICS
    # --------------------------------------------------------

    record = {
        "horizon": horizon,
        "feature": feature,
        "normalized_feature":
            normalize_feature(feature),
        "feature_type":
            classify_feature(feature),
        "source_variable":
            get_source_variable(feature),
        "rolling_window":
            get_window(feature),
        "rows": n,
        "positive_rows": n_positive,
        "negative_rows": n_negative,
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": mean,
        "std": std,
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "iqr": iqr,
        "mad": mad,
        "zero_count":
            int((values == 0).sum()),
        "zero_percent":
            percentage(
                (values == 0).sum(),
                n
            ),
        "iqr_valid": iqr_valid,
        "zscore_valid": zscore_valid,
        "modified_zscore_valid": mad_valid,
        "iqr_lower_bound":
            float(iqr_lower)
            if iqr_valid else np.nan,
        "iqr_upper_bound":
            float(iqr_upper)
            if iqr_valid else np.nan,
        "extreme_iqr_lower_bound":
            float(extreme_lower)
            if iqr_valid else np.nan,
        "extreme_iqr_upper_bound":
            float(extreme_upper)
            if iqr_valid else np.nan
    }

    class_records = []

    # --------------------------------------------------------
    # OUTLIER COUNTS BY METHOD
    # --------------------------------------------------------

    for method, pair in masks.items():

        if pair is None:

            for suffix in [
                "lower_count",
                "upper_count",
                "count",
                "percent",
                "positive_percent",
                "negative_percent",
                "positive_rate_difference_pp"
            ]:

                record[
                    f"{method}_{suffix}"
                ] = np.nan

            continue

        lower, upper = pair

        outlier = lower | upper

        count = int(outlier.sum())

        positive_count = int(
            (outlier & positive).sum()
        )

        negative_count = int(
            (outlier & negative).sum()
        )

        positive_percent = percentage(
            positive_count,
            n_positive
        )

        negative_percent = percentage(
            negative_count,
            n_negative
        )

        record[f"{method}_lower_count"] = (
            int(lower.sum())
        )

        record[f"{method}_upper_count"] = (
            int(upper.sum())
        )

        record[f"{method}_count"] = count

        record[f"{method}_percent"] = (
            percentage(count, n)
        )

        record[f"{method}_positive_percent"] = (
            positive_percent
        )

        record[f"{method}_negative_percent"] = (
            negative_percent
        )

        record[
            f"{method}_positive_rate_difference_pp"
        ] = (
            positive_percent
            - negative_percent
        )

        # Compare lower, upper and total separately.

        for direction, mask in [
            ("Lower", lower),
            ("Upper", upper),
            ("Total", outlier)
        ]:

            direction_count = int(mask.sum())

            pos_count = int(
                (mask & positive).sum()
            )

            neg_count = int(
                (mask & negative).sum()
            )

            pos_rate = percentage(
                pos_count,
                n_positive
            )

            neg_rate = percentage(
                neg_count,
                n_negative
            )

            class_records.append({
                "horizon": horizon,
                "feature": feature,
                "feature_type":
                    classify_feature(feature),
                "source_variable":
                    get_source_variable(feature),
                "method": method,
                "direction": direction,
                "outlier_count":
                    direction_count,
                "positive_outlier_count":
                    pos_count,
                "negative_outlier_count":
                    neg_count,
                "positive_outlier_percent":
                    pos_rate,
                "negative_outlier_percent":
                    neg_rate,
                "rate_difference_pp":
                    pos_rate - neg_rate,
                "positive_rate_among_outliers":
                    percentage(
                        pos_count,
                        direction_count
                    ),
                "training_positive_rate":
                    percentage(n_positive, n)
            })

    # --------------------------------------------------------
    # AGREEMENT BETWEEN METHODS
    # --------------------------------------------------------

    valid_masks = [
        pair[0] | pair[1]
        for pair in masks.values()
        if pair is not None
    ]

    if valid_masks:

        any_outlier = np.logical_or.reduce(
            valid_masks
        )

        all_outlier = np.logical_and.reduce(
            valid_masks
        )

        record["any_method_count"] = (
            int(any_outlier.sum())
        )

        record["any_method_percent"] = (
            percentage(
                any_outlier.sum(),
                n
            )
        )

        record["all_valid_methods_count"] = (
            int(all_outlier.sum())
        )

        record["all_valid_methods_percent"] = (
            percentage(
                all_outlier.sum(),
                n
            )
        )

    else:

        record["any_method_count"] = np.nan
        record["any_method_percent"] = np.nan

        record["all_valid_methods_count"] = np.nan
        record["all_valid_methods_percent"] = np.nan

    record["valid_method_count"] = len(
        valid_masks
    )

    return record, class_records


# ============================================================
# PHYSICAL AND MATHEMATICAL CHECKS
# ============================================================

def analyze_physical_consistency(
    horizon,
    frame,
    features
):

    checks = []
    examples = []

    def add_check(
        check_name,
        feature,
        invalid,
        rule
    ):

        invalid = np.asarray(
            invalid,
            dtype=bool
        )

        count = int(invalid.sum())

        checks.append({
            "horizon": horizon,
            "check": check_name,
            "feature": feature,
            "rule": rule,
            "checked_rows": len(frame),
            "invalid_rows": count,
            "invalid_percent":
                percentage(count, len(frame)),
            "status":
                "PASS" if count == 0 else "REVIEW"
        })

        if count > 0:

            positions = np.flatnonzero(
                invalid
            )[:10]

            for pos in positions:

                row = frame.iloc[pos]

                examples.append({
                    "horizon": horizon,
                    "check": check_name,
                    "feature": feature,
                    "cell_id": row["cell_id"],
                    "date": row["date"],
                    "value":
                        row[feature]
                        if feature in frame.columns
                        else np.nan,
                    "target": row[TARGET],
                    "rule": rule
                })

    nonnegative_sources = {
        "precipitation_sum",
        "wind_speed_max",
        "wind_gusts_max",
        "evapotranspiration_et0",
        "vpd_max",
        "soil_moisture_surface",
        "soil_moisture_root_zone"
    }

    for feature in features:

        values = frame[feature].to_numpy(
            dtype=np.float64
        )

        source = get_source_variable(feature)

        # All rolling standard deviations
        # must be nonnegative.

        if "_roll_std_" in feature:

            add_check(
                "Nonnegative standard deviation",
                feature,
                values < -PHYSICAL_TOLERANCE,
                "Rolling std >= 0"
            )

            continue

        # Humidity in percent.

        if source == "humidity_mean":

            add_check(
                "Humidity bounds",
                feature,
                (
                    (values < -PHYSICAL_TOLERANCE)
                    |
                    (values > 100 + PHYSICAL_TOLERANCE)
                ),
                "0 <= humidity <= 100"
            )

        # Nonnegative environmental quantities.

        if source in nonnegative_sources:

            add_check(
                "Nonnegative environmental value",
                feature,
                values < -PHYSICAL_TOLERANCE,
                "Value >= 0"
            )

        # Volumetric soil moisture.
        # Applicable to lag/mean/min/max.

        if source in [
            "soil_moisture_surface",
            "soil_moisture_root_zone"
        ]:

            add_check(
                "Soil moisture upper bound",
                feature,
                values > 1 + PHYSICAL_TOLERANCE,
                "Volumetric soil moisture <= 1"
            )

        # Calendar bounds.

        if feature == "month":

            add_check(
                "Month bounds",
                feature,
                (
                    (values < 1)
                    | (values > 12)
                    | (values != np.floor(values))
                ),
                "Integer month in [1, 12]"
            )

        if feature == "day_of_year":

            add_check(
                "Day of year bounds",
                feature,
                (
                    (values < 1)
                    | (values > 366)
                    | (values != np.floor(values))
                ),
                "Integer day of year in [1, 366]"
            )

        if feature == "season":

            add_check(
                "Season bounds",
                feature,
                ~np.isin(values, [0, 1, 2, 3]),
                "Season in {0, 1, 2, 3}"
            )

        if feature.endswith(
            ("_sin", "_cos")
        ):

            add_check(
                "Cyclic encoding bounds",
                feature,
                np.abs(values)
                > 1 + PHYSICAL_TOLERANCE,
                "Cyclic encoding in [-1, 1]"
            )

    # --------------------------------------------------------
    # ROLLING MIN <= MEAN <= MAX
    # --------------------------------------------------------

    sources = sorted({
        get_source_variable(feature)
        for feature in features
        if "_roll_" in feature
    })

    for source in sources:

        for window in WINDOWS:

            minimum = (
                f"{source}_roll_min_{window}"
            )

            mean = (
                f"{source}_roll_mean_{window}"
            )

            maximum = (
                f"{source}_roll_max_{window}"
            )

            if all(
                f in frame.columns
                for f in [minimum, mean]
            ):

                invalid = (
                    frame[minimum].to_numpy(
                        dtype=np.float64
                    )
                    >
                    frame[mean].to_numpy(
                        dtype=np.float64
                    )
                    + PHYSICAL_TOLERANCE
                )

                add_check(
                    "Rolling minimum <= mean",
                    minimum,
                    invalid,
                    f"{minimum} <= {mean}"
                )

            if all(
                f in frame.columns
                for f in [mean, maximum]
            ):

                invalid = (
                    frame[mean].to_numpy(
                        dtype=np.float64
                    )
                    >
                    frame[maximum].to_numpy(
                        dtype=np.float64
                    )
                    + PHYSICAL_TOLERANCE
                )

                add_check(
                    "Rolling mean <= maximum",
                    mean,
                    invalid,
                    f"{mean} <= {maximum}"
                )

            if all(
                f in frame.columns
                for f in [minimum, maximum]
            ):

                invalid = (
                    frame[minimum].to_numpy(
                        dtype=np.float64
                    )
                    >
                    frame[maximum].to_numpy(
                        dtype=np.float64
                    )
                    + PHYSICAL_TOLERANCE
                )

                add_check(
                    "Rolling minimum <= maximum",
                    minimum,
                    invalid,
                    f"{minimum} <= {maximum}"
                )

    # --------------------------------------------------------
    # TEMPERATURE AND WIND CONSISTENCY
    # --------------------------------------------------------

    temp_max = f"temp_max_lag_{horizon}"
    temp_mean = f"temp_mean_lag_{horizon}"

    add_check(
        "Maximum temperature >= mean",
        temp_max,
        (
            frame[temp_max].to_numpy(
                dtype=np.float64
            )
            + PHYSICAL_TOLERANCE
            <
            frame[temp_mean].to_numpy(
                dtype=np.float64
            )
        ),
        f"{temp_max} >= {temp_mean}"
    )

    gust = f"wind_gusts_max_lag_{horizon}"
    wind = f"wind_speed_max_lag_{horizon}"

    add_check(
        "Wind gust consistency",
        gust,
        (
            frame[gust].to_numpy(
                dtype=np.float64
            )
            + PHYSICAL_TOLERANCE
            <
            frame[wind].to_numpy(
                dtype=np.float64
            )
        ),
        f"{gust} >= {wind}; review if violated"
    )

    # --------------------------------------------------------
    # CYCLIC ENCODING CONSISTENCY
    # --------------------------------------------------------

    for prefix in ["month", "day_of_year"]:

        sine = f"{prefix}_sin"
        cosine = f"{prefix}_cos"

        s = frame[sine].to_numpy(
            dtype=np.float64
        )

        c = frame[cosine].to_numpy(
            dtype=np.float64
        )

        add_check(
            "Cyclic unit circle",
            sine,
            np.abs(
                s ** 2 + c ** 2 - 1
            ) > PHYSICAL_TOLERANCE,
            f"{sine}^2 + {cosine}^2 = 1"
        )

    return (
        pd.DataFrame(checks),
        pd.DataFrame(
            examples,
            columns=[
                "horizon",
                "check",
                "feature",
                "cell_id",
                "date",
                "value",
                "target",
                "rule"
            ]
        )
    )


# ============================================================
# SCALING REVIEW
# ============================================================

def create_scaling_review(statistics):

    records = []

    for _, row in statistics.iterrows():

        feature_type = row["feature_type"]

        if feature_type not in [
            "Lag",
            "Rolling"
        ]:
            continue

        reasons = []

        if not row["iqr_valid"]:
            reasons.append("Zero IQR")

        if not row["modified_zscore_valid"]:
            reasons.append("Zero MAD")

        if row["zero_percent"] >= 50:
            reasons.append("Zero-inflated")

        if (
            pd.notna(row["iqr_percent"])
            and row["iqr_percent"] >= 5
        ):
            reasons.append("High IQR outlier rate")

        if (
            pd.notna(row["zscore_percent"])
            and row["zscore_percent"] >= 3
        ):
            reasons.append("High Z-score outlier rate")

        if (
            pd.notna(row["modified_zscore_percent"])
            and row["modified_zscore_percent"] >= 5
        ):
            reasons.append(
                "High modified Z-score outlier rate"
            )

        if not row["iqr_valid"]:

            recommendation = (
                "Review zero inflation; "
                "RobustScaler may have zero IQR"
            )

        elif reasons:

            recommendation = (
                "Compare StandardScaler "
                "and RobustScaler experimentally"
            )

        else:

            recommendation = (
                "StandardScaler baseline"
            )

        records.append({
            "horizon": row["horizon"],
            "feature": row["feature"],
            "source_variable":
                row["source_variable"],
            "std": row["std"],
            "iqr": row["iqr"],
            "mad": row["mad"],
            "zero_percent":
                row["zero_percent"],
            "iqr_outlier_percent":
                row["iqr_percent"],
            "zscore_outlier_percent":
                row["zscore_percent"],
            "modified_zscore_outlier_percent":
                row["modified_zscore_percent"],
            "review_candidate":
                bool(reasons),
            "review_reasons":
                "; ".join(reasons),
            "recommendation":
                recommendation
        })

    return pd.DataFrame(records)


# ============================================================
# SUMMARY TABLES
# ============================================================

def create_method_summary(
    horizon,
    statistics
):

    dynamic = statistics[
        statistics["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    records = []

    for method in METHODS:

        rates = dynamic[
            f"{method}_percent"
        ]

        counts = dynamic[
            f"{method}_count"
        ]

        valid = rates.notna()

        records.append({
            "horizon": horizon,
            "method": method,
            "dynamic_features": len(dynamic),
            "applicable_features":
                int(valid.sum()),
            "not_applicable_features":
                int((~valid).sum()),
            "features_with_outliers":
                int((rates > 0).sum()),
            "features_above_5_percent":
                int((rates >= 5).sum()),
            "features_above_10_percent":
                int((rates >= 10).sum()),
            "mean_outlier_percent":
                rates.mean(),
            "median_outlier_percent":
                rates.median(),
            "max_outlier_percent":
                rates.max(),
            "flagged_feature_values":
                counts.sum(min_count=1),
            "applicable_feature_values":
                int(
                    dynamic.loc[
                        valid,
                        "rows"
                    ].sum()
                )
        })

    return pd.DataFrame(records)


def create_source_summary(statistics):

    dynamic = statistics[
        statistics["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    columns = [
        f"{method}_percent"
        for method in METHODS
    ]

    return (
        dynamic
        .groupby(
            [
                "horizon",
                "source_variable"
            ],
            as_index=False
        )[columns]
        .mean()
    )


# ============================================================
# FIGURE 1 - METHOD COMPARISON
# ============================================================

def plot_method_comparison(
    horizon,
    summary,
    figures
):

    labels = [
        "IQR 1.5",
        "IQR 3.0",
        "Z-score",
        "Modified Z"
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(
        labels,
        summary["mean_outlier_percent"],
        color=[
            "#4785D1",
            "#9275C7",
            "#25A18E",
            "#E4AC43"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    ax.set_ylabel(
        "Mean flagged values per applicable feature (%)"
    )

    ax.set_title(
        f"Outlier Detection Methods - {horizon}d"
    )

    ax.margins(y=0.2)

    save_figure(
        fig,
        figures / "01_outlier_method_comparison.png"
    )


# ============================================================
# FIGURE 2 - TOP IQR OUTLIER FEATURES
# ============================================================

def plot_top_iqr_features(
    horizon,
    statistics,
    figures
):

    dynamic = statistics[
        statistics["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    top = (
        dynamic
        .dropna(subset=["iqr_percent"])
        .nlargest(TOP_N, "iqr_percent")
        .sort_values("iqr_percent")
    )

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    bars = ax.barh(
        top["feature"],
        top["iqr_percent"],
        color="#4785D1"
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=8
    )

    ax.set_xlabel(
        "IQR outlier rate (%)"
    )

    ax.set_title(
        f"Top {TOP_N} IQR Outlier Features"
        f" - {horizon}d"
    )

    ax.margins(x=0.18)

    save_figure(
        fig,
        figures / "02_top_iqr_outlier_features.png"
    )


# ============================================================
# FIGURE 3 - CLASS COMPARISON
# ============================================================

def plot_class_comparison(
    horizon,
    class_comparison,
    figures
):

    selected = class_comparison[
        class_comparison["method"].eq("iqr")
        & class_comparison["direction"].eq("Total")
        & class_comparison["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ].copy()

    selected["absolute_difference"] = (
        selected["rate_difference_pp"].abs()
    )

    selected = (
        selected
        .nlargest(
            15,
            "absolute_difference"
        )
        .sort_values(
            "absolute_difference"
        )
    )

    positions = np.arange(len(selected))

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    ax.barh(
        positions - 0.18,
        selected["negative_outlier_percent"],
        height=0.35,
        label="No detection",
        color="#4785D1"
    )

    ax.barh(
        positions + 0.18,
        selected["positive_outlier_percent"],
        height=0.35,
        label="Fire detection",
        color="#D97757"
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        selected["feature"]
    )

    ax.set_xlabel(
        "Within-class outlier rate (%)"
    )

    ax.set_title(
        f"Outlier Rates by Target Class"
        f" - {horizon}d"
    )

    ax.legend()

    save_figure(
        fig,
        figures / "03_class_outlier_comparison.png"
    )


# ============================================================
# FIGURE 4 - LOWER AND UPPER OUTLIERS
# ============================================================

def plot_directional_outliers(
    horizon,
    class_comparison,
    figures
):

    selected = class_comparison[
        class_comparison["method"].eq("iqr")
        & class_comparison["direction"].isin(
            ["Lower", "Upper"]
        )
        & class_comparison["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ].copy()

    selected["absolute_difference"] = (
        selected["rate_difference_pp"].abs()
    )

    selected = (
        selected
        .nlargest(
            15,
            "absolute_difference"
        )
        .sort_values(
            "absolute_difference"
        )
    )

    labels = (
        selected["feature"]
        + " ["
        + selected["direction"]
        + "]"
    )

    values = selected[
        "rate_difference_pp"
    ]

    colors = [
        "#D97757" if value > 0 else "#4785D1"
        for value in values
    ]

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        labels,
        values,
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Positive minus negative outlier rate"
        " (percentage points)"
    )

    ax.set_title(
        f"Directional Outlier Differences"
        f" - {horizon}d"
    )

    save_figure(
        fig,
        figures / "04_directional_outlier_differences.png"
    )


# ============================================================
# FIGURE 5 - SOURCE VARIABLE HEATMAP
# ============================================================

def plot_source_heatmap(
    horizon,
    source_summary,
    figures
):

    columns = [
        f"{method}_percent"
        for method in METHODS
    ]

    matrix = source_summary.set_index(
        "source_variable"
    )[columns]

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    image = ax.imshow(
        np.ma.masked_invalid(
            matrix.to_numpy()
        ),
        cmap="YlOrRd",
        aspect="auto"
    )

    ax.set_xticks(
        range(len(columns))
    )

    ax.set_xticklabels([
        "IQR 1.5",
        "IQR 3.0",
        "Z-score",
        "Modified Z"
    ])

    ax.set_yticks(
        range(len(matrix))
    )

    ax.set_yticklabels(
        matrix.index
    )

    for i in range(len(matrix)):

        for j in range(len(columns)):

            value = matrix.iat[i, j]

            label = (
                f"{value:.2f}"
                if np.isfinite(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=9
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean outlier rate (%)"
    )

    ax.set_title(
        f"Outliers by Source Variable"
        f" - {horizon}d"
    )

    save_figure(
        fig,
        figures / "05_source_outlier_heatmap.png"
    )


# ============================================================
# ANALYZE ONE HORIZON
# ============================================================

def analyze_horizon(horizon):

    tables, figures = get_paths(horizon)

    frame, features = load_training_data(
        horizon
    )

    y = frame[TARGET].to_numpy()

    statistics_records = []
    class_records = []

    print("[RUNNING] Feature outlier analysis")

    for index, feature in enumerate(
        features,
        start=1
    ):

        record, comparisons = (
            analyze_feature_outliers(
                horizon,
                feature,
                frame[feature].to_numpy(),
                y
            )
        )

        statistics_records.append(record)

        class_records.extend(comparisons)

        if (
            index % 30 == 0
            or index == len(features)
        ):

            print(
                f"  Analyzed "
                f"{index}/{len(features)} features"
            )

    statistics = pd.DataFrame(
        statistics_records
    )

    class_comparison = pd.DataFrame(
        class_records
    )

    physical_checks, physical_examples = (
        analyze_physical_consistency(
            horizon,
            frame,
            features
        )
    )

    scaling_review = create_scaling_review(
        statistics
    )

    method_summary = create_method_summary(
        horizon,
        statistics
    )

    source_summary = create_source_summary(
        statistics
    )

    dynamic = statistics[
        statistics["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    # --------------------------------------------------------
    # DEGENERATE DISTRIBUTIONS
    # --------------------------------------------------------

    degenerate = dynamic[
        ~dynamic["iqr_valid"]
        | ~dynamic["modified_zscore_valid"]
    ].copy()

    high_outliers = dynamic[
        (
            dynamic["iqr_percent"] >= 10
        )
        |
        (
            dynamic["modified_zscore_percent"] >= 10
        )
    ].copy()

    directional = class_comparison[
        class_comparison["feature_type"].isin(
            ["Lag", "Rolling"]
        )
        & class_comparison["direction"].isin(
            ["Lower", "Upper"]
        )
    ].copy()

    directional["absolute_difference_pp"] = (
        directional["rate_difference_pp"].abs()
    )

    directional = directional.sort_values(
        "absolute_difference_pp",
        ascending=False
    )

    # --------------------------------------------------------
    # SAVE TABLES
    # --------------------------------------------------------

    outputs = {
        "feature_outlier_statistics.csv":
            statistics,

        "outlier_method_summary.csv":
            method_summary,

        "class_outlier_comparison.csv":
            class_comparison,

        "directional_outlier_comparison.csv":
            directional,

        "source_outlier_summary.csv":
            source_summary,

        "physical_consistency_checks.csv":
            physical_checks,

        "physical_violation_examples.csv":
            physical_examples,

        "degenerate_distribution_review.csv":
            degenerate,

        "high_outlier_features.csv":
            high_outliers,

        "scaling_review.csv":
            scaling_review
    }

    for filename, table in outputs.items():

        table.to_csv(
            tables / filename,
            index=False
        )

    # --------------------------------------------------------
    # FIGURES
    # --------------------------------------------------------

    plot_method_comparison(
        horizon,
        method_summary,
        figures
    )

    plot_top_iqr_features(
        horizon,
        statistics,
        figures
    )

    plot_class_comparison(
        horizon,
        class_comparison,
        figures
    )

    plot_directional_outliers(
        horizon,
        class_comparison,
        figures
    )

    plot_source_heatmap(
        horizon,
        source_summary,
        figures
    )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\nOUTLIER METHOD SUMMARY")

    print(
        method_summary[
            [
                "method",
                "applicable_features",
                "not_applicable_features",
                "features_with_outliers",
                "mean_outlier_percent",
                "max_outlier_percent"
            ]
        ].to_string(index=False)
    )

    print("\nTOP 10 IQR OUTLIER FEATURES")

    print(
        dynamic.nlargest(
            10,
            "iqr_percent"
        )[
            [
                "feature",
                "iqr_percent",
                "extreme_iqr_percent",
                "zscore_percent",
                "modified_zscore_percent"
            ]
        ].to_string(index=False)
    )

    print("\nTOP 10 DIRECTIONAL CLASS DIFFERENCES")

    print(
        directional.head(10)[
            [
                "feature",
                "method",
                "direction",
                "positive_outlier_percent",
                "negative_outlier_percent",
                "rate_difference_pp"
            ]
        ].to_string(index=False)
    )

    print("\nZERO IQR / ZERO MAD REVIEW")

    if degenerate.empty:

        print("No candidates")

    else:

        print(
            degenerate[
                [
                    "feature",
                    "zero_percent",
                    "iqr",
                    "mad",
                    "iqr_valid",
                    "modified_zscore_valid"
                ]
            ].to_string(index=False)
        )

    print("\nPHYSICAL CONSISTENCY")

    print(
        f"Checks: {len(physical_checks)}"
    )

    print(
        "Passed: "
        f"{physical_checks['status'].eq('PASS').sum()}"
    )

    print(
        "Review required: "
        f"{physical_checks['status'].eq('REVIEW').sum()}"
    )

    print(
        "Flagged check-row occurrences: "
        f"{physical_checks['invalid_rows'].sum():,}"
    )

    flagged = physical_checks[
        physical_checks["status"].eq(
            "REVIEW"
        )
    ]

    if not flagged.empty:

        print(
            flagged.to_string(index=False)
        )

    print("\nSCALING REVIEW")

    print(
        "Dynamic features: "
        f"{len(scaling_review)}"
    )

    print(
        "Review candidates: "
        f"{scaling_review['review_candidate'].sum()}"
    )

    summary = {
        "horizon": horizon,
        "training_rows": len(frame),
        "features": len(features),
        "dynamic_features": len(dynamic),
        "analyzed_feature_values":
            len(frame) * len(features),
        "zero_iqr_features":
            int((~dynamic["iqr_valid"]).sum()),
        "zero_mad_features":
            int(
                (~dynamic[
                    "modified_zscore_valid"
                ]).sum()
            ),
        "high_outlier_features":
            len(high_outliers),
        "scaling_review_candidates":
            int(
                scaling_review[
                    "review_candidate"
                ].sum()
            ),
        "physical_checks":
            len(physical_checks),
        "physical_passed":
            int(
                physical_checks[
                    "status"
                ].eq("PASS").sum()
            ),
        "physical_review_required":
            int(
                physical_checks[
                    "status"
                ].eq("REVIEW").sum()
            ),
        "flagged_check_row_occurrences":
            int(
                physical_checks[
                    "invalid_rows"
                ].sum()
            )
    }

    del frame
    gc.collect()

    return {
        "summary": summary,
        "statistics": statistics,
        "method_summary": method_summary,
        "source_summary": source_summary,
        "physical_checks": physical_checks,
        "scaling_review": scaling_review
    }


# ============================================================
# CROSS-HORIZON ANALYSIS
# ============================================================

def analyze_cross_horizon(results):

    base = OUTPUT_DIR / "Horizon_Comparison"

    tables = base / "tables"
    figures = base / "figures"

    for path in [tables, figures]:

        path.mkdir(
            parents=True,
            exist_ok=True
        )

    summaries = pd.DataFrame([
        result["summary"]
        for result in results
    ])

    statistics = pd.concat(
        [
            result["statistics"]
            for result in results
        ],
        ignore_index=True
    )

    methods = pd.concat(
        [
            result["method_summary"]
            for result in results
        ],
        ignore_index=True
    )

    sources = pd.concat(
        [
            result["source_summary"]
            for result in results
        ],
        ignore_index=True
    )

    physical = pd.concat(
        [
            result["physical_checks"]
            for result in results
        ],
        ignore_index=True
    )

    scaling = pd.concat(
        [
            result["scaling_review"]
            for result in results
        ],
        ignore_index=True
    )

    # --------------------------------------------------------
    # ROLLING WINDOW COMPARISON
    # --------------------------------------------------------

    rolling = statistics[
        statistics["feature_type"].eq(
            "Rolling"
        )
    ]

    window_summary = (
        rolling
        .groupby(
            [
                "horizon",
                "rolling_window"
            ],
            as_index=False
        )[
            [
                f"{method}_percent"
                for method in METHODS
            ]
        ]
        .mean()
    )

    # --------------------------------------------------------
    # COMMON DEGENERATE FEATURES
    # --------------------------------------------------------

    dynamic = statistics[
        statistics["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ].copy()

    dynamic["zero_iqr"] = (
        ~dynamic["iqr_valid"]
    )

    dynamic["zero_mad"] = (
        ~dynamic["modified_zscore_valid"]
    )

    consistency = (
        dynamic
        .groupby(
            "normalized_feature",
            as_index=False
        )
        .agg(
            horizon_count=(
                "horizon",
                "nunique"
            ),
            zero_iqr_horizon_count=(
                "zero_iqr",
                "sum"
            ),
            zero_mad_horizon_count=(
                "zero_mad",
                "sum"
            ),
            mean_zero_percent=(
                "zero_percent",
                "mean"
            )
        )
    )

    consistency = consistency[
        (
            consistency[
                "zero_iqr_horizon_count"
            ] > 0
        )
        |
        (
            consistency[
                "zero_mad_horizon_count"
            ] > 0
        )
    ]

    # --------------------------------------------------------
    # SAVE CROSS-HORIZON TABLES
    # --------------------------------------------------------

    outputs = {
        "horizon_outlier_summary.csv":
            summaries,

        "all_feature_outlier_statistics.csv":
            statistics,

        "all_method_summaries.csv":
            methods,

        "all_source_outlier_summaries.csv":
            sources,

        "all_physical_consistency_checks.csv":
            physical,

        "all_scaling_reviews.csv":
            scaling,

        "rolling_window_outlier_comparison.csv":
            window_summary,

        "degenerate_feature_consistency.csv":
            consistency
    }

    for filename, table in outputs.items():

        table.to_csv(
            tables / filename,
            index=False
        )

    # --------------------------------------------------------
    # FIGURE 1 - METHOD COMPARISON
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for method in METHODS:

        selected = methods[
            methods["method"].eq(method)
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["mean_outlier_percent"],
            marker="o",
            label=method
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Mean outlier rate (%)"
    )

    ax.set_title(
        "Outlier Detection Across Horizons"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures
        / "01_horizon_outlier_comparison.png"
    )

    # --------------------------------------------------------
    # FIGURE 2 - ROLLING WINDOW COMPARISON
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for window in WINDOWS:

        selected = window_summary[
            window_summary[
                "rolling_window"
            ].eq(window)
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["iqr_percent"],
            marker="o",
            label=f"{window}-day window"
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Mean IQR outlier rate (%)"
    )

    ax.set_title(
        "Rolling Window Outlier Comparison"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures
        / "02_rolling_window_outlier_comparison.png"
    )

    # --------------------------------------------------------
    # FIGURE 3 - SOURCE VARIABLE HEATMAP
    # --------------------------------------------------------

    pivot = sources.pivot(
        index="source_variable",
        columns="horizon",
        values="iqr_percent"
    ).reindex(
        columns=HORIZONS
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    image = ax.imshow(
        np.ma.masked_invalid(
            pivot.to_numpy()
        ),
        cmap="YlOrRd",
        aspect="auto"
    )

    ax.set_xticks(
        range(len(HORIZONS))
    )

    ax.set_xticklabels([
        f"{h}d"
        for h in HORIZONS
    ])

    ax.set_yticks(
        range(len(pivot))
    )

    ax.set_yticklabels(
        pivot.index
    )

    for i in range(len(pivot)):

        for j in range(len(HORIZONS)):

            value = pivot.iat[i, j]

            ax.text(
                j,
                i,
                (
                    f"{value:.2f}"
                    if np.isfinite(value)
                    else "N/A"
                ),
                ha="center",
                va="center",
                fontsize=9
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean IQR outlier rate (%)"
    )

    ax.set_title(
        "Source Variable Outliers Across Horizons"
    )

    save_figure(
        fig,
        figures
        / "03_source_outlier_horizon_heatmap.png"
    )

    print("\nCROSS-HORIZON SUMMARY")

    print(
        summaries.to_string(
            index=False
        )
    )

    print("\nCOMMON ZERO IQR / MAD FEATURES")

    print(
        consistency.to_string(
            index=False
        )
    )

    print("\nROLLING WINDOW COMPARISON")

    print(
        window_summary.to_string(
            index=False
        )
    )

    return summaries


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 70)

    print(
        "POST-FE EDA - FEATURE OUTLIER ANALYSIS"
    )

    print("=" * 70)

    print("Dataset: TRAIN ONLY")
    print("Original Parquet files: READ ONLY")
    print("Outlier removal: DISABLED")
    print("Value modification: DISABLED")

    results = []

    for horizon in HORIZONS:

        print("\n" + "=" * 70)

        print(
            f"HORIZON: {horizon} DAYS"
        )

        print("=" * 70)

        result = analyze_horizon(
            horizon
        )

        results.append(result)

        gc.collect()

    summaries = analyze_cross_horizon(
        results
    )

    print("\n" + "=" * 70)

    print("FINAL OUTLIER ANALYSIS SUMMARY")

    print("=" * 70)

    print(
        f"Horizons: {len(results)}"
    )

    print(
        "Total feature analyses: "
        f"{summaries['features'].sum():,}"
    )

    print(
        "Analyzed feature values: "
        f"{summaries['analyzed_feature_values'].sum():,}"
    )

    print(
        "Physical consistency checks: "
        f"{summaries['physical_checks'].sum():,}"
    )

    print(
        "Passed physical checks: "
        f"{summaries['physical_passed'].sum():,}"
    )

    print(
        "Checks requiring review: "
        f"{summaries['physical_review_required'].sum():,}"
    )

    print(
        "Flagged check-row occurrences: "
        f"{summaries['flagged_check_row_occurrences'].sum():,}"
    )

    print("\nRemoved rows: 0")
    print("Modified values: 0")
    print("Removed features: 0")

    print(
        f"\nReports saved to: {OUTPUT_DIR}"
    )

    elapsed = (
        time.perf_counter() - start
    )

    print(
        f"Elapsed time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(
        "\nFEATURE OUTLIER ANALYSIS "
        "COMPLETED SUCCESSFULLY"
    )

    if summaries[
        "physical_review_required"
    ].sum() > 0:

        print(
            "[REVIEW] Physical consistency "
            "candidates require inspection."
        )


if __name__ == "__main__":
    main()
