
from pathlib import Path
import gc
import re
import time
from itertools import combinations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.stats import rankdata, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "data/processed/model_ready"

EDA_DIR = (
    ROOT / "outputs/EDA/Post_Feature_Engineering"
)

OUTPUT_DIR = EDA_DIR / "Horizon_Comparison"

TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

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

TOP_N = 20
EPS = 1e-12

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10
})


# ============================================================
# HELPERS
# ============================================================

def create_directories():

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


def normalize_feature(feature):

    return re.sub(
        r"_lag_\d+$",
        "_lag",
        feature
    )


def classify_feature(feature):

    if feature in CALENDAR:
        return "Calendar"

    if feature in STATIC:
        return "Static"

    if "_roll_" in feature:
        return "Rolling"

    if "_lag_" in feature or feature.endswith("_lag"):
        return "Lag"

    raise ValueError(
        f"Unknown feature: {feature}"
    )

def get_source(feature):

    if "_roll_" in feature:
        return feature.split("_roll_")[0]

    if "_lag_" in feature:
        return feature.split("_lag_")[0]

    if feature.endswith("_lag"):
        return feature[:-4]

    return feature


def get_window(feature):

    match = re.search(
        r"_roll_[a-z]+_(\d+)$",
        feature
    )

    return int(match.group(1)) if match else 0


def get_statistic(feature):

    match = re.search(
        r"_roll_([a-z]+)_\d+$",
        feature
    )

    return match.group(1) if match else "N/A"


def save_table(frame, filename):

    path = TABLE_DIR / filename

    frame.to_csv(
        path,
        index=False
    )

    print(f"[SAVED] {filename}")


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {filename}")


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
            f"Expected {EXPECTED_FEATURES} features, "
            f"got {len(features)}"
        )

    normalized = [
        normalize_feature(f)
        for f in features
    ]

    if len(set(normalized)) != len(normalized):

        raise ValueError(
            "Duplicate normalized feature names"
        )

    frame = pd.read_parquet(
        path,
        columns=[
            "cell_id",
            "date",
            TARGET
        ] + features
    )

    frame["date"] = pd.to_datetime(
        frame["date"]
    )

    if len(frame) != EXPECTED_ROWS:

        raise ValueError(
            "Unexpected training row count"
        )

    if frame[
        ["cell_id", "date"]
    ].duplicated().any():

        raise ValueError(
            "Duplicate cell-date keys"
        )

    if not frame[TARGET].isin([0, 1]).all():

        raise ValueError(
            "Invalid target values"
        )

    if frame[TARGET].nunique() != 2:

        raise ValueError(
            "Both target classes required"
        )

    frame = frame.sort_values(
        ["cell_id", "date"]
    ).reset_index(drop=True)

    print(
        f"[LOADED] {len(frame):,} rows, "
        f"{len(features)} features"
    )

    return frame, features


# ============================================================
# FEATURE-TARGET RELATIONSHIP
# ============================================================

def analyze_feature(
    horizon,
    feature,
    values,
    y
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if not np.isfinite(values).all():

        raise ValueError(
            f"Invalid values: {feature}"
        )

    positive = values[y == 1]
    negative = values[y == 0]

    n_positive = len(positive)
    n_negative = len(negative)

    mean = float(values.mean())
    std = float(values.std(ddof=0))

    mean_positive = float(
        positive.mean()
    )

    mean_negative = float(
        negative.mean()
    )

    std_positive = float(
        positive.std(ddof=1)
    )

    std_negative = float(
        negative.std(ddof=1)
    )

    p = n_positive / len(values)
    q = n_negative / len(values)

    # Point-biserial correlation:
    # Pearson correlation with binary target.

    if std > EPS:

        correlation = (
            (mean_positive - mean_negative)
            / std
            * np.sqrt(p * q)
        )

    else:

        correlation = np.nan

    # Univariate ROC-AUC using average ranks.
    # This is descriptive, not model performance.

    ranks = rankdata(
        values,
        method="average"
    )

    rank_sum = ranks[y == 1].sum()

    auc = (
        rank_sum
        - n_positive * (n_positive + 1) / 2
    ) / (
        n_positive * n_negative
    )

    auc = float(np.clip(auc, 0, 1))

    # Direction-independent discrimination.

    directional_auc = max(
        auc,
        1 - auc
    )

    # Cohen's d using pooled standard deviation.

    pooled_std = np.sqrt(
        (
            (n_positive - 1)
            * std_positive ** 2
            +
            (n_negative - 1)
            * std_negative ** 2
        )
        /
        (n_positive + n_negative - 2)
    )

    if pooled_std > EPS:

        cohens_d = (
            mean_positive - mean_negative
        ) / pooled_std

    else:

        cohens_d = np.nan

    quantiles = np.quantile(
        values,
        [0.01, 0.25, 0.50, 0.75, 0.99]
    )

    return {
        "horizon": horizon,
        "feature": feature,
        "normalized_feature":
            normalize_feature(feature),
        "feature_type":
            classify_feature(feature),
        "source_variable":
            get_source(feature),
        "rolling_window":
            get_window(feature),
        "rolling_statistic":
            get_statistic(feature),
        "rows": len(values),
        "positive_rows": n_positive,
        "negative_rows": n_negative,
        "mean": mean,
        "std": std,
        "min": float(values.min()),
        "max": float(values.max()),
        "p01": quantiles[0],
        "q1": quantiles[1],
        "median": quantiles[2],
        "q3": quantiles[3],
        "p99": quantiles[4],
        "zero_percent":
            float((values == 0).mean() * 100),
        "positive_mean": mean_positive,
        "negative_mean": mean_negative,
        "positive_median":
            float(np.median(positive)),
        "negative_median":
            float(np.median(negative)),
        "point_biserial": correlation,
        "abs_point_biserial":
            abs(correlation),
        "univariate_auc": auc,
        "direction_independent_auc":
            directional_auc,
        "cohens_d": cohens_d,
        "abs_cohens_d":
            abs(cohens_d)
    }


# ============================================================
# ANALYZE ONE HORIZON
# ============================================================

def analyze_horizon(
    horizon,
    reference_keys=None,
    reference_features=None
):

    frame, features = load_training_data(
        horizon
    )

    keys = frame[
        ["cell_id", "date", TARGET]
    ].copy()

    normalized_features = set(
        normalize_feature(f)
        for f in features
    )

    if reference_keys is not None:

        if not keys.equals(reference_keys):

            raise ValueError(
                f"Key or target mismatch: {horizon}d"
            )

    if reference_features is not None:

        if normalized_features != reference_features:

            raise ValueError(
                f"Feature schema mismatch: {horizon}d"
            )

    print(
        "[PASS] Common keys, targets "
        "and normalized feature schema"
    )

    y = frame[TARGET].to_numpy()

    records = []

    for index, feature in enumerate(
        features,
        start=1
    ):

        record = analyze_feature(
            horizon,
            feature,
            frame[feature].to_numpy(),
            y
        )

        records.append(record)

        if index % 30 == 0:

            print(
                f"  Analyzed "
                f"{index}/{len(features)} features"
            )

    statistics = pd.DataFrame(records)

    statistics["correlation_rank"] = (
        statistics["abs_point_biserial"]
        .rank(
            ascending=False,
            method="average"
        )
    )

    statistics["auc_rank"] = (
        statistics["direction_independent_auc"]
        .rank(
            ascending=False,
            method="average"
        )
    )

    dynamic = statistics[
        statistics["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ].copy()

    summary = {
        "horizon": horizon,
        "training_rows": len(frame),
        "features": len(features),
        "dynamic_features": len(dynamic),
        "positive_rows": int((y == 1).sum()),
        "negative_rows": int((y == 0).sum()),
        "positive_percent":
            float((y == 1).mean() * 100),
        "first_target_date":
            frame["date"].min(),
        "last_target_date":
            frame["date"].max(),
        "first_forecast_origin":
            frame["date"].min()
            - pd.Timedelta(days=horizon),
        "last_forecast_origin":
            frame["date"].max()
            - pd.Timedelta(days=horizon),
        "mean_abs_dynamic_correlation":
            dynamic["abs_point_biserial"].mean(),
        "median_abs_dynamic_correlation":
            dynamic["abs_point_biserial"].median(),
        "max_abs_dynamic_correlation":
            dynamic["abs_point_biserial"].max(),
        "mean_dynamic_auc":
            dynamic["direction_independent_auc"].mean(),
        "max_dynamic_auc":
            dynamic["direction_independent_auc"].max(),
        "mean_abs_dynamic_cohens_d":
            dynamic["abs_cohens_d"].mean()
    }

    print("\nTOP 10 DYNAMIC FEATURES")

    print(
        dynamic.nlargest(
            10,
            "abs_point_biserial"
        )[
            [
                "feature",
                "point_biserial",
                "direction_independent_auc",
                "cohens_d"
            ]
        ].to_string(index=False)
    )

    del frame
    gc.collect()

    return (
        statistics,
        summary,
        keys,
        normalized_features
    )


# ============================================================
# CROSS-HORIZON RANKING STABILITY
# ============================================================

def analyze_ranking_stability(statistics):

    records = []

    groups = {
        "All": statistics,
        "Dynamic": statistics[
            statistics["feature_type"].isin(
                ["Lag", "Rolling"]
            )
        ]
    }

    for group_name, group in groups.items():

        for metric in [
            "abs_point_biserial",
            "direction_independent_auc"
        ]:

            matrix = group.pivot(
                index="normalized_feature",
                columns="horizon",
                values=metric
            )

            for h1, h2 in combinations(
                HORIZONS,
                2
            ):

                paired = matrix[
                    [h1, h2]
                ].dropna()

                correlation = spearmanr(
                    paired[h1],
                    paired[h2]
                ).statistic

                top1 = set(
                    paired[h1]
                    .nlargest(TOP_N)
                    .index
                )

                top2 = set(
                    paired[h2]
                    .nlargest(TOP_N)
                    .index
                )

                intersection = len(
                    top1 & top2
                )

                union = len(
                    top1 | top2
                )

                records.append({
                    "feature_group": group_name,
                    "ranking_metric": metric,
                    "horizon_1": h1,
                    "horizon_2": h2,
                    "compared_features":
                        len(paired),
                    "spearman_rank_correlation":
                        correlation,
                    "top_n": TOP_N,
                    "common_top_features":
                        intersection,
                    "top_overlap_percent":
                        intersection / TOP_N * 100,
                    "jaccard_similarity":
                        intersection / union
                        if union else np.nan
                })

    return pd.DataFrame(records)


# ============================================================
# FEATURE RELATIONSHIP CHANGES
# ============================================================

def analyze_feature_changes(statistics):

    correlation = statistics.pivot(
        index="normalized_feature",
        columns="horizon",
        values="point_biserial"
    )

    auc = statistics.pivot(
        index="normalized_feature",
        columns="horizon",
        values="direction_independent_auc"
    )

    records = []

    for feature in correlation.index:

        values = correlation.loc[feature]

        absolute = values.abs()

        auc_values = auc.loc[feature]

        nonzero_signs = np.sign(
            values.dropna()
        )

        nonzero_signs = nonzero_signs[
            nonzero_signs != 0
        ]

        record = {
            "normalized_feature": feature,
            "feature_type":
                classify_feature(feature),
            "source_variable":
                get_source(feature),
            "mean_abs_correlation":
                absolute.mean(),
            "min_abs_correlation":
                absolute.min(),
            "max_abs_correlation":
                absolute.max(),
            "correlation_range":
                absolute.max() - absolute.min(),
            "correlation_std_across_horizons":
                absolute.std(ddof=0),
            "abs_correlation_change_30d_minus_1d":
                absolute[30] - absolute[1],
            "mean_direction_independent_auc":
                auc_values.mean(),
            "auc_change_30d_minus_1d":
                auc_values[30] - auc_values[1],
            "correlation_sign_changed":
                nonzero_signs.nunique() > 1
        }

        for horizon in HORIZONS:

            record[
                f"correlation_{horizon}d"
            ] = values[horizon]

            record[
                f"auc_{horizon}d"
            ] = auc_values[horizon]

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# DISTRIBUTION STABILITY
# ============================================================

def analyze_distribution_stability(statistics):

    records = []

    for feature, group in statistics.groupby(
        "normalized_feature"
    ):

        reference = group[
            group["horizon"].eq(1)
        ].iloc[0]

        for _, row in group.iterrows():

            if row["horizon"] == 1:
                continue

            reference_std = reference["std"]

            if reference_std > EPS:

                standardized_mean_shift = (
                    row["mean"] - reference["mean"]
                ) / reference_std

                std_ratio = (
                    row["std"] / reference_std
                )

                median_shift = (
                    row["median"]
                    - reference["median"]
                ) / reference_std

            else:

                standardized_mean_shift = np.nan
                std_ratio = np.nan
                median_shift = np.nan

            records.append({
                "normalized_feature": feature,
                "feature_type":
                    row["feature_type"],
                "source_variable":
                    row["source_variable"],
                "reference_horizon": 1,
                "comparison_horizon":
                    row["horizon"],
                "standardized_mean_shift":
                    standardized_mean_shift,
                "abs_standardized_mean_shift":
                    abs(standardized_mean_shift),
                "standardized_median_shift":
                    median_shift,
                "std_ratio":
                    std_ratio,
                "zero_percent_difference_pp":
                    row["zero_percent"]
                    - reference["zero_percent"]
            })

    return pd.DataFrame(records)


# ============================================================
# FEATURE SUBSET COMPARISON
# ============================================================

def analyze_feature_subsets(statistics):

    records = []

    for horizon in HORIZONS:

        frame = statistics[
            statistics["horizon"].eq(horizon)
        ].copy()

        dynamic = frame[
            frame["feature_type"].isin(
                ["Lag", "Rolling"]
            )
        ]

        subsets = {
            "Full_180": frame,

            "Dynamic_172": dynamic,

            "Calendar_7": frame[
                frame["feature_type"].eq(
                    "Calendar"
                )
            ],

            "Calendar_Static_8": frame[
                frame["feature_type"].isin(
                    ["Calendar", "Static"]
                )
            ],

            "Lag_Only_12": frame[
                frame["feature_type"].eq("Lag")
            ],

            "Rolling_Only_160": frame[
                frame["feature_type"].eq("Rolling")
            ],

            "Without_Near_Constant_179": frame[
                ~frame["normalized_feature"].eq(
                    "precipitation_sum_roll_min_30"
                )
            ]
        }

        # Lag features plus one rolling window,
        # calendar features and elevation.
        # Each subset contains 60 features.

        for window in WINDOWS:

            subsets[
                f"Lag_Window_{window}_Calendar_Static"
            ] = frame[
                ~frame["feature_type"].eq("Rolling")
                |
                frame["rolling_window"].eq(window)
            ]

        full_top = set(
            frame.nlargest(
                TOP_N,
                "abs_point_biserial"
            )["normalized_feature"]
        )

        for subset_name, subset in subsets.items():

            subset_features = set(
                subset["normalized_feature"]
            )

            retained_top = len(
                full_top & subset_features
            )

            records.append({
                "horizon": horizon,
                "subset": subset_name,
                "feature_count": len(subset),
                "feature_reduction_percent":
                    (
                        1 - len(subset) / len(frame)
                    ) * 100,
                "mean_abs_correlation":
                    subset[
                        "abs_point_biserial"
                    ].mean(),
                "max_abs_correlation":
                    subset[
                        "abs_point_biserial"
                    ].max(),
                "mean_direction_independent_auc":
                    subset[
                        "direction_independent_auc"
                    ].mean(),
                "retained_full_top20_features":
                    retained_top,
                "top20_retention_percent":
                    retained_top / TOP_N * 100,
                "feature_names":
                    ";".join(
                        sorted(subset_features)
                    )
            })

    return pd.DataFrame(records)


# ============================================================
# REUSE PREVIOUS EDA REPORTS
# ============================================================

def load_previous_reports():

    paths = {
        "distribution_summary":
            EDA_DIR
            / "Feature_Distributions"
            / "Horizon_Comparison"
            / "tables"
            / "horizon_distribution_summary.csv",

        "correlation_summary":
            EDA_DIR
            / "Feature_Correlations"
            / "Horizon_Comparison"
            / "tables"
            / "horizon_threshold_comparison.csv",

        "correlation_matrix_similarity":
            EDA_DIR
            / "Feature_Correlations"
            / "Horizon_Comparison"
            / "tables"
            / "horizon_matrix_comparison.csv",

        "outlier_summary":
            EDA_DIR
            / "Feature_Outliers"
            / "Horizon_Comparison"
            / "tables"
            / "horizon_outlier_summary.csv",

        "outlier_methods":
            EDA_DIR
            / "Feature_Outliers"
            / "Horizon_Comparison"
            / "tables"
            / "all_method_summaries.csv"
    }

    reports = {}
    inventory = []

    for name, path in paths.items():

        if path.exists():

            report = pd.read_csv(path)

            reports[name] = report

            inventory.append({
                "report": name,
                "path": str(path),
                "status": "LOADED",
                "rows": len(report),
                "columns": len(report.columns)
            })

            print(f"[LOADED REPORT] {name}")

        else:

            inventory.append({
                "report": name,
                "path": str(path),
                "status": "NOT FOUND",
                "rows": 0,
                "columns": 0
            })

            print(f"[WARNING] Missing report: {path}")

    return reports, pd.DataFrame(inventory)


# ============================================================
# INTEGRATED HORIZON SUMMARY
# ============================================================

def create_integrated_summary(
    summaries,
    reports,
    distribution_stability
):

    integrated = summaries.copy()

    dynamic = distribution_stability[
        distribution_stability[
            "feature_type"
        ].isin(["Lag", "Rolling"])
    ]

    shift_summary = (
        dynamic.groupby(
            "comparison_horizon",
            as_index=False
        )
        .agg(
            mean_abs_standardized_mean_shift=(
                "abs_standardized_mean_shift",
                "mean"
            ),
            max_abs_standardized_mean_shift=(
                "abs_standardized_mean_shift",
                "max"
            )
        )
        .rename(columns={
            "comparison_horizon": "horizon"
        })
    )

    integrated = integrated.merge(
        shift_summary,
        on="horizon",
        how="left",
        validate="one_to_one"
    )

    # The reference horizon has zero shift.

    shift_columns = [
        "mean_abs_standardized_mean_shift",
        "max_abs_standardized_mean_shift"
    ]

    integrated.loc[
        integrated["horizon"].eq(1),
        shift_columns
    ] = 0.0

    for name in [
        "distribution_summary",
        "outlier_summary"
    ]:

        if name not in reports:
            continue

        report = reports[name].copy()

        if "horizon" not in report.columns:

            print(
                f"[WARNING] No horizon column: {name}"
            )

            continue

        if report["horizon"].duplicated().any():

            print(
                f"[WARNING] Non-unique horizon: {name}"
            )

            continue

        report = report.rename(columns={
            column: f"{name}_{column}"
            for column in report.columns
            if column != "horizon"
        })

        integrated = integrated.merge(
            report,
            on="horizon",
            how="left",
            validate="one_to_one"
        )

    if "outlier_methods" in reports:

        methods = reports["outlier_methods"]

        required = {
            "horizon",
            "method",
            "mean_outlier_percent"
        }

        if required.issubset(methods.columns):

            pivot = methods.pivot(
                index="horizon",
                columns="method",
                values="mean_outlier_percent"
            )

            pivot = pivot.add_prefix(
                "mean_outlier_"
            ).reset_index()

            integrated = integrated.merge(
                pivot,
                on="horizon",
                how="left",
                validate="one_to_one"
            )

    return integrated


# ============================================================
# FIGURE 1 - TARGET RELATIONSHIP
# ============================================================

def plot_target_relationship(summaries):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        summaries["horizon"],
        summaries["mean_abs_dynamic_correlation"],
        marker="o",
        label="Mean"
    )

    ax.plot(
        summaries["horizon"],
        summaries["median_abs_dynamic_correlation"],
        marker="s",
        label="Median"
    )

    ax.plot(
        summaries["horizon"],
        summaries["max_abs_dynamic_correlation"],
        marker="^",
        label="Maximum"
    )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Absolute point-biserial correlation"
    )

    ax.set_title(
        "Dynamic Feature–Target Relationships"
    )

    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()

    save_figure(
        fig,
        "01_target_relationship_by_horizon.png"
    )


# ============================================================
# FIGURE 2 - SOURCE VARIABLE HEATMAP
# ============================================================

def plot_source_heatmap(source_summary):

    pivot = source_summary.pivot(
        index="source_variable",
        columns="horizon",
        values="mean_abs_correlation"
    ).reindex(columns=HORIZONS)

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    image = ax.imshow(
        pivot.to_numpy(),
        cmap="YlOrRd",
        aspect="auto",
        vmin=0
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

            ax.text(
                j,
                i,
                f"{pivot.iat[i, j]:.3f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean absolute correlation"
    )

    ax.set_title(
        "Source Variable Relationships Across Horizons"
    )

    save_figure(
        fig,
        "02_source_target_horizon_heatmap.png"
    )


# ============================================================
# FIGURE 3 - ROLLING WINDOW COMPARISON
# ============================================================

def plot_rolling_windows(window_summary):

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
            selected["mean_abs_correlation"],
            marker="o",
            label=f"{window}-day window"
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Mean absolute correlation"
    )

    ax.set_title(
        "Rolling Window–Target Relationships"
    )

    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()

    save_figure(
        fig,
        "03_rolling_window_target_comparison.png"
    )


# ============================================================
# FIGURE 4 - RANKING STABILITY
# ============================================================

def plot_ranking_stability(ranking):

    selected = ranking[
        ranking["feature_group"].eq("Dynamic")
        &
        ranking["ranking_metric"].eq(
            "abs_point_biserial"
        )
    ]

    matrix = pd.DataFrame(
        np.eye(len(HORIZONS)),
        index=HORIZONS,
        columns=HORIZONS
    )

    for _, row in selected.iterrows():

        h1 = int(row["horizon_1"])
        h2 = int(row["horizon_2"])

        value = row[
            "spearman_rank_correlation"
        ]

        matrix.loc[h1, h2] = value
        matrix.loc[h2, h1] = value

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        matrix.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        range(len(HORIZONS))
    )

    ax.set_yticks(
        range(len(HORIZONS))
    )

    labels = [
        f"{h}d"
        for h in HORIZONS
    ]

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(len(HORIZONS)):

        for j in range(len(HORIZONS)):

            ax.text(
                j,
                i,
                f"{matrix.iat[i, j]:.3f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Spearman rank correlation"
    )

    ax.set_title(
        "Dynamic Feature Ranking Stability"
    )

    save_figure(
        fig,
        "04_feature_ranking_stability.png"
    )


# ============================================================
# FIGURE 5 - STRONGEST FEATURE RELATIONSHIPS
# ============================================================

def plot_top_features(changes):

    dynamic = changes[
        changes["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    top = dynamic.nlargest(
        8,
        "mean_abs_correlation"
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for _, row in top.iterrows():

        values = [
            abs(row[f"correlation_{h}d"])
            for h in HORIZONS
        ]

        ax.plot(
            HORIZONS,
            values,
            marker="o",
            label=row["normalized_feature"]
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Absolute point-biserial correlation"
    )

    ax.set_title(
        "Strongest Dynamic Feature Relationships"
    )

    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)

    ax.legend(
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.02, 1)
    )

    save_figure(
        fig,
        "05_top_feature_relationship_changes.png"
    )


# ============================================================
# FIGURE 6 - UNIVARIATE CLASS SEPARATION
# ============================================================

def plot_class_separation(summaries):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        summaries["horizon"],
        summaries["mean_dynamic_auc"],
        marker="o",
        label="Mean dynamic feature AUC"
    )

    ax.plot(
        summaries["horizon"],
        summaries["max_dynamic_auc"],
        marker="s",
        label="Maximum dynamic feature AUC"
    )

    ax.axhline(
        0.5,
        linestyle="--",
        color="gray",
        label="Random discrimination"
    )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Direction-independent univariate ROC-AUC"
    )

    ax.set_ylim(0.48, 1.0)

    ax.set_title(
        "Training Class Separation Across Horizons"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    save_figure(
        fig,
        "06_univariate_class_separation.png"
    )


# ============================================================
# FIGURE 7 - DISTRIBUTION STABILITY
# ============================================================

def plot_distribution_stability(stability):

    dynamic = stability[
        stability["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    horizons = [3, 7, 14, 30]

    values = [
        dynamic.loc[
            dynamic["comparison_horizon"].eq(h),
            "abs_standardized_mean_shift"
        ].dropna().to_numpy()
        for h in horizons
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.boxplot(
        values,
        showfliers=True
    )

    ax.set_xticks(
        range(1, len(horizons) + 1)
    )

    ax.set_xticklabels([
        f"1d vs {h}d"
        for h in horizons
    ])

    ax.set_ylabel(
        "Absolute mean shift / 1d standard deviation"
    )

    ax.set_title(
        "Dynamic Feature Distribution Stability"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(
        fig,
        "07_distribution_stability.png"
    )


# ============================================================
# FIGURE 8 - FEATURE SUBSET COMPARISON
# ============================================================

def plot_feature_subsets(subsets):

    selected_names = [
        "Full_180",
        "Dynamic_172",
        "Calendar_7",
        "Calendar_Static_8",
        "Lag_Only_12",
        "Rolling_Only_160"
    ]

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for name in selected_names:

        selected = subsets[
            subsets["subset"].eq(name)
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["mean_abs_correlation"],
            marker="o",
            label=name
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Mean absolute feature–target correlation"
    )

    ax.set_title(
        "Descriptive Feature Subset Comparison"
    )

    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()

    save_figure(
        fig,
        "08_feature_subset_comparison.png"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    create_directories()

    print("=" * 70)

    print(
        "POST-FE EDA - FINAL HORIZON COMPARISON"
    )

    print("=" * 70)

    print("Dataset: TRAIN ONLY")
    print("Original Parquet files: READ ONLY")
    print("Feature removal: DISABLED")
    print("Model training: DISABLED")

    all_statistics = []
    all_summaries = []

    reference_keys = None
    reference_features = None

    # --------------------------------------------------------
    # HORIZON ANALYSIS
    # --------------------------------------------------------

    for horizon in HORIZONS:

        print("\n" + "=" * 70)

        print(f"HORIZON: {horizon} DAYS")

        print("=" * 70)

        (
            statistics,
            summary,
            keys,
            features
        ) = analyze_horizon(
            horizon,
            reference_keys,
            reference_features
        )

        if reference_keys is None:

            reference_keys = keys
            reference_features = features

        all_statistics.append(statistics)
        all_summaries.append(summary)

        del keys
        gc.collect()

    statistics = pd.concat(
        all_statistics,
        ignore_index=True
    )

    summaries = pd.DataFrame(
        all_summaries
    ).sort_values("horizon")

    dynamic = statistics[
        statistics["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ].copy()

    # --------------------------------------------------------
    # SOURCE VARIABLE SUMMARY
    # --------------------------------------------------------

    source_summary = (
        dynamic.groupby(
            ["horizon", "source_variable"],
            as_index=False
        )
        .agg(
            feature_count=(
                "feature",
                "count"
            ),
            mean_abs_correlation=(
                "abs_point_biserial",
                "mean"
            ),
            max_abs_correlation=(
                "abs_point_biserial",
                "max"
            ),
            mean_auc=(
                "direction_independent_auc",
                "mean"
            ),
            mean_abs_cohens_d=(
                "abs_cohens_d",
                "mean"
            )
        )
    )

    # --------------------------------------------------------
    # ROLLING WINDOW SUMMARY
    # --------------------------------------------------------

    rolling = statistics[
        statistics["feature_type"].eq(
            "Rolling"
        )
    ]

    window_summary = (
        rolling.groupby(
            ["horizon", "rolling_window"],
            as_index=False
        )
        .agg(
            feature_count=(
                "feature",
                "count"
            ),
            mean_abs_correlation=(
                "abs_point_biserial",
                "mean"
            ),
            max_abs_correlation=(
                "abs_point_biserial",
                "max"
            ),
            mean_auc=(
                "direction_independent_auc",
                "mean"
            ),
            mean_abs_cohens_d=(
                "abs_cohens_d",
                "mean"
            )
        )
    )

    statistic_summary = (
        rolling.groupby(
            [
                "horizon",
                "rolling_statistic"
            ],
            as_index=False
        )
        .agg(
            feature_count=(
                "feature",
                "count"
            ),
            mean_abs_correlation=(
                "abs_point_biserial",
                "mean"
            ),
            mean_auc=(
                "direction_independent_auc",
                "mean"
            )
        )
    )

    type_summary = (
        statistics.groupby(
            ["horizon", "feature_type"],
            as_index=False
        )
        .agg(
            feature_count=(
                "feature",
                "count"
            ),
            mean_abs_correlation=(
                "abs_point_biserial",
                "mean"
            ),
            max_abs_correlation=(
                "abs_point_biserial",
                "max"
            ),
            mean_auc=(
                "direction_independent_auc",
                "mean"
            )
        )
    )

    # --------------------------------------------------------
    # CROSS-HORIZON ANALYSES
    # --------------------------------------------------------

    ranking = analyze_ranking_stability(
        statistics
    )

    changes = analyze_feature_changes(
        statistics
    )

    stability = analyze_distribution_stability(
        statistics
    )

    subsets = analyze_feature_subsets(
        statistics
    )

    top_features = (
        dynamic.sort_values(
            [
                "horizon",
                "abs_point_biserial"
            ],
            ascending=[True, False]
        )
        .groupby("horizon")
        .head(TOP_N)
    )

    reports, report_inventory = (
        load_previous_reports()
    )

    integrated = create_integrated_summary(
        summaries,
        reports,
        stability
    )

    # --------------------------------------------------------
    # SAVE TABLES
    # --------------------------------------------------------

    outputs = {
        "horizon_summary.csv":
            summaries,

        "all_feature_relationships.csv":
            statistics,

        "source_variable_horizon_summary.csv":
            source_summary,

        "rolling_window_horizon_summary.csv":
            window_summary,

        "rolling_statistic_horizon_summary.csv":
            statistic_summary,

        "feature_type_horizon_summary.csv":
            type_summary,

        "feature_ranking_stability.csv":
            ranking,

        "feature_relationship_changes.csv":
            changes,

        "feature_distribution_stability.csv":
            stability,

        "feature_subset_comparison.csv":
            subsets,

        "top_dynamic_features_by_horizon.csv":
            top_features,

        "previous_report_inventory.csv":
            report_inventory,

        "integrated_horizon_summary.csv":
            integrated
    }

    for name, report in reports.items():

        outputs[
            f"previous_{name}.csv"
        ] = report

    for filename, table in outputs.items():

        save_table(
            table,
            filename
        )

    # --------------------------------------------------------
    # FIGURES
    # --------------------------------------------------------

    plot_target_relationship(
        summaries
    )

    plot_source_heatmap(
        source_summary
    )

    plot_rolling_windows(
        window_summary
    )

    plot_ranking_stability(
        ranking
    )

    plot_top_features(
        changes
    )

    plot_class_separation(
        summaries
    )

    plot_distribution_stability(
        stability
    )

    plot_feature_subsets(
        subsets
    )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("HORIZON SUMMARY")
    print("=" * 70)

    print(
        summaries[
            [
                "horizon",
                "training_rows",
                "features",
                "positive_percent",
                "mean_abs_dynamic_correlation",
                "max_abs_dynamic_correlation",
                "mean_dynamic_auc",
                "max_dynamic_auc"
            ]
        ].to_string(index=False)
    )

    print("\nROLLING WINDOW COMPARISON")

    print(
        window_summary.to_string(
            index=False
        )
    )

    print("\nFEATURE TYPE COMPARISON")

    print(
        type_summary.to_string(
            index=False
        )
    )

    print("\nDYNAMIC FEATURE RANKING STABILITY")

    print(
        ranking[
            ranking["feature_group"].eq("Dynamic")
            &
            ranking["ranking_metric"].eq(
                "abs_point_biserial"
            )
        ].to_string(index=False)
    )

    dynamic_changes = changes[
        changes["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    print("\nTOP 10 CONSISTENT FEATURE RELATIONSHIPS")

    print(
        dynamic_changes.nlargest(
            10,
            "mean_abs_correlation"
        )[
            [
                "normalized_feature",
                "mean_abs_correlation",
                "correlation_range",
                "abs_correlation_change_30d_minus_1d"
            ]
        ].to_string(index=False)
    )

    print("\nLARGEST RELATIONSHIP DECREASES")

    print(
        dynamic_changes.nsmallest(
            10,
            "abs_correlation_change_30d_minus_1d"
        )[
            [
                "normalized_feature",
                "correlation_1d",
                "correlation_30d",
                "abs_correlation_change_30d_minus_1d"
            ]
        ].to_string(index=False)
    )

    print("\nLARGEST RELATIONSHIP INCREASES")

    print(
        dynamic_changes.nlargest(
            10,
            "abs_correlation_change_30d_minus_1d"
        )[
            [
                "normalized_feature",
                "correlation_1d",
                "correlation_30d",
                "abs_correlation_change_30d_minus_1d"
            ]
        ].to_string(index=False)
    )

    print("\nDISTRIBUTION STABILITY")

    print(
        stability[
            stability["feature_type"].isin(
                ["Lag", "Rolling"]
            )
        ]
        .groupby("comparison_horizon")[
            "abs_standardized_mean_shift"
        ]
        .agg(["mean", "median", "max"])
        .to_string()
    )

    print("\nFEATURE SUBSET COMPARISON - 7D")

    print(
        subsets[
            subsets["horizon"].eq(7)
        ][
            [
                "subset",
                "feature_count",
                "feature_reduction_percent",
                "mean_abs_correlation",
                "top20_retention_percent"
            ]
        ].to_string(index=False)
    )

    print("\nPREVIOUS REPORT INTEGRATION")

    print(
        report_inventory[
            [
                "report",
                "status",
                "rows",
                "columns"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("FINAL HORIZON COMPARISON SUMMARY")

    print("=" * 70)

    print(
        f"Horizons: {len(HORIZONS)}"
    )

    print(
        f"Feature analyses: {len(statistics):,}"
    )

    print(
        "Analyzed feature values: "
        f"{statistics['rows'].sum():,}"
    )

    print(
        "Ranking comparisons: "
        f"{len(ranking):,}"
    )

    print(
        "Distribution comparisons: "
        f"{len(stability):,}"
    )

    print(
        "Feature subset comparisons: "
        f"{len(subsets):,}"
    )

    print(
        "Previous reports loaded: "
        f"{len(reports)}/5"
    )

    print(
        f"CSV reports: {len(outputs)}"
    )

    print("PNG figures: 8")

    print("\nRemoved rows: 0")
    print("Modified values: 0")
    print("Removed features: 0")
    print("Trained models: 0")

    print(
        f"\nReports saved to: {OUTPUT_DIR}"
    )

    elapsed = time.perf_counter() - start

    print(
        f"Elapsed time: {elapsed / 60:.2f} minutes"
    )

    print(
        "\nHORIZON COMPARISON "
        "COMPLETED SUCCESSFULLY"
    )

    if len(reports) != 5:

        print(
            "[REVIEW] Some previous EDA reports "
            "could not be integrated."
        )


if __name__ == "__main__":
    main()
