
from pathlib import Path
import re
import gc
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.stats import rankdata

from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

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
    / "Feature_Target_Relationships"
)

HORIZONS = [1, 3, 7, 14, 30]

EXPECTED_ROWS = 574275
EXPECTED_FEATURES = 180

RANDOM_STATE = 42
MI_SAMPLE_SIZE = 50000
TOP_N = 20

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

DISCRETE_FEATURES = [
    "month",
    "day_of_year",
    "season"
]

FEATURE_TYPES = [
    "Lag",
    "Rolling",
    "Calendar",
    "Static"
]

COLORS = {
    "Lag": "#4785D1",
    "Rolling": "#25A18E",
    "Calendar": "#E4AC43",
    "Static": "#9275C7"
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10
})


# ============================================================
# HELPERS
# ============================================================

def classify_feature(feature):

    lag = re.fullmatch(
        r"(.+)_lag_(\d+)",
        feature
    )

    rolling = re.fullmatch(
        r"(.+)_roll_(mean|min|max|std|sum)_(\d+)",
        feature
    )

    if lag:
        return {
            "feature_type": "Lag",
            "source_variable": lag.group(1),
            "statistic": "lag",
            "window_days": None
        }

    if rolling:
        return {
            "feature_type": "Rolling",
            "source_variable": rolling.group(1),
            "statistic": rolling.group(2),
            "window_days": int(rolling.group(3))
        }

    if feature in CALENDAR:
        return {
            "feature_type": "Calendar",
            "source_variable": "target_date",
            "statistic": None,
            "window_days": None
        }

    if feature == "elevation":
        return {
            "feature_type": "Static",
            "source_variable": "elevation",
            "statistic": None,
            "window_days": None
        }

    raise ValueError(
        f"Unknown feature: {feature}"
    )


def normalize_feature_name(feature):

    return re.sub(
        r"_lag_\d+$",
        "_lag",
        feature
    )


def get_paths(horizon):

    base = OUTPUT_DIR / f"horizon_{horizon}d"

    tables = base / "tables"
    figures = base / "figures"

    tables.mkdir(
        parents=True,
        exist_ok=True
    )

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    return tables, figures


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
            f"Unexpected feature count: {len(features)}"
        )

    frame = pd.read_parquet(
        path,
        columns=[
            "cell_id",
            "date",
            TARGET
        ] + features
    )

    if len(frame) != EXPECTED_ROWS:
        raise ValueError(
            f"Unexpected row count: {len(frame)}"
        )

    if frame.duplicated(
        ["cell_id", "date"]
    ).any():

        raise ValueError(
            "Duplicate cell-date keys"
        )

    # Use identical row ordering across horizons.
    # This also makes the MI sample comparable.

    frame = frame.sort_values(
        ["cell_id", "date"]
    ).reset_index(drop=True)

    y_raw = frame[TARGET].to_numpy()

    if set(np.unique(y_raw)) != {0, 1}:
        raise ValueError(
            "Target must contain both binary classes"
        )

    y = y_raw.astype(np.int8)

    for feature in features:

        values = frame[feature].to_numpy()

        if not pd.api.types.is_numeric_dtype(
            frame[feature]
        ):
            raise TypeError(feature)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid values: {feature}"
            )

        if values.min() == values.max():
            raise ValueError(
                f"Constant feature: {feature}"
            )

    print(
        f"[LOADED] {len(frame):,} rows, "
        f"{len(features)} features"
    )

    print(
        f"No fire: {(y == 0).sum():,}"
    )

    print(
        f"Fire: {(y == 1).sum():,}"
    )

    print(
        f"Positive ratio: {y.mean() * 100:.4f}%"
    )

    return frame, features, y


# ============================================================
# MUTUAL INFORMATION
# ============================================================

def calculate_mutual_information(
    frame,
    features,
    y,
    sample_indices
):

    sample_x = frame.iloc[
        sample_indices
    ][features]

    sample_y = y[sample_indices]

    discrete_mask = np.array([
        feature in DISCRETE_FEATURES
        for feature in features
    ])

    print(
        f"\n[MI] Sample rows: "
        f"{len(sample_indices):,}"
    )

    print(
        f"[MI] Sample positives: "
        f"{sample_y.sum():,}"
    )

    print(
        f"[MI] Positive ratio: "
        f"{sample_y.mean() * 100:.4f}%"
    )

    print(
        "[MI] Calculating mutual information..."
    )

    scores = mutual_info_classif(
        sample_x,
        sample_y,
        discrete_features=discrete_mask,
        n_neighbors=3,
        random_state=RANDOM_STATE
    )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Invalid mutual information scores"
        )

    print("[DONE] Mutual information")

    return dict(zip(features, scores))


# ============================================================
# FEATURE-TARGET METRICS
# ============================================================

def analyze_single_feature(
    horizon,
    feature,
    values,
    y,
    target_ranks,
    mi_score
):

    values = values.astype(
        np.float64,
        copy=False
    )

    negative = values[y == 0]
    positive = values[y == 1]

    n0 = len(negative)
    n1 = len(positive)

    mean0 = negative.mean()
    mean1 = positive.mean()

    std0 = negative.std(ddof=1)
    std1 = positive.std(ddof=1)

    # Point-biserial correlation is equivalent
    # to Pearson correlation with a binary target.

    point_biserial = float(
        np.corrcoef(values, y)[0, 1]
    )

    feature_ranks = rankdata(
        values,
        method="average"
    )

    spearman = float(
        np.corrcoef(
            feature_ranks,
            target_ranks
        )[0, 1]
    )

    # AUC for the original feature direction.

    raw_auc = float(
        roc_auc_score(y, values)
    )

    # Evaluate the direction that produces
    # an AUC of at least 0.5.
    # This is descriptive, not test performance.

    if raw_auc >= 0.5:

        direction = "higher_values"
        oriented_scores = values

    else:

        direction = "lower_values"
        oriented_scores = -values

    oriented_auc = max(
        raw_auc,
        1.0 - raw_auc
    )

    ap_original = float(
        average_precision_score(
            y,
            values
        )
    )

    ap_reversed = float(
        average_precision_score(
            y,
            -values
        )
    )

    oriented_ap = (
        ap_original
        if direction == "higher_values"
        else ap_reversed
    )

    prevalence = float(y.mean())

    ap_lift = (
        oriented_ap / prevalence
    )

    # Pooled standard deviation for Cohen's d.

    pooled_variance = (
        (n0 - 1) * std0 ** 2
        + (n1 - 1) * std1 ** 2
    ) / (n0 + n1 - 2)

    pooled_std = np.sqrt(
        pooled_variance
    )

    cohens_d = (
        (mean1 - mean0) / pooled_std
        if pooled_std > 0
        else np.nan
    )

    q0 = np.quantile(
        negative,
        [0.25, 0.50, 0.75]
    )

    q1 = np.quantile(
        positive,
        [0.25, 0.50, 0.75]
    )

    info = classify_feature(feature)

    result = {
        "horizon": horizon,
        "feature": feature,

        "normalized_feature": (
            normalize_feature_name(feature)
        ),

        **info,

        "point_biserial": point_biserial,
        "abs_point_biserial": abs(point_biserial),

        "spearman": spearman,
        "abs_spearman": abs(spearman),

        "mutual_information": float(mi_score),

        "raw_roc_auc": raw_auc,
        "oriented_roc_auc": oriented_auc,

        "risk_direction": direction,

        "ap_original": ap_original,
        "ap_reversed": ap_reversed,
        "average_precision": oriented_ap,

        "positive_prevalence": prevalence,
        "ap_lift": ap_lift,

        "cohens_d": cohens_d,
        "abs_cohens_d": abs(cohens_d),

        "negative_count": n0,
        "positive_count": n1,

        "negative_mean": mean0,
        "positive_mean": mean1,

        "mean_difference": mean1 - mean0,

        "negative_std": std0,
        "positive_std": std1,

        "negative_q25": q0[0],
        "negative_median": q0[1],
        "negative_q75": q0[2],

        "positive_q25": q1[0],
        "positive_median": q1[1],
        "positive_q75": q1[2],

        "negative_zero_percent": (
            np.mean(negative == 0) * 100
        ),

        "positive_zero_percent": (
            np.mean(positive == 0) * 100
        ),

        "mi_sample_size": MI_SAMPLE_SIZE
    }

    return result


# ============================================================
# FEATURE RANKINGS
# ============================================================

def create_rankings(results):

    ranking_columns = {
        "abs_point_biserial": "pearson_rank",
        "abs_spearman": "spearman_rank",
        "mutual_information": "mi_rank",
        "oriented_roc_auc": "auc_rank",
        "average_precision": "ap_rank",
        "abs_cohens_d": "effect_size_rank"
    }

    results = results.copy()

    for metric, rank_column in ranking_columns.items():

        results[rank_column] = (
            results[metric]
            .rank(
                ascending=False,
                method="min"
            )
            .astype(int)
        )

    return results


# ============================================================
# GROUP SUMMARIES
# ============================================================

def summarize_groups(
    results,
    group_columns
):

    summary = (
        results.groupby(
            group_columns,
            dropna=False
        )
        .agg(
            feature_count=(
                "feature", "size"
            ),

            mean_abs_point_biserial=(
                "abs_point_biserial", "mean"
            ),

            max_abs_point_biserial=(
                "abs_point_biserial", "max"
            ),

            mean_abs_spearman=(
                "abs_spearman", "mean"
            ),

            mean_mutual_information=(
                "mutual_information", "mean"
            ),

            max_mutual_information=(
                "mutual_information", "max"
            ),

            mean_roc_auc=(
                "oriented_roc_auc", "mean"
            ),

            max_roc_auc=(
                "oriented_roc_auc", "max"
            ),

            mean_average_precision=(
                "average_precision", "mean"
            ),

            max_average_precision=(
                "average_precision", "max"
            )
        )
        .reset_index()
    )

    return summary


# ============================================================
# FIGURE 1 - TARGET CORRELATIONS
# ============================================================

def plot_target_correlations(
    horizon,
    results,
    figure_dir
):

    selected = (
        results.nlargest(
            TOP_N,
            "abs_point_biserial"
        )
        .sort_values(
            "abs_point_biserial"
        )
    )

    y_positions = np.arange(
        len(selected)
    )

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        y_positions - 0.18,
        selected["point_biserial"],
        height=0.35,
        color="#4785D1",
        label="Point-biserial"
    )

    ax.barh(
        y_positions + 0.18,
        selected["spearman"],
        height=0.35,
        color="#25A18E",
        label="Spearman"
    )

    ax.set_yticks(y_positions)

    ax.set_yticklabels(
        selected["feature"],
        fontsize=8
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Signed correlation with fire detection"
    )

    ax.set_title(
        f"Top {TOP_N} Target Correlations"
        f" - {horizon}d"
    )

    ax.legend()

    save_figure(
        fig,
        figure_dir
        / "01_top_target_correlations.png"
    )


# ============================================================
# FIGURE 2 - MUTUAL INFORMATION
# ============================================================

def plot_mutual_information(
    horizon,
    results,
    figure_dir
):

    selected = (
        results.nlargest(
            TOP_N,
            "mutual_information"
        )
        .sort_values(
            "mutual_information"
        )
    )

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        selected["feature"],
        selected["mutual_information"],
        color=[
            COLORS[t]
            for t in selected["feature_type"]
        ]
    )

    ax.tick_params(
        axis="y",
        labelsize=8
    )

    ax.set_xlabel(
        "Estimated mutual information (nats)"
    )

    ax.set_title(
        f"Top {TOP_N} Mutual Information Scores"
        f" - {horizon}d\n"
        f"Training sample: {MI_SAMPLE_SIZE:,}"
    )

    save_figure(
        fig,
        figure_dir
        / "02_top_mutual_information.png"
    )


# ============================================================
# FIGURE 3 - SINGLE FEATURE AP
# ============================================================

def plot_average_precision(
    horizon,
    results,
    figure_dir
):

    selected = (
        results.nlargest(
            TOP_N,
            "average_precision"
        )
        .sort_values(
            "average_precision"
        )
    )

    prevalence = results[
        "positive_prevalence"
    ].iloc[0]

    fig, ax = plt.subplots(
        figsize=(13, 9)
    )

    ax.barh(
        selected["feature"],
        selected["average_precision"],
        color=[
            COLORS[t]
            for t in selected["feature_type"]
        ]
    )

    ax.axvline(
        prevalence,
        color="#C54F4F",
        linestyle="--",
        linewidth=2,
        label=(
            f"Class prevalence: "
            f"{prevalence:.3f}"
        )
    )

    ax.tick_params(
        axis="y",
        labelsize=8
    )

    ax.set_xlabel(
        "Single-feature average precision"
    )

    ax.set_title(
        f"Top {TOP_N} Single-Feature AP Scores"
        f" - {horizon}d\n"
        "Training-only descriptive analysis"
    )

    ax.legend()

    save_figure(
        fig,
        figure_dir
        / "03_top_single_feature_ap.png"
    )


# ============================================================
# FIGURE 4 - CLASS DISTRIBUTION COMPARISON
# ============================================================

def plot_class_comparison(
    horizon,
    frame,
    y,
    results,
    figure_dir
):

    selected = (
        results.nlargest(
            6,
            "average_precision"
        )["feature"].tolist()
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10)
    )

    for ax, feature in zip(
        axes.flat,
        selected
    ):

        values = frame[
            feature
        ].to_numpy(
            dtype=np.float64
        )

        negative = values[y == 0]
        positive = values[y == 1]

        # Shared histogram bins.
        # Both classes use identical boundaries.

        bins = np.linspace(
            values.min(),
            values.max(),
            51
        )

        weights0 = np.full(
            len(negative),
            1.0 / len(negative)
        )

        weights1 = np.full(
            len(positive),
            1.0 / len(positive)
        )

        ax.hist(
            negative,
            bins=bins,
            weights=weights0,
            alpha=0.55,
            color="#4785D1",
            label="No fire detection"
        )

        ax.hist(
            positive,
            bins=bins,
            weights=weights1,
            alpha=0.55,
            color="#D36B57",
            label="Fire detection"
        )

        ax.set_title(
            feature.replace(
                "_roll_", "\nroll_"
            ),
            fontsize=10
        )

        ax.set_ylabel(
            "Within-class proportion"
        )

        ax.legend(fontsize=8)

    fig.suptitle(
        f"Feature Distributions by Target"
        f" - {horizon}d",
        fontsize=15
    )

    save_figure(
        fig,
        figure_dir
        / "04_class_distribution_comparison.png"
    )


# ============================================================
# ANALYZE ONE HORIZON
# ============================================================

def analyze_horizon(horizon):

    tables, figures = get_paths(horizon)

    frame, features, y = (
        load_training_data(horizon)
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    sample_indices = np.sort(
        rng.choice(
            len(frame),
            size=min(
                MI_SAMPLE_SIZE,
                len(frame)
            ),
            replace=False
        )
    )

    mi_scores = (
        calculate_mutual_information(
            frame,
            features,
            y,
            sample_indices
        )
    )

    sample_keys = frame.iloc[
        sample_indices
    ][
        ["cell_id", "date", TARGET]
    ].copy()

    sample_keys.to_csv(
        tables / "mi_sample_keys.csv",
        index=False
    )

    target_ranks = rankdata(
        y,
        method="average"
    )

    records = []

    print(
        "\nCalculating feature-target metrics..."
    )

    for i, feature in enumerate(
        features,
        start=1
    ):

        values = frame[
            feature
        ].to_numpy()

        record = analyze_single_feature(
            horizon,
            feature,
            values,
            y,
            target_ranks,
            mi_scores[feature]
        )

        records.append(record)

        if i % 20 == 0:

            print(
                f"[ANALYZED] "
                f"{i}/{len(features)}"
            )

    results = pd.DataFrame(records)

    results = create_rankings(results)

    if len(results) != EXPECTED_FEATURES:
        raise ValueError(
            "Incomplete feature analysis"
        )

    metric_columns = [
        "point_biserial",
        "spearman",
        "mutual_information",
        "oriented_roc_auc",
        "average_precision",
        "cohens_d"
    ]

    if not np.isfinite(
        results[metric_columns].to_numpy()
    ).all():

        raise ValueError(
            "Invalid feature-target metrics"
        )

    results.to_csv(
        tables / "feature_target_metrics.csv",
        index=False
    )

    ranking_metrics = [
        "abs_point_biserial",
        "abs_spearman",
        "mutual_information",
        "oriented_roc_auc",
        "average_precision",
        "abs_cohens_d"
    ]

    for metric in ranking_metrics:

        results.sort_values(
            metric,
            ascending=False
        ).to_csv(
            tables / f"ranking_{metric}.csv",
            index=False
        )

    type_summary = summarize_groups(
        results,
        ["horizon", "feature_type"]
    )

    source_summary = summarize_groups(
        results,
        ["horizon", "source_variable"]
    )

    rolling = results[
        results["feature_type"] == "Rolling"
    ]

    window_summary = summarize_groups(
        rolling,
        ["horizon", "window_days"]
    )

    statistic_summary = summarize_groups(
        rolling,
        ["horizon", "statistic"]
    )

    type_summary.to_csv(
        tables / "feature_type_summary.csv",
        index=False
    )

    source_summary.to_csv(
        tables / "source_variable_summary.csv",
        index=False
    )

    window_summary.to_csv(
        tables / "rolling_window_summary.csv",
        index=False
    )

    statistic_summary.to_csv(
        tables / "rolling_statistic_summary.csv",
        index=False
    )

    # Examine the specific near-constant feature
    # identified during distribution analysis.

    results[
        results["feature"]
        == "precipitation_sum_roll_min_30"
    ].to_csv(
        tables / "near_constant_feature_review.csv",
        index=False
    )

    print("\nGenerating figures...")

    plot_target_correlations(
        horizon,
        results,
        figures
    )

    plot_mutual_information(
        horizon,
        results,
        figures
    )

    plot_average_precision(
        horizon,
        results,
        figures
    )

    plot_class_comparison(
        horizon,
        frame,
        y,
        results,
        figures
    )

    display_columns = [
        "feature",
        "point_biserial",
        "spearman",
        "mutual_information",
        "oriented_roc_auc",
        "average_precision"
    ]

    print("\nTOP 10 TARGET CORRELATIONS")

    print(
        results.nlargest(
            10,
            "abs_point_biserial"
        )[display_columns].to_string(
            index=False
        )
    )

    print("\nTOP 10 MUTUAL INFORMATION")

    print(
        results.nlargest(
            10,
            "mutual_information"
        )[display_columns].to_string(
            index=False
        )
    )

    print("\nTOP 10 AVERAGE PRECISION")

    print(
        results.nlargest(
            10,
            "average_precision"
        )[display_columns].to_string(
            index=False
        )
    )

    print("\nROLLING WINDOW SUMMARY")

    print(
        window_summary.to_string(
            index=False
        )
    )

    del frame
    gc.collect()

    return results, sample_keys


# ============================================================
# CROSS-HORIZON ANALYSIS
# ============================================================

def save_horizon_comparison(
    results
):

    base = OUTPUT_DIR / "Horizon_Comparison"

    tables = base / "tables"
    figures = base / "figures"

    tables.mkdir(
        parents=True,
        exist_ok=True
    )

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        tables / "all_horizon_target_metrics.csv",
        index=False
    )

    # Compare the same feature definitions
    # across all five horizons.

    metrics = [
        "abs_point_biserial",
        "abs_spearman",
        "mutual_information",
        "oriented_roc_auc",
        "average_precision"
    ]

    for metric in metrics:

        pivot = results.pivot(
            index="normalized_feature",
            columns="horizon",
            values=metric
        )

        pivot = pivot.reindex(
            columns=HORIZONS
        )

        if pivot.isna().any().any():
            raise ValueError(
                "Horizon alignment failed"
            )

        pivot["change_1d_to_30d"] = (
            pivot[30] - pivot[1]
        )

        pivot.to_csv(
            tables / f"horizon_{metric}.csv"
        )

    source_summary = summarize_groups(
        results,
        ["horizon", "source_variable"]
    )

    window_summary = summarize_groups(
        results[
            results["feature_type"]
            == "Rolling"
        ],
        ["horizon", "window_days"]
    )

    source_summary.to_csv(
        tables / "horizon_source_summary.csv",
        index=False
    )

    window_summary.to_csv(
        tables / "horizon_window_summary.csv",
        index=False
    )

    # Track dynamic and calendar features separately.

    records = []

    for horizon in HORIZONS:

        selected = results[
            results["horizon"] == horizon
        ]

        groups = {
            "all": selected,

            "dynamic": selected[
                selected["feature_type"].isin(
                    ["Lag", "Rolling"]
                )
            ],

            "calendar": selected[
                selected["feature_type"]
                == "Calendar"
            ],

            "static": selected[
                selected["feature_type"]
                == "Static"
            ]
        }

        for group_name, group in groups.items():

            best = group.loc[
                group["average_precision"].idxmax()
            ]

            records.append({
                "horizon": horizon,
                "feature_group": group_name,

                "feature_count": len(group),

                "mean_abs_point_biserial": (
                    group[
                        "abs_point_biserial"
                    ].mean()
                ),

                "mean_mutual_information": (
                    group[
                        "mutual_information"
                    ].mean()
                ),

                "mean_average_precision": (
                    group[
                        "average_precision"
                    ].mean()
                ),

                "best_ap_feature": (
                    best["feature"]
                ),

                "best_average_precision": (
                    best["average_precision"]
                )
            })

    horizon_summary = pd.DataFrame(
        records
    )

    horizon_summary.to_csv(
        tables / "horizon_target_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # FIGURE 1 - DYNAMIC FEATURE RELATIONSHIP DECAY
    # --------------------------------------------------------

    dynamic = horizon_summary[
        horizon_summary["feature_group"]
        == "dynamic"
    ].sort_values("horizon")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        dynamic["horizon"],
        dynamic["mean_abs_point_biserial"],
        marker="o",
        linewidth=2,
        color="#4785D1"
    )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Mean absolute point-biserial correlation"
    )

    ax.set_title(
        "Dynamic Feature-Target Relationships "
        "Across Horizons"
    )

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures
        / "01_dynamic_target_relationships.png"
    )

    # --------------------------------------------------------
    # FIGURE 2 - TOP DYNAMIC FEATURE AP
    # --------------------------------------------------------

    dynamic_results = results[
        results["feature_type"].isin(
            ["Lag", "Rolling"]
        )
    ]

    first_horizon = dynamic_results[
        dynamic_results["horizon"] == 1
    ]

    top_features = first_horizon.nlargest(
        8,
        "average_precision"
    )["normalized_feature"].tolist()

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    for feature in top_features:

        selected = dynamic_results[
            dynamic_results["normalized_feature"]
            == feature
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["average_precision"],
            marker="o",
            label=feature
        )

    prevalence = results[
        "positive_prevalence"
    ].iloc[0]

    ax.axhline(
        prevalence,
        linestyle="--",
        color="black",
        label="Class prevalence"
    )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Single-feature average precision"
    )

    ax.set_title(
        "Top 1-Day Dynamic Features "
        "Across All Horizons"
    )

    ax.legend(
        fontsize=8,
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures
        / "02_top_dynamic_feature_ap.png"
    )

    # --------------------------------------------------------
    # FIGURE 3 - ROLLING WINDOW COMPARISON
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for window in [3, 7, 14, 30]:

        selected = window_summary[
            window_summary["window_days"]
            == window
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["mean_average_precision"],
            marker="o",
            label=f"{window}d window"
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Mean single-feature average precision"
    )

    ax.set_title(
        "Rolling Window Relationships "
        "Across Horizons"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures
        / "03_rolling_window_target_comparison.png"
    )

    # --------------------------------------------------------
    # FIGURE 4 - SOURCE VARIABLE HEATMAP
    # --------------------------------------------------------

    source_pivot = source_summary.pivot(
        index="source_variable",
        columns="horizon",
        values="mean_average_precision"
    )

    source_pivot = source_pivot.reindex(
        columns=HORIZONS
    )

    source_pivot = source_pivot.sort_values(
        1,
        ascending=False
    )

    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    image = ax.imshow(
        source_pivot.to_numpy(),
        cmap="YlGnBu",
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
        range(len(source_pivot))
    )

    ax.set_yticklabels(
        source_pivot.index
    )

    midpoint = (
        source_pivot.to_numpy().min()
        + source_pivot.to_numpy().max()
    ) / 2

    for i in range(len(source_pivot)):

        for j in range(len(HORIZONS)):

            value = source_pivot.iat[i, j]

            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > midpoint
                    else "black"
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean single-feature AP"
    )

    ax.set_title(
        "Source Variable-Target Relationships"
    )

    save_figure(
        fig,
        figures
        / "04_source_variable_target_heatmap.png"
    )

    return horizon_summary


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 70)

    print(
        "POST-FE EDA - "
        "FEATURE TARGET RELATIONSHIP ANALYSIS"
    )

    print("=" * 70)

    print("Dataset: TRAIN ONLY")

    print(
        "Mutual information sample:",
        MI_SAMPLE_SIZE
    )

    print(
        "All other metrics: Full training data"
    )

    all_results = []
    reference_sample_keys = None

    for horizon in HORIZONS:

        print("\n" + "=" * 70)

        print(
            f"HORIZON: {horizon} DAYS"
        )

        print("=" * 70)

        results, sample_keys = (
            analyze_horizon(horizon)
        )

        if reference_sample_keys is None:

            reference_sample_keys = (
                sample_keys.reset_index(
                    drop=True
                )
            )

        else:

            current_keys = (
                sample_keys.reset_index(
                    drop=True
                )
            )

            if not current_keys.equals(
                reference_sample_keys
            ):

                raise ValueError(
                    "MI sample keys differ "
                    "across horizons"
                )

        all_results.append(results)

        gc.collect()

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    expected = (
        len(HORIZONS)
        * EXPECTED_FEATURES
    )

    if len(combined) != expected:
        raise ValueError(
            "Incomplete final results"
        )

    if combined.duplicated(
        ["horizon", "feature"]
    ).any():

        raise ValueError(
            "Duplicate feature results"
        )

    horizon_summary = (
        save_horizon_comparison(
            combined
        )
    )

    print("\n" + "=" * 70)

    print(
        "FINAL FEATURE TARGET ANALYSIS SUMMARY"
    )

    print("=" * 70)

    print(
        f"Horizons: {len(HORIZONS)}"
    )

    print(
        f"Features per horizon: "
        f"{EXPECTED_FEATURES}"
    )

    print(
        f"Total feature analyses: "
        f"{len(combined)}"
    )

    print(
        f"Training rows per horizon: "
        f"{EXPECTED_ROWS:,}"
    )

    print(
        f"MI sample size per horizon: "
        f"{MI_SAMPLE_SIZE:,}"
    )

    print(
        "Cross-horizon MI sample alignment: PASS"
    )

    print("\nHORIZON TARGET SUMMARY")

    print(
        horizon_summary.to_string(
            index=False
        )
    )

    print("\nNEAR-CONSTANT FEATURE REVIEW")

    near_constant = combined[
        combined["feature"]
        == "precipitation_sum_roll_min_30"
    ]

    print(
        near_constant[
            [
                "horizon",
                "feature",
                "point_biserial",
                "mutual_information",
                "average_precision",
                "negative_zero_percent",
                "positive_zero_percent"
            ]
        ].to_string(index=False)
    )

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
        "\nFEATURE TARGET RELATIONSHIP "
        "ANALYSIS COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
