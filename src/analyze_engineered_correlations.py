
from pathlib import Path
import re
import gc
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
    ROOT / "outputs/EDA/Post_Feature_Engineering"
    / "Feature_Correlations"
)

HORIZONS = [1, 3, 7, 14, 30]

EXPECTED_ROWS = 574275
EXPECTED_FEATURES = 180

METADATA = [
    "cell_id",
    "date",
    "latitude",
    "longitude",
    "province",
    "block_id",
    "fire_detected"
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

FEATURE_TYPES = [
    "Lag",
    "Rolling",
    "Calendar",
    "Static"
]

THRESHOLDS = [
    0.70,
    0.90,
    0.95,
    0.99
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
            "type": "Lag",
            "source": lag.group(1),
            "statistic": "lag",
            "window": None
        }

    if rolling:
        return {
            "type": "Rolling",
            "source": rolling.group(1),
            "statistic": rolling.group(2),
            "window": int(rolling.group(3))
        }

    if feature in CALENDAR:
        return {
            "type": "Calendar",
            "source": "target_date",
            "statistic": None,
            "window": None
        }

    if feature == "elevation":
        return {
            "type": "Static",
            "source": "elevation",
            "statistic": None,
            "window": None
        }

    raise ValueError(
        f"Unknown feature: {feature}"
    )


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

    tables.mkdir(
        parents=True,
        exist_ok=True
    )

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    return tables, figures


def normalize_feature_name(feature):

    # Align lag names across horizons.

    return re.sub(
        r"_lag_\d+$",
        "_lag",
        feature
    )


# ============================================================
# LOAD TRAINING FEATURES
# ============================================================

def load_training_features(horizon):

    path = (
        MODEL_DIR
        / f"horizon_{horizon}d"
        / "train.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    parquet = pq.ParquetFile(path)

    features = [
        c for c in parquet.schema_arrow.names
        if c not in METADATA
    ]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Unexpected feature count: {len(features)}"
        )

    frame = pd.read_parquet(
        path,
        columns=features
    )

    if len(frame) != EXPECTED_ROWS:
        raise ValueError(
            f"Unexpected training rows: {len(frame)}"
        )

    for feature in features:

        if not pd.api.types.is_numeric_dtype(
            frame[feature]
        ):
            raise TypeError(
                f"Non-numeric feature: {feature}"
            )

        values = frame[feature].to_numpy()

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

    return frame, features


# ============================================================
# CORRELATION CALCULATION
# ============================================================

def calculate_correlation(frame, method):

    features = frame.columns.tolist()

    if method == "pearson":

        values = frame.to_numpy(
            dtype=np.float64,
            copy=True
        )

    elif method == "spearman":

        # Spearman = Pearson correlation
        # of average ranks.
        # Rank ties are handled correctly.

        values = np.empty(
            frame.shape,
            dtype=np.float64
        )

        for i, feature in enumerate(features):

            values[:, i] = (
                frame[feature]
                .rank(method="average")
                .to_numpy(dtype=np.float64)
            )

            if (i + 1) % 30 == 0:

                print(
                    f"[RANKED] "
                    f"{i + 1}/{len(features)}"
                )

    else:
        raise ValueError(method)

    # Center and normalize each column.
    # Then calculate the correlation matrix
    # using matrix multiplication.

    values -= values.mean(axis=0)

    norms = np.sqrt(
        np.einsum(
            "ij,ij->j",
            values,
            values
        )
    )

    if (norms == 0).any():
        raise ValueError(
            "Zero-variance feature detected"
        )

    values /= norms

    correlation = values.T @ values

    correlation = np.clip(
        correlation,
        -1.0,
        1.0
    )

    np.fill_diagonal(
        correlation,
        1.0
    )

    del values
    gc.collect()

    return pd.DataFrame(
        correlation,
        index=features,
        columns=features
    )


# ============================================================
# CORRELATION PAIRS
# ============================================================

def create_pair_table(
    horizon,
    pearson,
    spearman,
    feature_info
):

    features = pearson.columns.tolist()

    records = []

    for i in range(len(features)):

        for j in range(i + 1, len(features)):

            f1 = features[i]
            f2 = features[j]

            p = float(
                pearson.iat[i, j]
            )

            s = float(
                spearman.iat[i, j]
            )

            info1 = feature_info[f1]
            info2 = feature_info[f2]

            records.append({
                "horizon": horizon,

                "feature_1": f1,
                "feature_2": f2,

                "type_1": info1["type"],
                "type_2": info2["type"],

                "source_1": info1["source"],
                "source_2": info2["source"],

                "statistic_1": info1["statistic"],
                "statistic_2": info2["statistic"],

                "window_1": info1["window"],
                "window_2": info2["window"],

                "same_source": (
                    info1["source"]
                    == info2["source"]
                ),

                "pearson": p,
                "spearman": s,

                "abs_pearson": abs(p),
                "abs_spearman": abs(s),

                "method_difference": abs(p - s)
            })

    pairs = pd.DataFrame(records)

    expected = (
        len(features)
        * (len(features) - 1)
        // 2
    )

    if len(pairs) != expected:
        raise ValueError(
            "Unexpected correlation pair count"
        )

    return pairs


# ============================================================
# THRESHOLD SUMMARY
# ============================================================

def create_threshold_summary(
    horizon,
    pairs
):

    records = []

    for method in [
        "pearson",
        "spearman"
    ]:

        column = f"abs_{method}"

        for threshold in THRESHOLDS:

            selected = pairs[
                pairs[column] >= threshold
            ]

            records.append({
                "horizon": horizon,
                "method": method,
                "threshold": threshold,
                "pair_count": len(selected),

                "pair_percentage": (
                    len(selected)
                    / len(pairs)
                    * 100
                ),

                "same_source_pairs": int(
                    selected["same_source"].sum()
                ),

                "different_source_pairs": int(
                    (~selected["same_source"]).sum()
                )
            })

    return pd.DataFrame(records)


# ============================================================
# FEATURE TYPE SUMMARY
# ============================================================

def create_type_summary(
    horizon,
    pairs
):

    records = []

    for i, type1 in enumerate(FEATURE_TYPES):

        for type2 in FEATURE_TYPES[i:]:

            mask = (
                (
                    (pairs["type_1"] == type1)
                    & (pairs["type_2"] == type2)
                )
                |
                (
                    (pairs["type_1"] == type2)
                    & (pairs["type_2"] == type1)
                )
            )

            selected = pairs[mask]

            if selected.empty:
                continue

            records.append({
                "horizon": horizon,
                "type_1": type1,
                "type_2": type2,
                "pair_count": len(selected),

                "mean_abs_pearson": (
                    selected["abs_pearson"].mean()
                ),

                "mean_abs_spearman": (
                    selected["abs_spearman"].mean()
                ),

                "pearson_over_095": int(
                    (
                        selected["abs_pearson"]
                        >= 0.95
                    ).sum()
                ),

                "spearman_over_095": int(
                    (
                        selected["abs_spearman"]
                        >= 0.95
                    ).sum()
                )
            })

    return pd.DataFrame(records)


# ============================================================
# SOURCE VARIABLE SUMMARY
# ============================================================

def create_source_summary(
    horizon,
    pairs
):

    data = pairs.copy()

    data["source_a"] = [
        min(a, b)
        for a, b in zip(
            data["source_1"],
            data["source_2"]
        )
    ]

    data["source_b"] = [
        max(a, b)
        for a, b in zip(
            data["source_1"],
            data["source_2"]
        )
    ]

    summary = (
        data.groupby(
            ["source_a", "source_b"]
        )
        .agg(
            pair_count=("pearson", "size"),

            mean_abs_pearson=(
                "abs_pearson", "mean"
            ),

            mean_abs_spearman=(
                "abs_spearman", "mean"
            ),

            max_abs_pearson=(
                "abs_pearson", "max"
            ),

            max_abs_spearman=(
                "abs_spearman", "max"
            )
        )
        .reset_index()
    )

    summary.insert(
        0,
        "horizon",
        horizon
    )

    return summary


# ============================================================
# ROLLING WINDOW SUMMARY
# ============================================================

def create_window_summary(
    horizon,
    pairs
):

    selected = pairs[
        (pairs["type_1"] == "Rolling")
        & (pairs["type_2"] == "Rolling")
        & pairs["same_source"]
        & (
            pairs["statistic_1"]
            == pairs["statistic_2"]
        )
        & (
            pairs["window_1"]
            != pairs["window_2"]
        )
    ].copy()

    selected["window_a"] = selected[
        ["window_1", "window_2"]
    ].min(axis=1).astype(int)

    selected["window_b"] = selected[
        ["window_1", "window_2"]
    ].max(axis=1).astype(int)

    summary = (
        selected.groupby(
            ["window_a", "window_b"]
        )
        .agg(
            pair_count=("pearson", "size"),

            mean_abs_pearson=(
                "abs_pearson", "mean"
            ),

            mean_abs_spearman=(
                "abs_spearman", "mean"
            ),

            min_abs_pearson=(
                "abs_pearson", "min"
            ),

            max_abs_pearson=(
                "abs_pearson", "max"
            )
        )
        .reset_index()
    )

    summary.insert(
        0,
        "horizon",
        horizon
    )

    return selected, summary


# ============================================================
# FIGURE 1 AND 2 - FULL CORRELATION HEATMAP
# ============================================================

def plot_full_heatmap(
    horizon,
    matrix,
    method,
    feature_info,
    figure_dir
):

    features = sorted(
        matrix.columns,
        key=lambda f: (
            FEATURE_TYPES.index(
                feature_info[f]["type"]
            ),
            feature_info[f]["source"],
            f
        )
    )

    ordered = matrix.loc[
        features,
        features
    ]

    fig, ax = plt.subplots(
        figsize=(12, 11)
    )

    image = ax.imshow(
        ordered.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        interpolation="nearest"
    )

    positions = []
    labels = []

    start = 0

    for feature_type in FEATURE_TYPES:

        count = sum(
            feature_info[f]["type"]
            == feature_type
            for f in features
        )

        positions.append(
            start + (count - 1) / 2
        )

        labels.append(
            f"{feature_type} ({count})"
        )

        start += count

        if start < len(features):

            ax.axhline(
                start - 0.5,
                color="black",
                linewidth=0.7
            )

            ax.axvline(
                start - 0.5,
                color="black",
                linewidth=0.7
            )

    ax.set_xticks(positions)
    ax.set_yticks(positions)

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(labels)

    fig.colorbar(
        image,
        ax=ax,
        shrink=0.8,
        label="Correlation coefficient"
    )

    ax.set_title(
        f"{method.title()} Correlation Matrix"
        f" - {horizon}d\n"
        "180 training features"
    )

    prefix = (
        "01"
        if method == "pearson"
        else "02"
    )

    save_figure(
        fig,
        figure_dir
        / f"{prefix}_{method}_heatmap.png"
    )


# ============================================================
# FIGURE 3 - TOP CORRELATION PAIRS
# ============================================================

def plot_top_pairs(
    horizon,
    pairs,
    figure_dir
):

    data = (
        pairs.nlargest(
            20,
            "abs_pearson"
        )
        .sort_values("abs_pearson")
    )

    labels = [
        f"{a} / {b}"
        for a, b in zip(
            data["feature_1"],
            data["feature_2"]
        )
    ]

    fig, ax = plt.subplots(
        figsize=(15, 10)
    )

    y = np.arange(len(data))

    ax.barh(
        y - 0.18,
        data["abs_pearson"],
        height=0.35,
        label="Pearson",
        color="#4785D1"
    )

    ax.barh(
        y + 0.18,
        data["abs_spearman"],
        height=0.35,
        label="Spearman",
        color="#25A18E"
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        labels,
        fontsize=8
    )

    ax.set_xlim(0, 1.05)

    ax.set_xlabel(
        "Absolute correlation"
    )

    ax.set_title(
        f"Top 20 Pearson-Correlated Pairs"
        f" - {horizon}d"
    )

    ax.legend()

    save_figure(
        fig,
        figure_dir / "03_top_correlated_pairs.png"
    )


# ============================================================
# FIGURE 4 - CORRELATION THRESHOLDS
# ============================================================

def plot_thresholds(
    horizon,
    summary,
    figure_dir
):

    pearson = summary[
        summary["method"] == "pearson"
    ].sort_values("threshold")

    spearman = summary[
        summary["method"] == "spearman"
    ].sort_values("threshold")

    x = np.arange(len(THRESHOLDS))

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars1 = ax.bar(
        x - 0.18,
        pearson["pair_count"],
        width=0.36,
        label="Pearson",
        color="#4785D1"
    )

    bars2 = ax.bar(
        x + 0.18,
        spearman["pair_count"],
        width=0.36,
        label="Spearman",
        color="#25A18E"
    )

    ax.bar_label(bars1, padding=3)
    ax.bar_label(bars2, padding=3)

    ax.set_xticks(x)

    ax.set_xticklabels([
        f">= {t:.2f}"
        for t in THRESHOLDS
    ])

    ax.set_ylim(
        0,
        max(summary["pair_count"]) * 1.2 + 1
    )

    ax.set_xlabel(
        "Absolute correlation threshold"
    )

    ax.set_ylabel("Number of feature pairs")

    ax.set_title(
        f"High Correlation Counts - {horizon}d"
    )

    ax.legend()

    save_figure(
        fig,
        figure_dir / "04_correlation_thresholds.png"
    )


# ============================================================
# FIGURE 5 - FEATURE TYPE CORRELATION
# ============================================================

def plot_type_heatmap(
    horizon,
    summary,
    figure_dir
):

    matrix = pd.DataFrame(
        np.nan,
        index=FEATURE_TYPES,
        columns=FEATURE_TYPES
    )

    for row in summary.itertuples():

        matrix.loc[
            row.type_1,
            row.type_2
        ] = row.mean_abs_pearson

        matrix.loc[
            row.type_2,
            row.type_1
        ] = row.mean_abs_pearson

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        range(len(FEATURE_TYPES))
    )

    ax.set_yticks(
        range(len(FEATURE_TYPES))
    )

    ax.set_xticklabels(FEATURE_TYPES)
    ax.set_yticklabels(FEATURE_TYPES)

    for i in range(len(FEATURE_TYPES)):

        for j in range(len(FEATURE_TYPES)):

            value = matrix.iat[i, j]

            label = (
                f"{value:.3f}"
                if np.isfinite(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > 0.55
                    else "black"
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean absolute Pearson"
    )

    ax.set_title(
        f"Feature Type Relationships"
        f" - {horizon}d"
    )

    save_figure(
        fig,
        figure_dir / "05_feature_type_heatmap.png"
    )


# ============================================================
# FIGURE 6 - ROLLING WINDOW COMPARISON
# ============================================================

def plot_window_comparison(
    horizon,
    summary,
    figure_dir
):

    labels = [
        f"{a}d vs {b}d"
        for a, b in zip(
            summary["window_a"],
            summary["window_b"]
        )
    ]

    x = np.arange(len(summary))

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.bar(
        x - 0.18,
        summary["mean_abs_pearson"],
        width=0.36,
        label="Pearson",
        color="#4785D1"
    )

    ax.bar(
        x + 0.18,
        summary["mean_abs_spearman"],
        width=0.36,
        label="Spearman",
        color="#25A18E"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=25
    )

    ax.set_ylim(0, 1.05)

    ax.set_ylabel(
        "Mean absolute correlation"
    )

    ax.set_title(
        f"Rolling Window Similarity - {horizon}d\n"
        "Same source and statistic"
    )

    ax.legend()

    save_figure(
        fig,
        figure_dir / "06_rolling_window_comparison.png"
    )


# ============================================================
# CROSS-HORIZON MATRIX COMPARISON
# ============================================================

def compare_horizon_matrices(
    matrices,
    method
):

    records = []

    for i, h1 in enumerate(HORIZONS):

        for h2 in HORIZONS[i + 1:]:

            first = matrices[h1].copy()
            second = matrices[h2].copy()

            first.index = [
                normalize_feature_name(f)
                for f in first.index
            ]

            first.columns = first.index

            second.index = [
                normalize_feature_name(f)
                for f in second.index
            ]

            second.columns = second.index

            if set(first.index) != set(second.index):
                raise ValueError(
                    "Horizon feature alignment failed"
                )

            second = second.loc[
                first.index,
                first.columns
            ]

            upper = np.triu_indices(
                len(first),
                k=1
            )

            a = first.to_numpy()[upper]
            b = second.to_numpy()[upper]

            differences = np.abs(a - b)

            records.append({
                "method": method,
                "horizon_1": h1,
                "horizon_2": h2,

                "compared_pairs": len(a),

                "mean_absolute_difference": (
                    differences.mean()
                ),

                "median_absolute_difference": (
                    np.median(differences)
                ),

                "max_absolute_difference": (
                    differences.max()
                ),

                "matrix_pattern_correlation": (
                    np.corrcoef(a, b)[0, 1]
                )
            })

    return pd.DataFrame(records)


# ============================================================
# ANALYZE ONE HORIZON
# ============================================================

def analyze_horizon(horizon):

    tables, figures = get_paths(horizon)

    frame, features = (
        load_training_features(horizon)
    )

    feature_info = {
        feature: classify_feature(feature)
        for feature in features
    }

    print("\nCalculating Pearson...")

    pearson = calculate_correlation(
        frame,
        "pearson"
    )

    print("[DONE] Pearson")

    print("\nCalculating Spearman...")

    spearman = calculate_correlation(
        frame,
        "spearman"
    )

    print("[DONE] Spearman")

    del frame
    gc.collect()

    pearson.to_csv(
        tables / "pearson_correlation_matrix.csv"
    )

    spearman.to_csv(
        tables / "spearman_correlation_matrix.csv"
    )

    pairs = create_pair_table(
        horizon,
        pearson,
        spearman,
        feature_info
    )

    pairs.to_csv(
        tables / "all_correlation_pairs.csv",
        index=False
    )

    for method in [
        "pearson",
        "spearman"
    ]:

        column = f"abs_{method}"

        high = pairs[
            pairs[column] >= 0.95
        ].sort_values(
            column,
            ascending=False
        )

        high.to_csv(
            tables
            / f"high_{method}_correlation_pairs.csv",
            index=False
        )

    threshold_summary = (
        create_threshold_summary(
            horizon,
            pairs
        )
    )

    type_summary = create_type_summary(
        horizon,
        pairs
    )

    source_summary = create_source_summary(
        horizon,
        pairs
    )

    window_pairs, window_summary = (
        create_window_summary(
            horizon,
            pairs
        )
    )

    threshold_summary.to_csv(
        tables / "correlation_threshold_summary.csv",
        index=False
    )

    type_summary.to_csv(
        tables / "feature_type_correlation_summary.csv",
        index=False
    )

    source_summary.to_csv(
        tables / "source_variable_correlation_summary.csv",
        index=False
    )

    window_pairs.to_csv(
        tables / "rolling_window_correlation_pairs.csv",
        index=False
    )

    window_summary.to_csv(
        tables / "rolling_window_correlation_summary.csv",
        index=False
    )

    pairs.nlargest(
        30,
        "method_difference"
    ).to_csv(
        tables / "pearson_spearman_differences.csv",
        index=False
    )

    print("\nGenerating figures...")

    plot_full_heatmap(
        horizon,
        pearson,
        "pearson",
        feature_info,
        figures
    )

    plot_full_heatmap(
        horizon,
        spearman,
        "spearman",
        feature_info,
        figures
    )

    plot_top_pairs(
        horizon,
        pairs,
        figures
    )

    plot_thresholds(
        horizon,
        threshold_summary,
        figures
    )

    plot_type_heatmap(
        horizon,
        type_summary,
        figures
    )

    plot_window_comparison(
        horizon,
        window_summary,
        figures
    )

    print("\nCORRELATION THRESHOLD SUMMARY")

    print(
        threshold_summary.to_string(
            index=False
        )
    )

    print("\nTOP 10 PEARSON CORRELATIONS")

    print(
        pairs.nlargest(
            10,
            "abs_pearson"
        )[
            [
                "feature_1",
                "feature_2",
                "pearson",
                "spearman"
            ]
        ].to_string(index=False)
    )

    print("\nROLLING WINDOW SUMMARY")

    print(
        window_summary.to_string(
            index=False
        )
    )

    return (
        pearson,
        spearman,
        pairs,
        threshold_summary,
        window_summary
    )


# ============================================================
# CROSS-HORIZON REPORTS
# ============================================================

def save_cross_horizon_reports(
    all_pairs,
    all_thresholds,
    all_windows,
    pearson_matrices,
    spearman_matrices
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

    all_pairs.to_csv(
        tables / "all_horizon_correlation_pairs.csv",
        index=False
    )

    all_thresholds.to_csv(
        tables / "horizon_threshold_comparison.csv",
        index=False
    )

    all_windows.to_csv(
        tables / "horizon_rolling_window_comparison.csv",
        index=False
    )

    matrix_comparison = pd.concat([
        compare_horizon_matrices(
            pearson_matrices,
            "pearson"
        ),

        compare_horizon_matrices(
            spearman_matrices,
            "spearman"
        )
    ], ignore_index=True)

    matrix_comparison.to_csv(
        tables / "horizon_matrix_comparison.csv",
        index=False
    )

    # Figure 1: High correlation counts.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for method, color in [
        ("pearson", "#4785D1"),
        ("spearman", "#25A18E")
    ]:

        selected = all_thresholds[
            (all_thresholds["method"] == method)
            & (all_thresholds["threshold"] == 0.95)
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["pair_count"],
            marker="o",
            color=color,
            label=method.title()
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel("Forecast horizon (days)")

    ax.set_ylabel(
        "Number of pairs with |r| >= 0.95"
    )

    ax.set_title(
        "Highly Correlated Feature Pairs Across Horizons"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures / "01_high_correlation_horizon_comparison.png"
    )

    # Figure 2: Pearson correlation distributions.

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    data = [
        all_pairs.loc[
            all_pairs["horizon"] == h,
            "abs_pearson"
        ].to_numpy()
        for h in HORIZONS
    ]

    ax.boxplot(
        data,
        showfliers=False,
        patch_artist=True
    )

    ax.set_xticks(
        range(1, len(HORIZONS) + 1)
    )

    ax.set_xticklabels([
        f"{h}d"
        for h in HORIZONS
    ])

    ax.set_ylim(0, 1.05)

    ax.set_ylabel(
        "Absolute Pearson correlation"
    )

    ax.set_title(
        "Correlation Distributions Across Horizons"
    )

    save_figure(
        fig,
        figures / "02_horizon_correlation_distributions.png"
    )

    # Figure 3: Correlation matrix similarity.

    similarity = pd.DataFrame(
        np.eye(len(HORIZONS)),
        index=HORIZONS,
        columns=HORIZONS
    )

    selected = matrix_comparison[
        matrix_comparison["method"]
        == "pearson"
    ]

    for row in selected.itertuples():

        similarity.loc[
            row.horizon_1,
            row.horizon_2
        ] = row.matrix_pattern_correlation

        similarity.loc[
            row.horizon_2,
            row.horizon_1
        ] = row.matrix_pattern_correlation

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        similarity,
        cmap="Blues",
        vmin=0,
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

            value = similarity.iat[i, j]

            ax.text(
                j,
                i,
                f"{value:.5f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > 0.55
                    else "black"
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Matrix pattern correlation"
    )

    ax.set_title(
        "Pearson Correlation Structure Similarity"
    )

    save_figure(
        fig,
        figures / "03_horizon_matrix_similarity.png"
    )

    return matrix_comparison


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 70)

    print(
        "POST-FE EDA - FEATURE CORRELATION ANALYSIS"
    )

    print("=" * 70)

    print("Dataset: TRAIN ONLY")
    print("Pearson: Full training dataset")
    print("Spearman: Full training dataset")

    pearson_matrices = {}
    spearman_matrices = {}

    all_pairs = []
    all_thresholds = []
    all_windows = []

    for horizon in HORIZONS:

        print("\n" + "=" * 70)

        print(
            f"HORIZON: {horizon} DAYS"
        )

        print("=" * 70)

        (
            pearson,
            spearman,
            pairs,
            thresholds,
            windows
        ) = analyze_horizon(horizon)

        pearson_matrices[horizon] = pearson

        spearman_matrices[horizon] = spearman

        all_pairs.append(pairs)

        all_thresholds.append(thresholds)

        all_windows.append(windows)

        gc.collect()

    combined_pairs = pd.concat(
        all_pairs,
        ignore_index=True
    )

    combined_thresholds = pd.concat(
        all_thresholds,
        ignore_index=True
    )

    combined_windows = pd.concat(
        all_windows,
        ignore_index=True
    )

    expected_pairs = (
        len(HORIZONS)
        * EXPECTED_FEATURES
        * (EXPECTED_FEATURES - 1)
        // 2
    )

    if len(combined_pairs) != expected_pairs:

        raise ValueError(
            "Unexpected total correlation pairs"
        )

    comparison = save_cross_horizon_reports(
        combined_pairs,
        combined_thresholds,
        combined_windows,
        pearson_matrices,
        spearman_matrices
    )

    print("\n" + "=" * 70)

    print("FINAL CORRELATION ANALYSIS SUMMARY")

    print("=" * 70)

    print(f"Horizons: {len(HORIZONS)}")

    print(
        f"Features per horizon: "
        f"{EXPECTED_FEATURES}"
    )

    print(
        f"Training rows per horizon: "
        f"{EXPECTED_ROWS:,}"
    )

    print(
        f"Total unique pairs: "
        f"{len(combined_pairs):,}"
    )

    print("\nHIGH CORRELATION SUMMARY")

    print(
        combined_thresholds[
            combined_thresholds["threshold"]
            >= 0.95
        ].to_string(index=False)
    )

    print("\nHORIZON MATRIX COMPARISON")

    print(
        comparison.to_string(index=False)
    )

    elapsed = (
        time.perf_counter() - start
    )

    print(
        f"\nReports saved to: {OUTPUT_DIR}"
    )

    print(
        f"Elapsed time: {elapsed / 60:.2f} minutes"
    )

    print(
        "\nFEATURE CORRELATION ANALYSIS "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
