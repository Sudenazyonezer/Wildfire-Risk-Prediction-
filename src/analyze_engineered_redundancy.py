
from pathlib import Path
from itertools import combinations
import gc
import json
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

EDA_DIR = (
    ROOT
    / "outputs/EDA/Post_Feature_Engineering"
)

OUTPUT_DIR = EDA_DIR / "Feature_Redundancy"

DISTRIBUTION_DIR = EDA_DIR / "Feature_Distributions"

TARGET_DIR = EDA_DIR / "Feature_Target_Relationships"

HORIZONS = [1, 3, 7, 14, 30]
WINDOWS = [3, 7, 14, 30]

EXPECTED_ROWS = 574275
EXPECTED_FEATURES = 180

CORRELATION_THRESHOLDS = [
    0.90,
    0.95,
    0.99,
    0.999
]

NEAR_CONSTANT_THRESHOLD = 0.99

RTOL = 1e-6
ATOL = 1e-5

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

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10
})


# ============================================================
# HELPERS
# ============================================================

def normalize_feature(feature):

    import re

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

    if "_lag_" in feature:
        return "Lag"

    raise ValueError(
        f"Unknown feature: {feature}"
    )


def get_paths(horizon):

    base = OUTPUT_DIR / f"horizon_{horizon}d"

    tables = base / "tables"
    figures = base / "figures"
    feature_sets = base / "feature_sets"

    for path in [
        tables,
        figures,
        feature_sets
    ]:
        path.mkdir(
            parents=True,
            exist_ok=True
        )

    return tables, figures, feature_sets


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
# LOAD PREVIOUS EDA REPORTS
# ============================================================

def load_previous_reports(horizon, features):

    distribution_path = (
        DISTRIBUTION_DIR
        / f"horizon_{horizon}d"
        / "tables"
        / "feature_distribution_statistics.csv"
    )

    target_path = (
        TARGET_DIR
        / f"horizon_{horizon}d"
        / "tables"
        / "feature_target_metrics.csv"
    )

    for path in [
        distribution_path,
        target_path
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    distributions = pd.read_csv(
        distribution_path
    )

    target_metrics = pd.read_csv(
        target_path
    )

    for name, frame in [
        ("Distribution", distributions),
        ("Target", target_metrics)
    ]:

        if frame["feature"].duplicated().any():
            raise ValueError(
                f"Duplicate features in {name} report"
            )

        if set(frame["feature"]) != set(features):
            raise ValueError(
                f"{name} report feature mismatch"
            )

        if "horizon" in frame.columns:

            if not frame["horizon"].eq(horizon).all():

                raise ValueError(
                    f"{name} report horizon mismatch"
                )

    required_distribution = [
        "feature",
        "unique_values",
        "mode_frequency",
        "zero_percent",
        "std"
    ]

    required_target = [
        "feature",
        "abs_point_biserial",
        "mutual_information",
        "average_precision",
        "positive_prevalence"
    ]

    for column in required_distribution:

        if column not in distributions.columns:
            raise KeyError(column)

    for column in required_target:

        if column not in target_metrics.columns:
            raise KeyError(column)

    combined = distributions[
        required_distribution
    ].merge(
        target_metrics[required_target],
        on="feature",
        validate="one_to_one"
    )

    combined["feature_type"] = (
        combined["feature"].map(
            classify_feature
        )
    )

    print(
        "[PASS] Previous EDA reports aligned"
    )

    return combined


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
        column
        for column in parquet.schema_arrow.names
        if column not in METADATA + [TARGET]
    ]

    if len(features) != EXPECTED_FEATURES:

        raise ValueError(
            f"Expected 180 features, got {len(features)}"
        )

    if len(set(features)) != len(features):
        raise ValueError("Duplicate column names")

    frame = pd.read_parquet(
        path,
        columns=features
    )

    if len(frame) != EXPECTED_ROWS:
        raise ValueError("Unexpected row count")

    for feature in features:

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
# NEAR-CONSTANT FEATURE ANALYSIS
# ============================================================

def analyze_near_constant(
    horizon,
    reports,
    frame
):

    results = reports.copy()

    # Verify mode frequency against the actual
    # training data for every reported candidate.

    candidates = results[
        results["mode_frequency"]
        >= NEAR_CONSTANT_THRESHOLD
    ].copy()

    records = []

    for _, row in candidates.iterrows():

        feature = row["feature"]

        counts = frame[feature].value_counts(
            dropna=False
        )

        actual_frequency = (
            counts.iloc[0] / len(frame)
        )

        records.append({
            "horizon": horizon,
            "feature": feature,
            "reported_mode_frequency":
                row["mode_frequency"],
            "verified_mode_frequency":
                actual_frequency,
            "mode_value": counts.index[0],
            "unique_values":
                row["unique_values"],
            "zero_percent":
                row["zero_percent"],
            "point_biserial_absolute":
                row["abs_point_biserial"],
            "mutual_information":
                row["mutual_information"],
            "average_precision":
                row["average_precision"],
            "positive_prevalence":
                row["positive_prevalence"],
            "ap_above_prevalence":
                row["average_precision"]
                - row["positive_prevalence"],
            "verified_near_constant":
                actual_frequency
                >= NEAR_CONSTANT_THRESHOLD
        })

    columns = [
        "horizon",
        "feature",
        "reported_mode_frequency",
        "verified_mode_frequency",
        "mode_value",
        "unique_values",
        "zero_percent",
        "point_biserial_absolute",
        "mutual_information",
        "average_precision",
        "positive_prevalence",
        "ap_above_prevalence",
        "verified_near_constant"
    ]

    return pd.DataFrame(
        records,
        columns=columns
    )


# ============================================================
# MATHEMATICAL REDUNDANCY
# ============================================================

def analyze_mathematical_redundancy(
    horizon,
    frame
):

    records = []

    # For a complete fixed-length window:
    #
    # rolling_sum = rolling_mean * window_size
    #
    # ET0 has both rolling mean and rolling sum.

    for window in WINDOWS:

        mean_feature = (
            f"evapotranspiration_et0"
            f"_roll_mean_{window}"
        )

        sum_feature = (
            f"evapotranspiration_et0"
            f"_roll_sum_{window}"
        )

        if mean_feature not in frame.columns:
            raise KeyError(mean_feature)

        if sum_feature not in frame.columns:
            raise KeyError(sum_feature)

        mean_values = frame[
            mean_feature
        ].to_numpy(dtype=np.float64)

        sum_values = frame[
            sum_feature
        ].to_numpy(dtype=np.float64)

        expected = mean_values * window

        errors = np.abs(
            sum_values - expected
        )

        matches = np.isclose(
            sum_values,
            expected,
            rtol=RTOL,
            atol=ATOL
        )

        verified = bool(matches.all())

        records.append({
            "horizon": horizon,
            "window_days": window,
            "keep_feature": mean_feature,
            "remove_candidate": sum_feature,
            "relationship":
                f"sum = mean * {window}",
            "compared_rows": len(frame),
            "matching_rows":
                int(matches.sum()),
            "mismatching_rows":
                int((~matches).sum()),
            "match_percent":
                matches.mean() * 100,
            "mean_absolute_error":
                errors.mean(),
            "max_absolute_error":
                errors.max(),
            "rtol": RTOL,
            "atol": ATOL,
            "verified": verified
        })

    return pd.DataFrame(records)


# ============================================================
# FULL TRAINING CORRELATION
# ============================================================

def calculate_correlation(frame):

    print(
        "[RUNNING] Full training Pearson correlation"
    )

    # Standardize in float64 and calculate the
    # correlation matrix using matrix multiplication.

    values = frame.to_numpy(
        dtype=np.float64,
        copy=True
    )

    values -= values.mean(
        axis=0
    )

    norms = np.sqrt(
        np.einsum(
            "ij,ij->j",
            values,
            values
        )
    )

    if np.any(norms == 0):
        raise ValueError(
            "Zero-variance feature"
        )

    values /= norms

    matrix = values.T @ values

    matrix = np.clip(
        matrix,
        -1.0,
        1.0
    )

    np.fill_diagonal(
        matrix,
        1.0
    )

    correlation = pd.DataFrame(
        matrix,
        index=frame.columns,
        columns=frame.columns
    )

    del values
    gc.collect()

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Invalid correlation matrix"
        )

    print("[DONE] Pearson correlation")

    return correlation


# ============================================================
# HIGH CORRELATION PAIRS
# ============================================================

def analyze_correlation_pairs(
    horizon,
    correlation
):

    records = []

    for feature_a, feature_b in combinations(
        correlation.columns,
        2
    ):

        value = float(
            correlation.loc[
                feature_a,
                feature_b
            ]
        )

        records.append({
            "horizon": horizon,
            "feature_a": feature_a,
            "feature_b": feature_b,
            "feature_a_type":
                classify_feature(feature_a),
            "feature_b_type":
                classify_feature(feature_b),
            "pearson_correlation": value,
            "absolute_correlation": abs(value)
        })

    results = pd.DataFrame(records)

    expected_pairs = (
        EXPECTED_FEATURES
        * (EXPECTED_FEATURES - 1)
        // 2
    )

    if len(results) != expected_pairs:

        raise ValueError(
            "Incomplete correlation pairs"
        )

    return results.sort_values(
        "absolute_correlation",
        ascending=False
    ).reset_index(drop=True)


# ============================================================
# EXACT DUPLICATE DETECTION
# ============================================================

def analyze_exact_duplicates(
    horizon,
    frame,
    pairs
):

    # Identical nonconstant features must have
    # Pearson correlation approximately equal to 1.

    candidates = pairs[
        pairs["pearson_correlation"]
        >= 1.0 - 1e-10
    ]

    records = []

    for _, row in candidates.iterrows():

        feature_a = row["feature_a"]
        feature_b = row["feature_b"]

        a = frame[feature_a].to_numpy()
        b = frame[feature_b].to_numpy()

        identical = np.array_equal(a, b)

        records.append({
            "horizon": horizon,
            "feature_a": feature_a,
            "feature_b": feature_b,
            "pearson_correlation":
                row["pearson_correlation"],
            "compared_rows": len(frame),
            "exact_duplicate": identical
        })

    return pd.DataFrame(
        records,
        columns=[
            "horizon",
            "feature_a",
            "feature_b",
            "pearson_correlation",
            "compared_rows",
            "exact_duplicate"
        ]
    )


# ============================================================
# CORRELATION CLUSTERING
# ============================================================

def build_correlation_clusters(
    horizon,
    correlation,
    threshold
):

    features = correlation.columns.tolist()

    parent = {
        feature: feature
        for feature in features
    }

    def find(feature):

        while parent[feature] != feature:

            parent[feature] = parent[
                parent[feature]
            ]

            feature = parent[feature]

        return feature

    def union(a, b):

        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for a, b in combinations(
        features,
        2
    ):

        if abs(
            correlation.loc[a, b]
        ) >= threshold:

            union(a, b)

    groups = {}

    for feature in features:

        root = find(feature)

        groups.setdefault(
            root,
            []
        ).append(feature)

    sorted_groups = sorted(
        groups.values(),
        key=lambda group: (
            -len(group),
            group[0]
        )
    )

    records = []

    for cluster_id, members in enumerate(
        sorted_groups,
        start=1
    ):

        for feature in members:

            records.append({
                "horizon": horizon,
                "threshold": threshold,
                "cluster_id": cluster_id,
                "cluster_size": len(members),
                "feature": feature,
                "feature_type":
                    classify_feature(feature)
            })

    return pd.DataFrame(records)


# ============================================================
# GREEDY CORRELATION FEATURE SELECTION
# ============================================================

def select_correlation_features(
    horizon,
    candidates,
    correlation,
    reports,
    threshold
):

    # Protect calendar encodings and elevation.
    # Correlation pruning is applied to dynamic
    # environmental features only.

    protected = [
        feature
        for feature in candidates
        if feature in CALENDAR + STATIC
    ]

    dynamic = [
        feature
        for feature in candidates
        if feature not in protected
    ]

    scores = reports.set_index(
        "feature"
    )["average_precision"].to_dict()

    # Prefer features with higher training-only
    # single-feature AP.
    #
    # This is a supervised selection heuristic,
    # not proof of optimal model performance.

    ordered = sorted(
        dynamic,
        key=lambda feature: (
            -scores[feature],
            feature
        )
    )

    selected_dynamic = []
    removal_records = []

    for feature in ordered:

        conflicts = [
            retained
            for retained in selected_dynamic
            if abs(
                correlation.loc[
                    feature,
                    retained
                ]
            ) >= threshold
        ]

        if conflicts:

            representative = max(
                conflicts,
                key=lambda retained: abs(
                    correlation.loc[
                        feature,
                        retained
                    ]
                )
            )

            removal_records.append({
                "horizon": horizon,
                "threshold": threshold,
                "removed_feature": feature,
                "retained_feature":
                    representative,
                "absolute_correlation":
                    abs(
                        correlation.loc[
                            feature,
                            representative
                        ]
                    ),
                "removed_feature_ap":
                    scores[feature],
                "retained_feature_ap":
                    scores[representative],
                "reason":
                    "High absolute Pearson correlation"
            })

        else:

            selected_dynamic.append(feature)

    retained_set = set(
        selected_dynamic + protected
    )

    # Preserve original schema order.

    selected = [
        feature
        for feature in candidates
        if feature in retained_set
    ]

    # Verify no retained dynamic pair violates
    # the selected correlation threshold.

    for a, b in combinations(
        selected_dynamic,
        2
    ):

        if abs(
            correlation.loc[a, b]
        ) >= threshold:

            raise ValueError(
                "Correlation pruning failed"
            )

    removal_log = pd.DataFrame(
        removal_records,
        columns=[
            "horizon",
            "threshold",
            "removed_feature",
            "retained_feature",
            "absolute_correlation",
            "removed_feature_ap",
            "retained_feature_ap",
            "reason"
        ]
    )

    return selected, removal_log


# ============================================================
# CREATE FEATURE SETS
# ============================================================

def create_feature_sets(
    horizon,
    features,
    mathematical,
    near_constant,
    correlation,
    reports
):

    mathematical_remove = set(
        mathematical.loc[
            mathematical["verified"],
            "remove_candidate"
        ]
    )

    # Conservative near-constant candidate:
    # verify the specific precipitation feature
    # identified in previous EDA.

    near_constant_remove = set(
        near_constant.loc[
            near_constant[
                "verified_near_constant"
            ].eq(True)
            & near_constant["feature"].eq(
                "precipitation_sum_roll_min_30"
            ),
            "feature"
        ]
    )

    basic_remove = (
        mathematical_remove
        | near_constant_remove
    )

    dynamic = [
        feature
        for feature in features
        if feature not in CALENDAR + STATIC
    ]

    mathematical_reduced = [
        feature
        for feature in features
        if feature not in mathematical_remove
    ]

    basic_reduced = [
        feature
        for feature in features
        if feature not in basic_remove
    ]

    feature_sets = {
        "full": features.copy(),

        "mathematical_reduced":
            mathematical_reduced,

        "basic_reduced":
            basic_reduced,

        "dynamic_only":
            dynamic,

        "dynamic_reduced": [
            feature
            for feature in dynamic
            if feature not in basic_remove
        ],

        "calendar_only": [
            feature
            for feature in features
            if feature in CALENDAR
        ],

        "without_elevation": [
            feature
            for feature in features
            if feature != "elevation"
        ],

        "elevation_only": [
            feature
            for feature in features
            if feature == "elevation"
        ]
    }

    removal_logs = []

    for threshold in [0.95, 0.99]:

        selected, log = (
            select_correlation_features(
                horizon,
                basic_reduced,
                correlation,
                reports,
                threshold
            )
        )

        name = (
            f"correlation_reduced_"
            f"{int(threshold * 100)}"
        )

        feature_sets[name] = selected

        removal_logs.append(log)

    removal_log = pd.concat(
        removal_logs,
        ignore_index=True
    )

    return (
        feature_sets,
        removal_log,
        mathematical_remove,
        near_constant_remove
    )


# ============================================================
# SAVE FEATURE SETS
# ============================================================

def save_feature_sets(
    horizon,
    feature_sets,
    original_features,
    output_dir
):

    records = []

    for name, selected in feature_sets.items():

        if len(selected) != len(set(selected)):
            raise ValueError(
                f"Duplicate features in {name}"
            )

        if not set(selected).issubset(
            original_features
        ):
            raise ValueError(
                f"Invalid feature set: {name}"
            )

        if not selected:
            raise ValueError(
                f"Empty feature set: {name}"
            )

        removed = [
            feature
            for feature in original_features
            if feature not in selected
        ]

        payload = {
            "horizon": horizon,
            "feature_set": name,
            "feature_count": len(selected),
            "features": selected,
            "removed_features": removed,
            "selection_data": "training_only"
        }

        with open(
            output_dir / f"{name}.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                payload,
                file,
                indent=4,
                ensure_ascii=False
            )

        pd.DataFrame({
            "feature": selected
        }).to_csv(
            output_dir / f"{name}.csv",
            index=False
        )

        records.append({
            "horizon": horizon,
            "feature_set": name,
            "original_features":
                len(original_features),
            "selected_features":
                len(selected),
            "removed_features":
                len(removed),
            "reduction_percent":
                len(removed)
                / len(original_features)
                * 100,
            "lag_features":
                sum(
                    classify_feature(f) == "Lag"
                    for f in selected
                ),
            "rolling_features":
                sum(
                    classify_feature(f) == "Rolling"
                    for f in selected
                ),
            "calendar_features":
                sum(
                    f in CALENDAR
                    for f in selected
                ),
            "static_features":
                sum(
                    f in STATIC
                    for f in selected
                )
        })

    return pd.DataFrame(records)


# ============================================================
# FIGURE 1 - CORRELATION THRESHOLDS
# ============================================================

def plot_correlation_thresholds(
    horizon,
    threshold_summary,
    figure_dir
):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    labels = [
        f">= {threshold}"
        for threshold in threshold_summary[
            "threshold"
        ]
    ]

    bars = ax.bar(
        labels,
        threshold_summary["pair_count"],
        color="#4785D1"
    )

    ax.bar_label(
        bars,
        fmt="%d",
        padding=4
    )

    ax.set_ylabel(
        "Number of feature pairs"
    )

    ax.set_title(
        f"Highly Correlated Feature Pairs"
        f" - {horizon}d"
    )

    ax.margins(y=0.15)

    save_figure(
        fig,
        figure_dir
        / "01_correlation_threshold_counts.png"
    )


# ============================================================
# FIGURE 2 - FEATURE SET SIZES
# ============================================================

def plot_feature_set_sizes(
    horizon,
    summary,
    figure_dir
):

    selected = summary.sort_values(
        "selected_features"
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    bars = ax.barh(
        selected["feature_set"],
        selected["selected_features"],
        color="#25A18E"
    )

    ax.bar_label(
        bars,
        padding=4
    )

    ax.set_xlim(
        0,
        EXPECTED_FEATURES + 25
    )

    ax.set_xlabel(
        "Retained feature count"
    )

    ax.set_title(
        f"Alternative Feature Sets - {horizon}d"
    )

    save_figure(
        fig,
        figure_dir
        / "02_feature_set_sizes.png"
    )


# ============================================================
# ANALYZE ONE HORIZON
# ============================================================

def analyze_horizon(horizon):

    tables, figures, feature_dir = (
        get_paths(horizon)
    )

    frame, features = (
        load_training_features(horizon)
    )

    reports = load_previous_reports(
        horizon,
        features
    )

    near_constant = analyze_near_constant(
        horizon,
        reports,
        frame
    )

    mathematical = (
        analyze_mathematical_redundancy(
            horizon,
            frame
        )
    )

    correlation = calculate_correlation(
        frame
    )

    pairs = analyze_correlation_pairs(
        horizon,
        correlation
    )

    duplicates = analyze_exact_duplicates(
        horizon,
        frame,
        pairs
    )

    threshold_records = []
    cluster_records = []

    for threshold in CORRELATION_THRESHOLDS:

        selected = pairs[
            pairs["absolute_correlation"]
            >= threshold
        ]

        involved = set(
            selected["feature_a"]
        ) | set(
            selected["feature_b"]
        )

        clusters = (
            build_correlation_clusters(
                horizon,
                correlation,
                threshold
            )
        )

        cluster_records.append(clusters)

        threshold_records.append({
            "horizon": horizon,
            "threshold": threshold,
            "pair_count": len(selected),
            "involved_features":
                len(involved),
            "total_clusters":
                clusters["cluster_id"].nunique(),
            "non_singleton_clusters":
                clusters.loc[
                    clusters["cluster_size"] > 1,
                    "cluster_id"
                ].nunique(),
            "largest_cluster":
                clusters["cluster_size"].max()
        })

        selected.to_csv(
            tables
            / f"correlation_pairs_{threshold}.csv",
            index=False
        )

    threshold_summary = pd.DataFrame(
        threshold_records
    )

    clusters = pd.concat(
        cluster_records,
        ignore_index=True
    )

    (
        feature_sets,
        removal_log,
        mathematical_remove,
        near_constant_remove
    ) = create_feature_sets(
        horizon,
        features,
        mathematical,
        near_constant,
        correlation,
        reports
    )

    feature_set_summary = save_feature_sets(
        horizon,
        feature_sets,
        features,
        feature_dir
    )

    near_constant.to_csv(
        tables / "near_constant_review.csv",
        index=False
    )

    mathematical.to_csv(
        tables / "mathematical_redundancy.csv",
        index=False
    )

    duplicates.to_csv(
        tables / "exact_duplicate_review.csv",
        index=False
    )

    correlation.to_csv(
        tables / "pearson_correlation_matrix.csv"
    )

    pairs.to_csv(
        tables / "all_correlation_pairs.csv",
        index=False
    )

    threshold_summary.to_csv(
        tables / "correlation_threshold_summary.csv",
        index=False
    )

    clusters.to_csv(
        tables / "correlation_clusters.csv",
        index=False
    )

    removal_log.to_csv(
        tables / "correlation_removal_log.csv",
        index=False
    )

    feature_set_summary.to_csv(
        tables / "feature_set_summary.csv",
        index=False
    )

    plot_correlation_thresholds(
        horizon,
        threshold_summary,
        figures
    )

    plot_feature_set_sizes(
        horizon,
        feature_set_summary,
        figures
    )

    print("\nMATHEMATICAL REDUNDANCY")

    print(
        mathematical[
            [
                "window_days",
                "remove_candidate",
                "match_percent",
                "max_absolute_error",
                "verified"
            ]
        ].to_string(index=False)
    )

    print("\nNEAR-CONSTANT FEATURES")

    if near_constant.empty:

        print("No candidates")

    else:

        print(
            near_constant[
                [
                    "feature",
                    "verified_mode_frequency",
                    "average_precision",
                    "verified_near_constant"
                ]
            ].to_string(index=False)
        )

    print("\nEXACT DUPLICATE COUNT")

    print(
        int(
            duplicates[
                "exact_duplicate"
            ].sum()
        )
    )

    print("\nCORRELATION THRESHOLDS")

    print(
        threshold_summary.to_string(
            index=False
        )
    )

    print("\nFEATURE SET SUMMARY")

    print(
        feature_set_summary[
            [
                "feature_set",
                "selected_features",
                "removed_features"
            ]
        ].to_string(index=False)
    )

    print("\nBASIC REMOVAL CANDIDATES")

    for feature in sorted(
        mathematical_remove
        | near_constant_remove
    ):
        print(f" - {feature}")

    del frame
    del correlation
    gc.collect()

    return {
        "horizon": horizon,
        "feature_sets": feature_sets,
        "feature_set_summary":
            feature_set_summary,
        "threshold_summary":
            threshold_summary,
        "mathematical":
            mathematical,
        "near_constant":
            near_constant,
        "duplicates":
            duplicates
    }


# ============================================================
# CROSS-HORIZON COMPARISON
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

    summaries = pd.concat(
        [
            result["feature_set_summary"]
            for result in results
        ],
        ignore_index=True
    )

    thresholds = pd.concat(
        [
            result["threshold_summary"]
            for result in results
        ],
        ignore_index=True
    )

    mathematical = pd.concat(
        [
            result["mathematical"]
            for result in results
        ],
        ignore_index=True
    )

    near_constant = pd.concat(
        [
            result["near_constant"]
            for result in results
        ],
        ignore_index=True
    )

    duplicates = pd.concat(
        [
            result["duplicates"]
            for result in results
        ],
        ignore_index=True
    )

    summaries.to_csv(
        tables / "all_feature_set_summaries.csv",
        index=False
    )

    thresholds.to_csv(
        tables / "all_correlation_thresholds.csv",
        index=False
    )

    mathematical.to_csv(
        tables / "all_mathematical_redundancy.csv",
        index=False
    )

    near_constant.to_csv(
        tables / "all_near_constant_reviews.csv",
        index=False
    )

    duplicates.to_csv(
        tables / "all_exact_duplicate_reviews.csv",
        index=False
    )

    # --------------------------------------------------------
    # COMMON REMOVAL CANDIDATES
    # --------------------------------------------------------

    records = []

    reference = results[0]

    normalized_features = [
        normalize_feature(feature)
        for feature in reference[
            "feature_sets"
        ]["full"]
    ]

    for set_name in reference["feature_sets"]:

        selected_by_horizon = {}

        for result in results:

            horizon = result["horizon"]

            selected_by_horizon[horizon] = {
                normalize_feature(feature)
                for feature in result[
                    "feature_sets"
                ][set_name]
            }

        for feature in normalized_features:

            record = {
                "feature_set": set_name,
                "normalized_feature": feature
            }

            for horizon in HORIZONS:

                record[
                    f"selected_{horizon}d"
                ] = (
                    feature
                    in selected_by_horizon[horizon]
                )

            selected_count = sum(
                record[f"selected_{h}d"]
                for h in HORIZONS
            )

            record[
                "selected_horizon_count"
            ] = selected_count

            record[
                "removed_horizon_count"
            ] = (
                len(HORIZONS)
                - selected_count
            )

            record[
                "selected_in_all_horizons"
            ] = (
                selected_count == len(HORIZONS)
            )

            record[
                "removed_in_all_horizons"
            ] = (
                selected_count == 0
            )

            records.append(record)

    consistency = pd.DataFrame(records)

    consistency.to_csv(
        tables
        / "feature_selection_consistency.csv",
        index=False
    )

    common_basic_removals = consistency[
        consistency["feature_set"].eq(
            "basic_reduced"
        )
        & consistency[
            "removed_in_all_horizons"
        ]
    ]

    common_basic_removals.to_csv(
        tables
        / "common_basic_removal_candidates.csv",
        index=False
    )

    # --------------------------------------------------------
    # FIGURE 1 - FEATURE COUNTS ACROSS HORIZONS
    # --------------------------------------------------------

    selected_sets = [
        "full",
        "basic_reduced",
        "dynamic_reduced",
        "correlation_reduced_95",
        "correlation_reduced_99"
    ]

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for name in selected_sets:

        selected = summaries[
            summaries["feature_set"] == name
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["selected_features"],
            marker="o",
            label=name
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Retained features"
    )

    ax.set_title(
        "Feature Reduction Across Horizons"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures
        / "01_feature_reduction_across_horizons.png"
    )

    # --------------------------------------------------------
    # FIGURE 2 - HIGH CORRELATION PAIR COUNTS
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for threshold in CORRELATION_THRESHOLDS:

        selected = thresholds[
            thresholds["threshold"] == threshold
        ].sort_values("horizon")

        ax.plot(
            selected["horizon"],
            selected["pair_count"],
            marker="o",
            label=f"|r| >= {threshold}"
        )

    ax.set_xticks(HORIZONS)

    ax.set_xlabel(
        "Forecast horizon (days)"
    )

    ax.set_ylabel(
        "Highly correlated feature pairs"
    )

    ax.set_title(
        "Correlation Redundancy Across Horizons"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        figures
        / "02_correlation_pairs_across_horizons.png"
    )

    # --------------------------------------------------------
    # FIGURE 3 - FEATURE SET HEATMAP
    # --------------------------------------------------------

    pivot = summaries.pivot(
        index="feature_set",
        columns="horizon",
        values="selected_features"
    ).reindex(
        columns=HORIZONS
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    image = ax.imshow(
        pivot.to_numpy(),
        cmap="YlGnBu",
        aspect="auto",
        vmin=0,
        vmax=EXPECTED_FEATURES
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
                str(int(value)),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > 110
                    else "black"
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Feature count"
    )

    ax.set_title(
        "Alternative Feature Set Sizes"
    )

    save_figure(
        fig,
        figures
        / "03_feature_set_comparison_heatmap.png"
    )

    print("\nCROSS-HORIZON FEATURE SET COUNTS")

    print(pivot.to_string())

    print("\nCOMMON BASIC REMOVAL CANDIDATES")

    print(
        common_basic_removals[
            [
                "normalized_feature",
                "removed_horizon_count"
            ]
        ].to_string(index=False)
    )

    return summaries, mathematical


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 70)

    print(
        "POST-FE EDA - FEATURE REDUNDANCY ANALYSIS"
    )

    print("=" * 70)

    print("Dataset: TRAIN ONLY")
    print("Original Parquet files: READ ONLY")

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

    summaries, mathematical = (
        analyze_cross_horizon(
            results
        )
    )

    print("\n" + "=" * 70)

    print("FINAL REDUNDANCY ANALYSIS SUMMARY")

    print("=" * 70)

    print(
        f"Horizons: {len(results)}"
    )

    print(
        f"Original features per horizon: "
        f"{EXPECTED_FEATURES}"
    )

    print(
        f"Feature sets per horizon: "
        f"{len(results[0]['feature_sets'])}"
    )

    print(
        f"Total feature sets: "
        f"{len(summaries)}"
    )

    print(
        f"Mathematical relationships checked: "
        f"{len(mathematical)}"
    )

    print(
        f"Verified mathematical relationships: "
        f"{mathematical['verified'].sum()}"
    )

    print(
        f"Unverified mathematical relationships: "
        f"{(~mathematical['verified']).sum()}"
    )

    print(
        "\nOriginal datasets were not modified."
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
        "\nFEATURE REDUNDANCY ANALYSIS "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
