"""
run_imbalance_experiments.py - A4 (imbalance), A5 (own models) and A6 (evaluation)

Reads Deniz's ready-made files  data/processed/model_ready/horizon_<H>d/{train,validation,test}.parquet
Run it from the PROJECT ROOT. sampling.py must be in the same folder as this script.

TWO EXPERIMENT GROUPS
  sampling : ONE fixed model (default: Random Forest) with each imbalance method, so the only
             thing that changes is the method (controlled experiment, A4):
             none | class_weight | ros | rus | smote | borderline_smote | adasyn
  models   : the A5 models, each with its own natural imbalance handling:
             rf (class_weight) | et (class_weight) | brf (Balanced Random Forest)
             | easy (EasyEnsemble) | lr (class-weighted Logistic Regression)

EVALUATION (A6)
  - Threshold is chosen on VALIDATION only (maximising F2 by default) and then applied to test.
  - Metrics: PR-AUC, Recall, Precision, F1, F2, confusion matrix (TN FP FN TP), false alarms (= FP)
  - Compare / pick models with the VALIDATION columns. Test columns are for the final report only.

OUTPUT (default folder outputs/A_results/)
  results.csv                         one row per horizon x experiment (re-runs skip finished rows)
  predictions/h<H>__<experiment>.parquet   cell_id, date, split, y_true, proba

EXAMPLES
  python run_imbalance_experiments.py --horizons 7 --train-frac 0.1 --n-estimators 50   # quick trial
  python run_imbalance_experiments.py --horizons 7                                      # real run
  python run_imbalance_experiments.py --horizons 1 3 7 14 30 --groups models
  python run_imbalance_experiments.py --horizons 7 --groups sampling --sampling-model lr

Install: pip install pandas pyarrow scikit-learn imbalanced-learn
"""

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sampling as smp  # noqa: E402

TARGET = "fire_detected"
METADATA_COLUMNS = ["cell_id", "date", "latitude", "longitude", "province", "block_id"]
SAMPLING_METHODS = ["none", "class_weight", "ros", "rus", "smote", "borderline_smote", "adasyn"]
A5_MODELS = ["rf", "et", "brf", "easy", "lr"]
DISTANCE_BASED = smp.DISTANCE_BASED


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_horizon(data_dir: str, horizon: int, train_frac: float):
    folder = Path(data_dir) / f"horizon_{horizon}d"
    frames = {}
    for split in ("train", "validation", "test"):
        path = folder / f"{split}.parquet"
        if not path.exists():
            sys.exit(f"File not found: {path}\nRun this script from the project root.")
        frames[split] = pd.read_parquet(path)

    if train_frac < 1.0:  # speed-up for trials only; validation / test are never subsampled
        frames["train"] = frames["train"].sample(frac=train_frac, random_state=smp.RANDOM_STATE)
        frames["train"] = frames["train"].reset_index(drop=True)
        print(f"  [trial mode] using {train_frac:.0%} of the train rows")

    features = [c for c in frames["train"].columns if c not in METADATA_COLUMNS + [TARGET]]
    if len(features) != 180:
        print(f"  WARNING: expected 180 features, found {len(features)}")

    data = {}
    for split, df in frames.items():
        X = df[features].astype("float32")
        if not np.isfinite(X.to_numpy()).all():
            sys.exit(f"NaN/inf found in {split} features; imputation needed first.")
        data[split] = (X, df[TARGET].to_numpy(), df[["cell_id", "date"]].reset_index(drop=True))
    return data, features


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def make_model(kind: str, n_estimators: int, class_weight: bool):
    rs = smp.RANDOM_STATE
    cw = "balanced_subsample" if class_weight else None
    tree_args = dict(
        n_estimators=n_estimators, max_depth=20, min_samples_leaf=10, max_features="sqrt",
        n_jobs=-1, random_state=rs,
    )
    if kind == "rf":
        return RandomForestClassifier(bootstrap=True, max_samples=0.3, class_weight=cw, **tree_args)
    if kind == "et":
        return ExtraTreesClassifier(bootstrap=True, max_samples=0.3, class_weight=cw, **tree_args)
    if kind == "brf":
        return BalancedRandomForestClassifier(
            n_estimators=n_estimators, max_depth=20, min_samples_leaf=5, max_features="sqrt",
            sampling_strategy="all", replacement=True, bootstrap=False, n_jobs=-1, random_state=rs,
        )
    if kind == "easy":
        return EasyEnsembleClassifier(n_estimators=10, n_jobs=-1, random_state=rs)
    if kind == "lr":
        return LogisticRegression(
            C=1.0, class_weight="balanced" if class_weight else None, max_iter=500
        )
    raise ValueError(kind)


def build_experiments(args):
    exps = []
    if "sampling" in args.groups:
        for method in SAMPLING_METHODS:
            exps.append({"group": "sampling", "model": args.sampling_model, "method": method})
    if "models" in args.groups:
        already = {(e["model"], e["method"]) for e in exps}
        for kind in A5_MODELS:
            method = {"rf": "class_weight", "et": "class_weight", "lr": "class_weight"}.get(kind, "built_in")
            if (kind, method) in already:  # identical to a sampling-group experiment, do not train twice
                continue
            exps.append({"group": "models", "model": kind, "method": method})
    for e in exps:
        e["name"] = f"{e['group']}__{e['model']}__{e['method']}"
    return exps


def make_estimator(exp, args):
    class_weight = exp["method"] == "class_weight"
    resampler = exp["method"] if exp["method"] in smp.METHODS else "none"
    scale = True if exp["model"] == "lr" else None  # LR needs scaling; SMOTE-types scale by default
    model = make_model(exp["model"], args.n_estimators, class_weight)
    return smp.make_pipeline(model, method=resampler, scale=scale, ratio=args.ratio)


# --------------------------------------------------------------------------
# Evaluation (A6)
# --------------------------------------------------------------------------
def f_beta(precision, recall, beta):
    b2 = beta * beta
    return (1 + b2) * precision * recall / np.maximum(b2 * precision + recall, 1e-12)


def pick_threshold(y_val, p_val, metric: str) -> float:
    """Threshold that maximises F1 or F2 on the VALIDATION set."""
    beta = 2.0 if metric == "f2" else 1.0
    precision, recall, thresholds = precision_recall_curve(y_val, p_val)
    scores = f_beta(precision[:-1], recall[:-1], beta)
    return float(thresholds[int(np.argmax(scores))])


def evaluate(y, p, threshold: float, prefix: str) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        f"{prefix}_pr_auc": average_precision_score(y, p),
        f"{prefix}_roc_auc": roc_auc_score(y, p),
        f"{prefix}_recall": recall,
        f"{prefix}_precision": precision,
        f"{prefix}_f1": float(f_beta(precision, recall, 1.0)),
        f"{prefix}_f2": float(f_beta(precision, recall, 2.0)),
        f"{prefix}_tn": int(tn),
        f"{prefix}_fp": int(fp),
        f"{prefix}_fn": int(fn),
        f"{prefix}_tp": int(tp),
        f"{prefix}_false_alarms": int(fp),
        f"{prefix}_positive_rate": float(np.mean(y)),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="A4/A5/A6 imbalance and model experiments")
    ap.add_argument("--horizons", type=int, nargs="+", default=[7], choices=[1, 3, 7, 14, 30])
    ap.add_argument("--groups", nargs="+", default=["sampling", "models"], choices=["sampling", "models"])
    ap.add_argument("--sampling-model", default="rf", choices=["rf", "et", "lr"])
    ap.add_argument("--data-dir", default="data/processed/model_ready")
    ap.add_argument("--out-dir", default="outputs/A_results")
    ap.add_argument("--threshold-metric", default="f2", choices=["f1", "f2"])
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--ratio", type=float, default=None, help="sampling ratio (default: sampling.SAMPLING_RATIO)")
    ap.add_argument("--train-frac", type=float, default=1.0, help="ONLY for quick trials")
    ap.add_argument("--no-preds", action="store_true", help="do not save predictions")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.csv"
    done = set()
    if results_path.exists():
        old = pd.read_csv(results_path)
        done = set(zip(old["horizon"], old["experiment"]))

    ratio = smp.SAMPLING_RATIO if args.ratio is None else args.ratio
    experiments = build_experiments(args)
    print(f"RANDOM_STATE={smp.RANDOM_STATE}  SAMPLING_RATIO={ratio}  threshold on validation by {args.threshold_metric.upper()}")

    for horizon in args.horizons:
        print(f"\n===== Horizon {horizon} days =====")
        data, features = load_horizon(args.data_dir, horizon, args.train_frac)
        X_tr, y_tr, _ = data["train"]
        X_va, y_va, meta_va = data["validation"]
        X_te, y_te, meta_te = data["test"]
        pos_ratio = y_tr.sum() / (len(y_tr) - y_tr.sum())
        print(f"  train {X_tr.shape}, positives {y_tr.mean():.2%}, minority/majority = {pos_ratio:.3f}, {len(features)} features")
        if ratio <= pos_ratio:
            print(f"  WARNING: ratio {ratio} <= current train ratio {pos_ratio:.3f}: ros/rus/smote/... will change nothing")

        for exp in experiments:
            if (horizon, exp["name"]) in done:
                print(f"  - {exp['name']}: already done, skipped")
                continue
            print(f"  - {exp['name']} ...", end=" ", flush=True)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe = make_estimator(exp, args)
                t0 = time.time()
                pipe.fit(X_tr, y_tr)
                fit_seconds = time.time() - t0
                p_va = pipe.predict_proba(X_va)[:, 1]
                p_te = pipe.predict_proba(X_te)[:, 1]

            thr = pick_threshold(y_va, p_va, args.threshold_metric)
            row = {
                "horizon": horizon, "experiment": exp["name"], "group": exp["group"],
                "model": exp["model"], "imbalance_method": exp["method"],
                "sampling_ratio": ratio, "random_state": smp.RANDOM_STATE,
                "threshold": thr, "threshold_metric": args.threshold_metric,
                "train_rows": len(y_tr), "fit_seconds": round(fit_seconds, 1),
            }
            row.update(evaluate(y_va, p_va, thr, "val"))
            row.update(evaluate(y_te, p_te, thr, "test"))

            pd.DataFrame([row]).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)
            if not args.no_preds:
                preds = pd.concat(
                    [
                        meta_va.assign(split="validation", y_true=y_va, proba=p_va),
                        meta_te.assign(split="test", y_true=y_te, proba=p_te),
                    ],
                    ignore_index=True,
                )
                preds.to_parquet(out_dir / "predictions" / f"h{horizon}__{exp['name']}.parquet",
                                 compression="zstd", index=False)

            print(f"{fit_seconds:.0f}s | val PR-AUC {row['val_pr_auc']:.3f} F2 {row['val_f2']:.3f} "
                  f"| test PR-AUC {row['test_pr_auc']:.3f} recall {row['test_recall']:.3f} "
                  f"precision {row['test_precision']:.3f} false alarms {row['test_false_alarms']}")
            del pipe, p_va, p_te
            gc.collect()

    if results_path.exists():
        res = pd.read_csv(results_path)
        cols = ["horizon", "experiment", "val_pr_auc", "val_f2", "val_recall", "val_precision", "val_false_alarms"]
        print("\n=== Summary, sorted by VALIDATION PR-AUC (use this for model choice) ===")
        print(res.sort_values(["horizon", "val_pr_auc"], ascending=[True, False])[cols].to_string(index=False))
        print(f"\nFull table: {results_path}")


if __name__ == "__main__":
    main()
