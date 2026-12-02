"""Classification metrics from the course, computed from saved scores.

    python -m src.course_metrics

The main comparison ranks cells, so its primary metric is average precision.
The course evaluates classifiers with a confusion matrix, accuracy against the
majority-class rate, precision, recall, F1 and ROC AUC, and evaluates a
ranking with precision@k. Those need a yes/no decision for each cell. Here the
decision is "the cell is in the top k% of scores in its fold", which works for
every model, including the two mixture models whose scores are not
probabilities.

The script refits nothing. It reads the out-of-fold scores written by
src.run_experiments and the test-cell scores written by src.final_test, so the
held-out blocks are not scored a second time.

Outputs (results/):
    course_metrics_folds.csv   one row per model x repeat x outer fold
    course_metrics_cv.csv      mean +/- SD over the 25 outer folds
    cutoff_sweep_cv.csv        precision / recall / F1 at the top 5, 10, 20 %
    course_metrics_paired.csv  F1 and precision against the selected model
                               (default: logreg), with corrected 95 % intervals
    course_metrics_test.json   confusion matrix and metrics on the test blocks
    kmeans_diagnostics.csv     inertia and silhouette for k = 2 ... 12
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import config as C
from .evaluate import paired_difference
from .models import load_cells
from .run_experiments import development_set

CUTOFFS = (0.05, 0.10, 0.20)


def top_k_confusion(y, s, fraction: float = C.TOP_FRACTION) -> dict:
    """Confusion counts when the top `fraction` of cells is called positive.

    Ties at the cut-off are shared in proportion, as in evaluate.recall_at_top,
    so a constant score gets the expected counts and not a row-order artefact.
    Counts can therefore be fractional for tied scores.
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    n, pos = len(y), float(y.sum())
    k = int(np.ceil(fraction * n))
    df = pd.DataFrame({"y": y, "s": s}).groupby("s")["y"].agg(["sum", "size"])
    df = df.sort_index(ascending=False)
    before = df["size"].cumsum() - df["size"]
    slots = (k - before).clip(lower=0).clip(upper=df["size"])
    tp = float((df["sum"] * slots / df["size"]).sum())
    fp = k - tp
    fn = pos - tp
    tn = n - k - fn
    return {"k": k, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def from_confusion(c: dict, n_pos: float, n: int) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / n,
            "majority_accuracy": 1.0 - n_pos / n,
            "specificity": tn / (tn + fp) if tn + fp else 0.0}


def fold_metrics(oof: pd.DataFrame, fraction: float) -> pd.DataFrame:
    rows = []
    for (model, rep, fold), g in oof.groupby(["model", "repeat", "fold"], sort=False):
        c = top_k_confusion(g["y"], g["score"], fraction)
        m = from_confusion(c, g["y"].sum(), len(g))
        rows.append({"model": model, "repeat": rep, "fold": fold, "cutoff": fraction,
                     "n_test": len(g), "n_test_pos": int(g["y"].sum()), **c, **m})
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame, cv_folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD per model, with AP and ROC AUC from the main run."""
    key = ["model", "repeat", "fold"]
    both = folds.merge(cv_folds[key + ["ap", "roc_auc"]], on=key, how="left")
    cols = ["ap", "roc_auc", "precision", "recall", "f1", "accuracy",
            "majority_accuracy", "specificity", "tp", "fp", "fn"]
    g = both.groupby("model", sort=False)
    out = pd.DataFrame({"folds": g["ap"].count()})
    for m in cols:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std(ddof=1)
    return out.sort_values("ap_mean", ascending=False)


def test_metrics() -> dict:
    """Confusion matrix of the selected model on the held-out blocks."""
    scores = pd.read_csv(C.RESULTS / "cell_scores.csv", index_col=0)
    test = scores[scores["set"] == "test"]
    y, s = test["label"].to_numpy(), test["score_percentile"].to_numpy()
    out = {"cells": int(len(y)), "positives": int(y.sum()), "by_cutoff": {}}
    for f in CUTOFFS:
        c = top_k_confusion(y, s, f)
        out["by_cutoff"][f"top_{int(f * 100)}pct"] = {**c, **from_confusion(c, y.sum(), len(y))}
    return out


def kmeans_diagnostics(dev: pd.DataFrame) -> pd.DataFrame:
    """Elbow and silhouette on development cells, same encoded inputs as the model.

    Descriptive only: no labels are used, and the k used by the model is
    still chosen inside the inner cross-validation loop.
    """
    from .models import preprocessor
    X = preprocessor(C.ALL_FEATURES).fit_transform(dev[C.ALL_FEATURES])
    rows = []
    for k in range(2, 13):
        km = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_, random_state=C.SEED)})
    return pd.DataFrame(rows)


def main() -> None:
    oof = pd.read_csv(C.RESULTS / "oof_scores.csv")
    cv_folds = pd.read_csv(C.RESULTS / "cv_folds.csv")

    folds = pd.concat([fold_metrics(oof, f) for f in CUTOFFS], ignore_index=True)
    folds.to_csv(C.RESULTS / "course_metrics_folds.csv", index=False, float_format="%.6g")

    main_cut = folds[np.isclose(folds["cutoff"], C.TOP_FRACTION)]
    summary = summarise(main_cut, cv_folds)
    summary.to_csv(C.RESULTS / "course_metrics_cv.csv", float_format="%.6f")

    selection_path = C.RESULTS / "selection.json"
    reference = (json.loads(selection_path.read_text())["selected"]
                 if selection_path.exists() else "logreg")
    paired = pd.DataFrame([{**paired_difference(main_cut, m, reference, metric), "metric": metric}
                           for metric in ("f1", "precision")
                           for m in summary.index if m != reference])
    paired.to_csv(C.RESULTS / "course_metrics_paired.csv", index=False, float_format="%.6f")

    sweep = (folds.groupby(["model", "cutoff"], sort=False)[["precision", "recall", "f1"]]
             .agg(["mean", "std"]))
    sweep.columns = [f"{a}_{b}" for a, b in sweep.columns]
    sweep.to_csv(C.RESULTS / "cutoff_sweep_cv.csv", float_format="%.6f")

    (C.RESULTS / "course_metrics_test.json").write_text(json.dumps(test_metrics(), indent=2))

    dev, _, _, _ = development_set(load_cells())
    kmeans_diagnostics(dev).to_csv(C.RESULTS / "kmeans_diagnostics.csv", index=False,
                                   float_format="%.4f")

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    print(sweep.round(3).to_string())
    print(json.dumps(test_metrics(), indent=2))


if __name__ == "__main__":
    main()
