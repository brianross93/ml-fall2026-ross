"""Metrics and the nested spatial cross-validation used for every model.

Protocol (identical for all models):

* outer loop  - N_REPEATS x N_OUTER spatial-block folds; each outer test fold
                is scored once by a model that never saw its blocks;
* inner loop  - N_INNER spatial-block folds inside the outer training part,
                used only to choose hyperparameters by average precision;
* refit       - the chosen configuration is refitted on the whole outer
                training part and scored on the outer test fold.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from . import splits
from .models import catalogue, scores

os.environ.setdefault("OMP_NUM_THREADS", "1")


def recall_at_top(y, s, fraction: float = C.TOP_FRACTION) -> float:
    """Share of positives ranked in the top `fraction` of cells.

    Ties at the cut-off are split in proportion, so a constant score earns
    exactly `fraction` instead of depending on row order.
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    k = int(np.ceil(fraction * len(y)))
    df = pd.DataFrame({"y": y, "s": s}).groupby("s")["y"].agg(["sum", "size"])
    df = df.sort_index(ascending=False)
    before = df["size"].cumsum() - df["size"]
    slots = (k - before).clip(lower=0).clip(upper=df["size"])
    return float((df["sum"] * slots / df["size"]).sum() / y.sum())


def metrics(y, s) -> dict:
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        return {"ap": np.nan, "roc_auc": np.nan, "recall_top10": np.nan}
    return {"ap": float(average_precision_score(y, s)),
            "roc_auc": float(roc_auc_score(y, s)),
            "recall_top10": recall_at_top(y, s)}


def tune(factory, grid, X, y, groups, fold_ids):
    """Pick the grid entry with the best mean inner-fold average precision."""
    if len(grid) == 1:
        return grid[0], np.nan
    best, best_ap = None, -np.inf
    for params in grid:
        aps = []
        for f in np.unique(fold_ids):
            tr, va = fold_ids != f, fold_ids == f
            if y[va].sum() == 0 or y[tr].sum() < 2:
                continue
            model = factory().set_params(**params).fit(X[tr], y[tr])
            aps.append(average_precision_score(y[va], scores(model, X[va])))
        ap = float(np.mean(aps)) if aps else -np.inf
        if ap > best_ap + 1e-12:
            best, best_ap = params, ap
    return best, best_ap


def fit_tuned(name, features, train: pd.DataFrame, y, groups, fold_ids, seed=C.SEED):
    """Tune on `fold_ids`, refit on all of `train`. Returns (model, params, inner AP)."""
    _, factory, grid = catalogue(features, seed)[name]
    X = train[features]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        params, inner_ap = tune(factory, grid, X, np.asarray(y), groups, fold_ids)
        model = factory().set_params(**params).fit(X, np.asarray(y))
    return model, params, inner_ap


def _one_fold(name, features, dev, groups, y_train_col, repeat, outer, fold,
              train_hook, eval_hook, seed):
    te = fold == outer
    train = dev[~te]
    y_tr = train[y_train_col].to_numpy()
    g_tr = groups[~te]
    if train_hook is not None:
        rng = np.random.default_rng(seed + 7919 * (repeat * C.N_OUTER + outer + 1))
        train, y_tr, g_tr = train_hook(train, y_tr, g_tr, rng)
    inner = splits.inner_folds(g_tr, y_tr, repeat, outer)
    model, params, inner_ap = fit_tuned(name, features, train, y_tr, g_tr, inner, seed)
    test = dev[te]
    y_te = test[y_train_col].to_numpy()
    if eval_hook is not None:
        test, y_te = eval_hook(test)
    s = scores(model, test[features])
    row = {"model": name, "repeat": repeat, "fold": outer, "n_train": len(train),
           "n_train_pos": int(y_tr.sum()), "n_test": len(test),
           "n_test_pos": int(y_te.sum()), "test_prevalence": float(y_te.mean()),
           "inner_ap": inner_ap, "params": json.dumps(params, sort_keys=True, default=str)}
    row.update(metrics(y_te, s))
    oof = pd.DataFrame({"cell_id": test.index, "model": name, "repeat": repeat,
                        "fold": outer, "score": s, "y": y_te})
    return row, oof


def nested_cv(dev: pd.DataFrame, groups, features, model_names, label: str = "label",
              train_hook=None, eval_hook=None, seed: int = C.SEED, n_jobs: int = 2,
              repeats: int = C.N_REPEATS):
    """Run the full protocol. Returns (per-fold table, out-of-fold scores)."""
    groups = np.asarray(groups)
    y = dev[label].to_numpy()
    tasks = []
    for r in range(repeats):
        fold = splits.outer_folds(groups, y, r)
        for o in range(C.N_OUTER):
            for name in model_names:
                tasks.append(delayed(_one_fold)(name, features, dev, groups, label, r, o,
                                                fold, train_hook, eval_hook, seed))
    out = Parallel(n_jobs=n_jobs)(tasks)
    rows = pd.DataFrame([r for r, _ in out])
    oof = pd.concat([o for _, o in out], ignore_index=True)
    return rows, oof


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over outer folds, one line per model."""
    g = rows.groupby("model", sort=False)
    out = pd.DataFrame({"folds": g["ap"].count()})
    for m in ("ap", "roc_auc", "recall_top10"):
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std(ddof=1)
    # spread of the repeat-level means: variability from the choice of split
    rep = rows.groupby(["model", "repeat"], sort=False)["ap"].mean()
    out["ap_sd_between_repeats"] = rep.groupby("model", sort=False).std(ddof=1)
    return out


def paired_difference(rows: pd.DataFrame, a: str, b: str, metric: str = "ap") -> dict:
    """Mean paired difference a - b over outer folds with a corrected 95 % CI.

    Folds from repeated cross-validation overlap, so the naive standard error
    is too small. The Nadeau-Bengio correction inflates the variance by
    (1/J + n_test/n_train) with J folds in total.
    """
    from scipy import stats
    key = ["repeat", "fold"]
    A = rows[rows["model"] == a].set_index(key)[metric]
    B = rows[rows["model"] == b].set_index(key)[metric]
    d = (A - B).dropna()
    J = len(d)
    ratio = 1.0 / (C.N_OUTER - 1)
    se = np.sqrt((1.0 / J + ratio) * d.var(ddof=1))
    t = stats.t.ppf(0.975, J - 1)
    return {"a": a, "b": b, "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
            "ci_low": float(d.mean() - t * se), "ci_high": float(d.mean() + t * se),
            "folds_a_better": int((d > 0).sum()), "folds": int(J)}
