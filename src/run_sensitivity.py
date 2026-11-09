"""Sensitivity experiments that answer the Milestone 1 feedback.

    python -m src.run_sensitivity [--models logreg rf] [--repeats 3]

All runs use development cells and the same nested spatial protocol as the
main comparison. The held-out test blocks are never read.

A. feature groups      geology only / + geochemistry / + geophysics / all,
                       and a coverage-only model (sampling flags and counts)
B. deposit type        evaluate against known-lode cells only; train and
                       evaluate on known-lode cells only
C. unlabeled gold      hide 25 % or 50 % of training positives (relabel as
                       background) and evaluate against the intact labels
D. background choice   drop training background cells that touch a positive
E. airborne footprint  geology-only model on every geology-covered cell,
                       including cells the airborne survey did not reach

Output: results/sensitivity_folds.csv and results/sensitivity.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config as C
from .evaluate import nested_cv
from .models import catalogue, load_cells
from .run_experiments import development_set


# ----------------------------------------------------------------- hooks ----
def eval_known_lode(test):
    """Score against known-lode cells; unknown-type positives are set aside."""
    keep = ~((test["label"] == 1) & (test["label_known_lode"] == 0))
    test = test[keep]
    return test, test["label_known_lode"].to_numpy()


def train_known_lode(train, y, g, rng):
    keep = (~((train["label"] == 1) & (train["label_known_lode"] == 0))).to_numpy()
    train = train[keep]
    return train, train["label_known_lode"].to_numpy(), g[keep]


def hide_positives(fraction):
    def hook(train, y, g, rng):
        y = y.copy()
        pos = np.flatnonzero(y == 1)
        hidden = rng.choice(pos, size=int(round(fraction * len(pos))), replace=False)
        y[hidden] = 0
        return train, y, g
    return hook


def buffer_negatives(train, y, g, rng):
    """Remove background cells in the 8-neighbourhood of a training positive."""
    pos = set(zip(train["col"].to_numpy()[y == 1], train["row"].to_numpy()[y == 1]))
    near = np.array([any((c + dc, r + dr) in pos for dc in (-1, 0, 1) for dr in (-1, 0, 1))
                     for c, r in zip(train["col"], train["row"])])
    keep = (y == 1) | ~near
    return train[keep], y[keep], g[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logreg", "rf"])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    cells = load_cells()
    cells["in_geology_area"] = cells["covered_geology"] & ~cells["placer_only"]
    dev, g_dev, _, _ = development_set(cells)
    wide, g_wide, _, _ = development_set(cells, mask_col="in_geology_area")

    G = C.FEATURE_GROUPS
    coverage = C.GEOCHEM_FLAGS + ["chem_n_samples"]
    runs = [
        ("A", "all inputs", dev, g_dev, C.ALL_FEATURES, None, None),
        ("A", "geology only", dev, g_dev, G["geology"], None, None),
        ("A", "geology + geochemistry", dev, g_dev, G["geology"] + G["geochemistry"], None, None),
        ("A", "geology + geophysics", dev, g_dev, G["geology"] + G["geophysics"], None, None),
        ("A", "coverage only (sampling flags, sample count)", dev, g_dev, coverage, None, None),
        ("B", "scored on known-lode cells only", dev, g_dev, C.ALL_FEATURES, None, eval_known_lode),
        ("B", "trained and scored on known-lode cells only", dev, g_dev, C.ALL_FEATURES,
         train_known_lode, eval_known_lode),
        ("C", "25 % of training positives hidden", dev, g_dev, C.ALL_FEATURES,
         hide_positives(0.25), None),
        ("C", "50 % of training positives hidden", dev, g_dev, C.ALL_FEATURES,
         hide_positives(0.50), None),
        ("D", "background cells touching a positive removed", dev, g_dev, C.ALL_FEATURES,
         buffer_negatives, None),
        ("E", "geology only, all geology-covered cells", wide, g_wide, G["geology"], None, None),
    ]

    folds, table = [], []
    for part, name, data, groups, feats, train_hook, eval_hook in runs:
        labels = {m: catalogue(feats)[m][0] for m in args.models}
        rows, _ = nested_cv(data, groups, feats, args.models, train_hook=train_hook,
                            eval_hook=eval_hook, repeats=args.repeats)
        rows.insert(0, "experiment", name)
        rows.insert(0, "part", part)
        folds.append(rows)
        for m, grp in rows.groupby("model", sort=False):
            table.append({
                "part": part, "experiment": name, "model": m, "label": labels[m],
                "dev_cells": len(data), "folds": int(grp["ap"].count()),
                "train_pos_mean": round(grp["n_train_pos"].mean(), 1),
                "test_pos_mean": round(grp["n_test_pos"].mean(), 1),
                "baseline_ap": grp["test_prevalence"].mean(),
                "ap_mean": grp["ap"].mean(), "ap_sd": grp["ap"].std(ddof=1),
                "roc_auc_mean": grp["roc_auc"].mean(), "roc_auc_sd": grp["roc_auc"].std(ddof=1),
                "recall_top10_mean": grp["recall_top10"].mean(),
                "recall_top10_sd": grp["recall_top10"].std(ddof=1)})
        print(pd.DataFrame(table).tail(len(args.models))[
            ["experiment", "model", "ap_mean", "ap_sd", "roc_auc_mean"]].round(3).to_string(),
            flush=True)

    pd.concat(folds).to_csv(C.RESULTS / "sensitivity_folds.csv", index=False, float_format="%.6g")
    pd.DataFrame(table).to_csv(C.RESULTS / "sensitivity.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
