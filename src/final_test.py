"""Score the selected model once on the held-out test blocks.

    python -m src.final_test

Reads results/selection.json (written by src.run_experiments from development
cross-validation only), tunes the selected model by spatial cross-validation on
all development cells, refits it on all development cells, and scores the test
blocks. The script refuses to run a second time unless --force is given, so
the test set cannot be used for model choice by accident.

Outputs: results/test_evaluation.json, results/cell_scores.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from . import splits
from .evaluate import fit_tuned, metrics
from .models import load_cells, scores
from .run_experiments import development_set

N_BOOT = 2000


def bootstrap_interval(y, s, seed):
    """Stratified cell bootstrap. Optimistic: cells within a block are not
    independent, so the true uncertainty is wider than this interval."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = {m: [] for m in ("ap", "roc_auc", "recall_top10")}
    for _ in range(N_BOOT):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        for m, v in metrics(y[idx], s[idx]).items():
            out[m].append(v)
    return {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for m, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    target = C.RESULTS / "test_evaluation.json"
    if target.exists() and not args.force:
        raise SystemExit(f"{target} already exists; the test set is scored once. "
                         "Use --force only to reproduce the committed result.")

    selection = json.loads((C.RESULTS / "selection.json").read_text())
    name = selection["selected"]
    cells = load_cells()
    dev, g_dev, test, g_test = development_set(cells)
    y_dev = dev["label"].to_numpy()
    folds = splits.balanced_group_folds(g_dev, y_dev, C.N_OUTER, C.SEED + 5)
    model, params, inner_ap = fit_tuned(name, C.ALL_FEATURES, dev, y_dev, g_dev, folds)

    y = test["label"].to_numpy()
    s = scores(model, test[C.ALL_FEATURES])
    result = {
        "model": name, "params": params, "development_cv_ap_at_selected_params": inner_ap,
        "test_cells": int(len(test)), "test_positives": int(y.sum()),
        "test_blocks": int(len(set(g_test))),
        "test_blocks_with_positives": int(pd.Series(y).groupby(g_test).sum().gt(0).sum()),
        "baseline_ap": float(y.mean()), "baseline_recall_top10": C.TOP_FRACTION,
        "metrics": metrics(y, s),
        "bootstrap_95_cell_level": bootstrap_interval(y, s, C.SEED + 6),
    }
    known = ~((test["label"] == 1) & (test["label_known_lode"] == 0)).to_numpy()
    result["metrics_known_lode_only"] = metrics(test["label_known_lode"].to_numpy()[known], s[known])
    target.write_text(json.dumps(result, indent=2, default=str))

    # Score table for the map: development cells get out-of-fold scores from
    # the same model family (mean rank across repeats), test cells get the
    # scores of the final model.
    oof = pd.read_csv(C.RESULTS / "oof_scores.csv")
    oof = oof[oof["model"] == name].copy()
    oof["pct"] = oof.groupby(["repeat", "fold"])["score"].rank(pct=True)
    dev_pct = oof.groupby("cell_id")["pct"].mean()
    out = pd.concat([
        pd.DataFrame({"set": "development", "score_percentile": dev_pct}),
        pd.DataFrame({"set": "test", "score_percentile": pd.Series(s, index=test.index).rank(pct=True)}),
    ])
    out = out.join(cells[["x_center", "y_center", "label", "label_known_lode"]])
    out.to_csv(C.RESULTS / "cell_scores.csv", float_format="%.5g")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
