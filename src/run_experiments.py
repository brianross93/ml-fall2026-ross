"""Main model comparison: every applied technique under one protocol.

    python -m src.run_experiments

Uses development cells only. The held-out test blocks are never read here;
they are scored once, by src/final_test.py, after the model is selected.

Outputs (results/):
    split_summary.json       sizes and positives of every split
    cv_folds.csv             one row per model x repeat x outer fold
    model_comparison.csv     mean +/- SD per model (the report's main table)
    paired_differences.csv   each model against the best, with corrected 95 % CI
    oof_scores.csv           out-of-fold scores for development cells
    selection.json           the selected model and the rule that selected it
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import config as C
from . import splits
from .evaluate import nested_cv, paired_difference, summarise
from .models import SIMPLICITY_ORDER, catalogue, load_cells


def development_set(cells: pd.DataFrame, mask_col: str = "in_study", label: str = "label"):
    """Return (dev cells, dev groups, test cells, test groups) for a cell subset."""
    groups, test_groups = splits.development_test_split(cells)
    sub = cells[cells[mask_col]]
    g = groups.loc[sub.index]
    is_test = g.isin(test_groups)
    return sub[~is_test], g[~is_test].to_numpy(), sub[is_test], g[is_test].to_numpy()


def split_summary(dev, g_dev, test, g_test) -> dict:
    y = dev["label"].to_numpy()
    per_fold = []
    for r in range(C.N_REPEATS):
        f = splits.outer_folds(g_dev, y, r)
        per_fold += [{"repeat": r, "fold": k, "cells": int((f == k).sum()),
                      "positives": int(y[f == k].sum()),
                      "known_lode_positives": int(dev["label_known_lode"].to_numpy()[f == k].sum())}
                     for k in range(C.N_OUTER)]
    pf = pd.DataFrame(per_fold)
    return {
        "block_km": C.BLOCK_M / 1000,
        "development": {"cells": len(dev), "positives": int(y.sum()),
                        "known_lode_positives": int(dev["label_known_lode"].sum()),
                        "blocks": int(len(set(g_dev))),
                        "blocks_with_positives": int(pd.Series(y).groupby(g_dev).sum().gt(0).sum()),
                        "prevalence": round(float(y.mean()), 4)},
        "test": {"cells": len(test), "positives": int(test["label"].sum()),
                 "known_lode_positives": int(test["label_known_lode"].sum()),
                 "blocks": int(len(set(g_test))),
                 "blocks_with_positives": int(test["label"].groupby(g_test).sum().gt(0).sum()),
                 "prevalence": round(float(test["label"].mean()), 4)},
        "outer_fold_positives": {"min": int(pf["positives"].min()),
                                 "median": float(pf["positives"].median()),
                                 "max": int(pf["positives"].max())},
        "outer_fold_cells": {"min": int(pf["cells"].min()), "max": int(pf["cells"].max())},
        "outer_folds": per_fold,
    }


def select_model(rows: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Pre-specified rule, applied to development-set cross-validation only.

    1. Rank models by mean outer-fold average precision.
    2. Any model whose paired difference from the leader has a corrected 95 %
       interval that includes zero counts as tied with the leader.
    3. Among the tied models, take the simplest (models.SIMPLICITY_ORDER).
    """
    ranked = summary.drop(index="baseline").sort_values("ap_mean", ascending=False)
    leader = ranked.index[0]
    tied = [leader]
    for m in ranked.index[1:]:
        d = paired_difference(rows, leader, m)
        if d["ci_low"] <= 0.0:
            tied.append(m)
    chosen = next(m for m in SIMPLICITY_ORDER if m in tied)
    vs_base = paired_difference(rows, chosen, "baseline")
    return {"leader_by_mean_ap": leader, "tied_with_leader": tied, "selected": chosen,
            "selected_vs_baseline": vs_base,
            "beats_baseline_at_95": bool(vs_base["ci_low"] > 0.0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()

    C.RESULTS.mkdir(exist_ok=True)
    cells = load_cells()
    dev, g_dev, test, g_test = development_set(cells)
    (C.RESULTS / "split_summary.json").write_text(
        json.dumps(split_summary(dev, g_dev, test, g_test), indent=2))

    spec = catalogue(C.ALL_FEATURES)
    names = list(spec)
    t0 = time.time()
    rows, oof = nested_cv(dev, g_dev, C.ALL_FEATURES, names, n_jobs=args.n_jobs)
    print(f"nested CV finished in {time.time() - t0:.0f} s")

    rows.to_csv(C.RESULTS / "cv_folds.csv", index=False, float_format="%.6g")
    oof.to_csv(C.RESULTS / "oof_scores.csv", index=False, float_format="%.6g")

    summary = summarise(rows)
    summary.insert(0, "label", [spec[m][0] for m in summary.index])
    summary.insert(1, "grid_size", [len(spec[m][2]) for m in summary.index])
    summary = summary.sort_values("ap_mean", ascending=False)
    summary.to_csv(C.RESULTS / "model_comparison.csv", float_format="%.4f")

    selection = select_model(rows, summary)
    best = selection["leader_by_mean_ap"]
    diffs = pd.DataFrame([paired_difference(rows, best, m)
                          for m in summary.index if m != best])
    diffs.to_csv(C.RESULTS / "paired_differences.csv", index=False, float_format="%.4f")
    (C.RESULTS / "selection.json").write_text(json.dumps(selection, indent=2))

    print(summary.round(3).to_string())
    print(diffs.round(3).to_string())
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
