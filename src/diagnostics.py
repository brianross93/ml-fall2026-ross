"""Development-only diagnostics; never consume held-out scores or fit test cells.

    python -m src.diagnostics [--n-jobs 2]

Requires the saved main CV and course-metric tables. Spatial runs reuse the
Milestone 2 nested evaluator, with three repeats instead of five. The random
split is a deliberately non-spatial comparison, not a selection protocol.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

from . import config as C
from . import splits
from .evaluate import fit_tuned, metrics, nested_cv, summarise
from .models import catalogue, load_cells, preprocessor, scores
from .run_experiments import development_set

SPLIT_MODELS = ["logreg", "logreg_pca", "nb", "svm_linear", "svm_rbf", "mlp",
                "gboost", "rf", "knn", "baseline"]
LEARNING_MODELS = ["logreg", "logreg_pca", "nb", "svm_linear", "svm_rbf", "mlp",
                   "gboost", "rf"]
REPEATS = 3


def pca_diagnostics(dev: pd.DataFrame) -> pd.DataFrame:
    """Write label-free explained variance on the supplied development cells.

    Descriptive only: model component counts are still selected inside inner CV.
    The caller must supply the fixed development partition, as for k-means.
    """
    X = preprocessor(C.ALL_FEATURES).fit_transform(dev[C.ALL_FEATURES])
    pca = PCA(random_state=C.SEED).fit(X)
    ratios = pca.explained_variance_ratio_
    table = pd.DataFrame({"component": np.arange(1, len(ratios) + 1),
                          "explained_variance_ratio": ratios,
                          "cumulative_variance_ratio": np.cumsum(ratios)})
    table.to_csv(C.RESULTS / "pca_diagnostics.csv", index=False)
    return table


def hyperparam_summary(folds: pd.DataFrame) -> pd.DataFrame:
    """Canonicalise JSON so parameter key order cannot create extra configs."""
    rows = []
    for name, grp in folds.groupby("model", sort=True):
        configs = grp["params"].map(lambda p: json.dumps(json.loads(p), sort_keys=True))
        counts = configs.value_counts()
        top = sorted(counts[counts == counts.max()].index)[0]
        inner, outer = grp["inner_ap"].mean(), grp["ap"].mean()
        rows.append({"model": name, "n_folds": len(grp), "n_unique_configs": len(counts),
                     "top_config": top, "top_config_count": int(counts[top]),
                     "mean_inner_ap": inner, "mean_outer_ap": outer,
                     "inner_minus_outer_ap": inner - outer})
    return pd.DataFrame(rows)


def metric_robustness(comparison, course, sweep) -> pd.DataFrame:
    """Keep metric values alongside descending ranks (average rank for ties)."""
    out = comparison[["ap_mean", "roc_auc_mean"]].copy()
    for metric in ("f1", "recall", "precision"):
        out[f"{metric}_top10"] = course[f"{metric}_mean"]
    for cutoff in (5, 20):
        part = sweep[np.isclose(sweep["cutoff"], cutoff / 100)].set_index("model")
        out[f"f1_top{cutoff}"] = part["f1_mean"]
    for col in list(out.columns):
        out[f"{col}_rank"] = out[col].rank(ascending=False, method="average")
    return out.rename_axis("model").reset_index()


def _random_fold(name, dev, train_idx, valid_idx, repeat, outer):
    train, valid = dev.iloc[train_idx], dev.iloc[valid_idx]
    y = train["label"].to_numpy()
    inner = np.empty(len(train), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(n_splits=C.N_INNER).split(train, y)):
        inner[va] = k
    model, _, _ = fit_tuned(name, C.ALL_FEATURES, train, y, None, inner)
    return {"model": name, "repeat": repeat, "fold": outer,
            **metrics(valid["label"], scores(model, valid[C.ALL_FEATURES]))}


def split_sensitivity(dev, groups, n_jobs=2) -> pd.DataFrame:
    spec = catalogue(C.ALL_FEATURES)
    tables = []
    for protocol in ("spatial_6km", "spatial_10km", "random_stratified"):
        if protocol == "random_stratified":
            tasks = []
            for r in range(REPEATS):
                splitter = StratifiedKFold(n_splits=C.N_OUTER, shuffle=True,
                                           random_state=C.SEED + 1000 * (r + 1))
                for o, (tr, va) in enumerate(splitter.split(dev, dev["label"])):
                    tasks.extend(delayed(_random_fold)(m, dev, tr, va, r, o)
                                 for m in SPLIT_MODELS)
            rows = pd.DataFrame(Parallel(n_jobs=n_jobs)(tasks))
        else:
            g = (groups if protocol == "spatial_6km" else
                 splits.spatial_groups(dev, block_m=10000.0).to_numpy())
            rows, _ = nested_cv(dev, g, C.ALL_FEATURES, SPLIT_MODELS,
                                repeats=REPEATS, n_jobs=n_jobs)
        table = summarise(rows)[["folds", "ap_mean", "ap_sd", "roc_auc_mean",
                                 "roc_auc_sd", "recall_top10_mean"]].reset_index()
        table.insert(0, "protocol", protocol)
        table.insert(2, "label", [spec[m][0] for m in table["model"]])
        tables.append(table)
        print(f"Finished split sensitivity: {protocol}", flush=True)
    return pd.concat(tables, ignore_index=True)


def sample_training_blocks(fraction):
    """Sample whole groups within positive/background strata, before inner CV.

    Keep at least four positive groups so each inner fold can hold positives.
    Identical RNG seeds give the same subset to every model and nested subsets
    as the training fraction increases. A full fraction leaves rows unchanged.
    """
    if not 0 < fraction <= 1:
        raise ValueError("Training fraction must be in (0, 1]")

    def hook(train, y, groups, rng):
        if fraction == 1:
            return train, y, groups
        groups = np.asarray(groups)
        positives = pd.Series(y).groupby(groups).sum()
        pos = positives.index[positives > 0].to_numpy()
        neg = positives.index[positives == 0].to_numpy()
        if len(pos) < C.N_INNER:
            raise ValueError("At least four positive training blocks are required")
        n_pos = min(len(pos), max(C.N_INNER, int(np.ceil(fraction * len(pos)))))
        n_neg = int(np.ceil(fraction * len(neg)))
        chosen = np.r_[rng.permutation(pos)[:n_pos], rng.permutation(neg)[:n_neg]]
        keep = np.isin(groups, chosen)
        return train.iloc[np.flatnonzero(keep)], y[keep], groups[keep]

    return hook


def learning_curve(dev, groups, n_jobs=2) -> pd.DataFrame:
    spec = catalogue(C.ALL_FEATURES)
    tables = []
    for fraction in (0.50, 0.75, 1.00):
        rows, _ = nested_cv(dev, groups, C.ALL_FEATURES, LEARNING_MODELS,
                            train_hook=sample_training_blocks(fraction),
                            repeats=REPEATS, n_jobs=n_jobs)
        table = summarise(rows)[["ap_mean", "ap_sd", "roc_auc_mean"]]
        train_means = rows.groupby("model")[["n_train", "n_train_pos"]].mean()
        table.insert(0, "mean_train_pos", train_means["n_train_pos"])
        table.insert(0, "mean_train_cells", train_means["n_train"])
        table = table.reset_index()
        table.insert(0, "train_fraction", fraction)
        table.insert(2, "label", [spec[m][0] for m in table["model"]])
        tables.append(table)
        print(f"Finished learning curve: {fraction:.0%}", flush=True)
    return pd.concat(tables, ignore_index=True)


def model_agreement(dev, groups, oof, cv_folds, robustness) -> dict:
    if not oof["cell_id"].isin(dev.index).all():
        raise ValueError("OOF scores contain cells outside the development set")
    oof = oof[oof["model"] != "baseline"].copy()
    oof["percentile"] = oof.groupby(["model", "repeat", "fold"])["score"].rank(pct=True)
    mean_pct = oof.groupby(["cell_id", "model"])["percentile"].mean().unstack("model")
    agreement = mean_pct.corr(method="spearman")

    y = dev["label"].to_numpy()
    folds = splits.balanced_group_folds(groups, y, C.N_OUTER, C.SEED + 5)
    logreg, lr_params, lr_ap = fit_tuned("logreg", C.ALL_FEATURES, dev, y, groups, folds)
    names = logreg.named_steps["pre"].get_feature_names_out()
    coefs = logreg.named_steps["clf"].coef_[0]
    coefficients = [{"feature": str(f), "coefficient": float(v)}
                    for f, v in zip(names, coefs) if v != 0]
    coefficients.sort(key=lambda row: (-abs(row["coefficient"]), row["feature"]))

    rf, rf_params, rf_ap = fit_tuned("rf", C.ALL_FEATURES, dev, y, groups, folds)
    names = rf.named_steps["pre"].get_feature_names_out()
    importance = [{"feature": str(f), "importance": float(v)}
                  for f, v in zip(names, rf.named_steps["clf"].feature_importances_)]
    importance.sort(key=lambda row: (-row["importance"], row["feature"]))

    nb = cv_folds.loc[cv_folds["model"] == "nb", "params"].map(json.loads)
    numeric = sum(p["clf__bernoulli_alpha"] is None for p in nb)
    n = len(nb)
    ranked = robustness.set_index("model").drop(index="baseline", errors="ignore")
    metric_corr = ranked[["ap_mean", "roc_auc_mean", "f1_top10"]].corr(method="spearman")
    return {
        "oof_percentile_spearman": agreement.to_dict(),
        "logreg": {"params": lr_params, "inner_ap": lr_ap,
                   "coefficient_scale": "Standardised numeric inputs; binary indicators unchanged",
                   "nonzero_coefficients": coefficients},
        "rf": {"params": rf_params, "inner_ap": rf_ap, "top12_importances": importance[:12]},
        "nb_fold_choices": {"n_folds": n, "numeric_only_count": numeric, "mixed_count": n - numeric,
                            "numeric_only_share": numeric / n if n else None,
                            "mixed_share": (n - numeric) / n if n else None},
        "metric_spearman_nonbaseline": {
            "ap_vs_roc_auc": metric_corr.loc["ap_mean", "roc_auc_mean"],
            "ap_vs_f1_top10": metric_corr.loc["ap_mean", "f1_top10"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()

    # Use the fixed partition before any diagnostic computation. No test-score
    # file is read, and held-out rows are never passed to a diagnostic or model.
    dev, groups, _, _ = development_set(load_cells())
    cv = pd.read_csv(C.RESULTS / "cv_folds.csv")
    comparison = pd.read_csv(C.RESULTS / "model_comparison.csv", index_col=0)
    course = pd.read_csv(C.RESULTS / "course_metrics_cv.csv", index_col=0)
    sweep = pd.read_csv(C.RESULTS / "cutoff_sweep_cv.csv")
    oof = pd.read_csv(C.RESULTS / "oof_scores.csv")
    if not oof["cell_id"].isin(dev.index).all():
        raise ValueError("OOF scores contain cells outside the development set")

    pca_diagnostics(dev)
    robustness = metric_robustness(comparison, course, sweep)
    hyperparam_summary(cv).to_csv(C.RESULTS / "hyperparam_summary.csv", index=False,
                                  float_format="%.6g")
    robustness.to_csv(C.RESULTS / "metric_robustness.csv", index=False, float_format="%.6g")
    split_sensitivity(dev, groups, args.n_jobs).to_csv(
        C.RESULTS / "split_sensitivity.csv", index=False, float_format="%.6g")
    learning_curve(dev, groups, args.n_jobs).to_csv(
        C.RESULTS / "learning_curve.csv", index=False, float_format="%.6g")
    agreement = model_agreement(dev, groups, oof, cv, robustness)
    # pandas converts undefined correlations (e.g. constant ranks) to JSON null.
    (C.RESULTS / "model_agreement.json").write_text(
        pd.Series(agreement).to_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
