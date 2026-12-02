"""Draw the report figures from the files in results/.

    python -m src.make_figures

    results/figures/fig1_study_area.png        grid, labels, held-out blocks
    results/figures/fig2_model_comparison.png  average precision per model
    results/figures/fig3_score_map.png         out-of-sample scores of the selected model
    results/figures/fig4_diagnostics.png       feature ablation and split sensitivity
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from . import config as C
from . import splits

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"       # categorical slot 1
ORANGE = "#eb6834"     # categorical slot 2
NEUTRAL = "#d9d8d3"
NEUTRAL_DARK = "#a3a29c"
SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#eef4fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def _km(ax):
    ax.set_aspect("equal")
    ax.set_xlabel("Easting, UTM 13N (km)")
    ax.set_ylabel("Northing (km)")
    ax.tick_params(length=0)


def _squares(ax, df, color=None, values=None, cmap=None, vmin=0, vmax=1):
    half = C.CELL_M / 2000 - 0.03       # thin surface gap between cells
    for (x, y), v in zip(df[["x_center", "y_center"]].to_numpy() / 1000,
                         values if values is not None else [None] * len(df)):
        face = color if v is None else cmap((v - vmin) / (vmax - vmin))
        ax.add_patch(Rectangle((x - half, y - half), 2 * half, 2 * half,
                               facecolor=face, edgecolor="none"))


def _test_outline(ax, cells, test_groups, groups):
    b = C.BLOCK_M / 1000
    blocks = splits.block_ids(cells)
    for blk in blocks[groups.isin(test_groups) & cells["in_study"]].unique():
        bx, by = (int(v) for v in blk.split("_"))
        ax.add_patch(Rectangle((bx * b, by * b), b, b, fill=False, edgecolor=INK,
                               linewidth=1.0))


def _limits(ax, cells):
    ax.set_xlim(cells["x_center"].min() / 1000 - 1, cells["x_center"].max() / 1000 + 1)
    ax.set_ylim(cells["y_center"].min() / 1000 - 1, cells["y_center"].max() / 1000 + 1)


def fig_study_area(cells, groups, test_groups):
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    _squares(ax, cells[~cells["in_study"]], color="#f0efec")
    _squares(ax, cells[cells["in_study"]], color=NEUTRAL)
    _test_outline(ax, cells, test_groups, groups)
    study = cells[cells["in_study"]]
    known = study[study["label_known_lode"] == 1]
    unknown = study[(study["label"] == 1) & (study["label_known_lode"] == 0)]
    kw = dict(s=34, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.scatter(known["x_center"] / 1000, known["y_center"] / 1000, color=BLUE, marker="o",
               label=f"Gold cell, vein or replacement type recorded ({len(known)})", **kw)
    ax.scatter(unknown["x_center"] / 1000, unknown["y_center"] / 1000, color=ORANGE, marker="s",
               label=f"Gold cell, deposit type not recorded ({len(unknown)})", **kw)
    ax.scatter([], [], marker="s", s=40, color=NEUTRAL,
               label=f"Study cell, no documented gold ({int((study['label'] == 0).sum())})")
    ax.scatter([], [], marker="s", s=40, color="#f0efec", edgecolor=GRID,
               label="Excluded: no airborne or geology coverage, or placer only")
    ax.plot([], [], color=INK, linewidth=1.0, label="Held-out test blocks (6 km)")
    _limits(ax, cells)
    _km(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8.5)
    ax.set_title("Study cells, gold labels and the held-out blocks", loc="left",
                 fontsize=10.5, fontweight="bold")
    fig.savefig(C.FIGURES / "fig1_study_area.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_model_comparison():
    summary = pd.read_csv(C.RESULTS / "model_comparison.csv", index_col=0)
    folds = pd.read_csv(C.RESULTS / "cv_folds.csv")
    selected = json.loads((C.RESULTS / "selection.json").read_text())["selected"]
    order = summary.sort_values("ap_mean").index.tolist()
    base = summary.loc["baseline", "ap_mean"]
    fig, ax = plt.subplots(figsize=(6.6, max(4.2, 0.36 * len(order) + 1.0)))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = folds.loc[folds["model"] == m, "ap"].to_numpy()
        ax.scatter(v, i + rng.uniform(-0.16, 0.16, len(v)), s=9, color=NEUTRAL_DARK,
                   alpha=0.55, linewidth=0, zorder=1)
        mean, sd = summary.loc[m, "ap_mean"], summary.loc[m, "ap_sd"]
        color = NEUTRAL_DARK if m == "baseline" else BLUE
        ax.plot([max(mean - sd, 0), mean + sd], [i, i], color=color, linewidth=2,
                solid_capstyle="round", zorder=2)
        ax.scatter([mean], [i], s=52, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.text(1.0, i, f"{mean:.3f} ± {sd:.3f}", va="center", ha="right", fontsize=8.5,
                color=INK, transform=ax.get_yaxis_transform())
    ax.axvline(base, color=INK_2, linewidth=1, zorder=0)
    labels = [summary.loc[m, "label"] + (" (selected)" if m == selected else "")
              + (" = chance level" if m == "baseline" else "") for m in order]
    ax.set_yticks(range(len(order)), labels)
    top = np.ceil(folds["ap"].max() * 10) / 10
    ax.set_xlim(0, top + 0.17)
    ax.set_xticks(np.arange(0, top + 0.01, 0.1))
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Average precision on held-out spatial folds (dot = mean, bar = ±1 SD, "
                  "grey = single folds)")
    ax.set_title("Average precision by model, 25 outer spatial folds", loc="left",
                 fontsize=10.5, fontweight="bold")
    fig.savefig(C.FIGURES / "fig2_model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_score_map(cells, groups, test_groups):
    path = C.RESULTS / "cell_scores.csv"
    if not path.exists():
        return
    sc = pd.read_csv(path, index_col=0)
    name = json.loads((C.RESULTS / "selection.json").read_text())["selected"]
    label = pd.read_csv(C.RESULTS / "model_comparison.csv", index_col=0).loc[name, "label"]
    fig, ax = plt.subplots(figsize=(6.4, 6.3))
    _squares(ax, cells[~cells["in_study"]], color="#f0efec")
    _squares(ax, sc, values=sc["score_percentile"].to_numpy(), cmap=SEQ)
    _test_outline(ax, cells, test_groups, groups)
    pos = sc[sc["label"] == 1]
    ax.scatter(pos["x_center"] / 1000, pos["y_center"] / 1000, s=30, facecolor="none",
               edgecolor=ORANGE, linewidth=1.4, zorder=3, label="Documented gold cell")
    ax.plot([], [], color=INK, linewidth=1.0, label="Held-out test blocks")
    _limits(ax, cells)
    _km(ax)
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Score percentile within its evaluation fold")
    cb.outline.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    ax.set_title(f"Out-of-sample scores: {label}", loc="left",
                 fontsize=10.5, fontweight="bold")
    fig.savefig(C.FIGURES / "fig3_score_map.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_diagnostics():
    sensitivity_path = C.RESULTS / "sensitivity.csv"
    split_path = C.RESULTS / "split_sensitivity.csv"
    if not sensitivity_path.exists() or not split_path.exists():
        return
    sensitivity = pd.read_csv(sensitivity_path)
    split = pd.read_csv(split_path)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.6), layout="constrained")
    experiments = ["all inputs", "geology + geochemistry", "geology + geophysics",
                   "geology only", "coverage only (sampling flags, sample count)"]
    labels = ["All inputs", "Geology + Geochem", "Geology + Geophys",
              "Geology only", "Coverage only"]
    y = np.arange(len(experiments))
    for name, label, color, offset in (("logreg", "LogReg", BLUE, -0.13),
                                        ("rf", "RF", ORANGE, 0.13)):
        part = sensitivity[(sensitivity["part"] == "A") & (sensitivity["model"] == name)]
        part = part.set_index("experiment").reindex(experiments)
        axes[0].errorbar(part["ap_mean"], y + offset, xerr=part["ap_sd"],
                         fmt="o", markersize=5, color=color, linewidth=1.5, label=label)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_title("Feature-group ablation", loc="left", fontsize=10.5, fontweight="bold")

    models = ["logreg", "logreg_pca", "nb", "svm_linear", "svm_rbf", "mlp", "gboost", "rf"]
    labels = ["LogReg", "LogReg + PCA", "Naïve Bayes", "Linear SVM", "RBF SVM",
              "MLP", "Gradient boosting", "RF"]
    y = np.arange(len(models))
    protocols = [("random_stratified", "Random stratified (leakage risk)", ORANGE, -0.2, "s"),
                 ("spatial_6km", "Spatial 6 km", BLUE, 0, "o"),
                 ("spatial_10km", "Spatial 10 km", INK_2, 0.2, "^")]
    for protocol, label, color, offset, marker in protocols:
        part = split[split["protocol"] == protocol].set_index("model").reindex(models)
        axes[1].errorbar(part["ap_mean"], y + offset, xerr=part["ap_sd"],
                         fmt=marker, markersize=5, color=color, linewidth=1.5, label=label)
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_title("Split sensitivity: spatial generalization", loc="left",
                      fontsize=10.5, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Average precision (mean ±1 SD)")
        ax.set_xlim(left=0)
        ax.xaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), fontsize=8)
    fig.savefig(C.FIGURES / "fig4_diagnostics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(C.PROCESSED / "cells.csv", index_col=0)
    groups, test_groups = splits.development_test_split(cells)
    fig_study_area(cells, groups, test_groups)
    fig_model_comparison()
    fig_score_map(cells, groups, test_groups)
    fig_diagnostics()


if __name__ == "__main__":
    main()
