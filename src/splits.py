"""Spatial grouping and fold construction.

Cells are grouped into square spatial blocks. A block (never a single cell) is
the unit that moves between training and evaluation, so neighbouring cells that
share geology and exploration history stay on the same side of every split.
Blocks that share an occurrence cluster are merged into one group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def block_ids(cells: pd.DataFrame, block_m: float = C.BLOCK_M) -> pd.Series:
    bx = np.floor(cells["x_center"] / block_m).astype(int)
    by = np.floor(cells["y_center"] / block_m).astype(int)
    return bx.astype(str) + "_" + by.astype(str)


def spatial_groups(cells: pd.DataFrame, block_m: float = C.BLOCK_M) -> pd.Series:
    """Block id per cell, with blocks merged when one cluster spans them."""
    blocks = block_ids(cells, block_m)
    parent = {b: b for b in blocks.unique()}

    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    linked = pd.DataFrame({"block": blocks, "cluster": cells["cluster_link"]}).dropna()
    for _, grp in linked.groupby("cluster"):
        roots = sorted({find(b) for b in grp["block"]})
        for other in roots[1:]:
            parent[other] = roots[0]
    return blocks.map(find)


def balanced_group_folds(groups, y, n_folds: int, seed: int) -> np.ndarray:
    """Assign whole groups to folds, spreading positives then cells evenly.

    Groups are shuffled with ``seed``; groups holding positives are placed
    first (largest first), each into the fold that currently has the fewest
    positives, ties broken by the fewest cells; groups without positives then
    go to the fold with the fewest cells. Returns a fold index per row.
    """
    groups = np.asarray(groups)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"g": groups, "y": y}).groupby("g")["y"].agg(["sum", "size"])
    order = rng.permutation(len(table))
    table = table.iloc[order].sort_values("sum", ascending=False, kind="stable")
    pos = np.zeros(n_folds)
    size = np.zeros(n_folds)
    assign = {}
    for g, row in table.iterrows():
        if row["sum"] > 0:
            f = int(np.lexsort((size, pos))[0])
        else:
            f = int(np.argmin(size))
        assign[g] = f
        pos[f] += row["sum"]
        size[f] += row["size"]
    relabel = rng.permutation(n_folds)      # fold numbers carry no meaning
    return np.array([relabel[assign[g]] for g in groups])


def development_test_split(cells: pd.DataFrame, label: str = "label"):
    """Hold out one of TEST_FRACTION_FOLDS block-folds as the test set.

    The split is defined once on the primary study cells with the master seed
    and returned as the set of held-out groups, so any variant of the dataset
    (wider area, different label) withholds exactly the same ground.
    """
    study = cells[cells["in_study"]]
    groups = spatial_groups(cells)
    fold = balanced_group_folds(groups.loc[study.index], study[label],
                                C.TEST_FRACTION_FOLDS, C.SEED)
    test_groups = set(groups.loc[study.index][fold == 0])
    return groups, test_groups


def outer_folds(groups, y, repeat: int) -> np.ndarray:
    return balanced_group_folds(groups, y, C.N_OUTER, C.SEED + 1000 * (repeat + 1))


def inner_folds(groups, y, repeat: int, outer: int) -> np.ndarray:
    return balanced_group_folds(groups, y, C.N_INNER,
                                C.SEED + 1000 * (repeat + 1) + 17 * (outer + 1))
