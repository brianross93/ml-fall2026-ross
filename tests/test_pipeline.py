"""Fast pipeline checks; no experiment outputs or held-out scores are written."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src import config as C
from src import course_metrics, diagnostics, make_figures, splits
from src.evaluate import fit_tuned, paired_difference, summarise
from src.models import MixedNaiveBayes, SIMPLICITY_ORDER, catalogue, load_cells, scores
from src.run_experiments import development_set, select_model

MODEL_NAMES = ["baseline", "logreg", "logreg_poly2", "logreg_kmeans", "knn", "tree",
               "rf", "adaboost", "gmm_classifier", "gmm_anomaly", "nb", "svm_linear",
               "svm_rbf", "mlp", "logreg_pca", "gboost"]


@pytest.mark.parametrize("with_imagery", [True, False])
def test_study_area_renders(with_imagery, tmp_path, monkeypatch):
    cells = pd.read_csv(C.PROCESSED / "cells.csv", index_col=0)
    groups, test_groups = splits.development_test_split(cells)
    image = np.full((12, 10, 3), 0.3) if with_imagery else None
    monkeypatch.setattr(make_figures, "_load_usgs_imagery", lambda *args: image)
    monkeypatch.setattr(C, "FIGURES", tmp_path)
    figures_before = make_figures.plt.get_fignums()
    make_figures.fig_study_area(cells, groups, test_groups)
    output = make_figures.mpimg.imread(tmp_path / "fig1_study_area.png")
    assert output.shape[:2] == (1160, 2040)
    assert np.isfinite(output).all()
    assert output.std() > 0.01
    assert make_figures.plt.get_fignums() == figures_before


def test_usgs_imagery_uses_cache(tmp_path, monkeypatch):
    cache = tmp_path / "imagery.jpg"
    make_figures.plt.imsave(cache, np.full((12, 10, 3), 0.3))
    expected = make_figures.mpimg.imread(cache)

    def no_network(*args, **kwargs):
        pytest.fail("An existing imagery cache must not trigger a network request")

    monkeypatch.setattr(make_figures, "urlopen", no_network)
    actual = make_figures._load_usgs_imagery(0, 0, 1000, 1000, cache_path=cache)
    np.testing.assert_array_equal(actual, expected)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def partition():
    return development_set(load_cells())


@pytest.fixture(scope="module")
def small_cells(partition):
    dev = partition[0]
    small = pd.concat([dev[dev["label"] == label].sample(n=n, random_state=C.SEED)
                       for label, n in ((0, 100), (1, 24))])
    return train_test_split(small, test_size=0.2, stratify=small["label"], random_state=C.SEED)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_catalogue_fits_and_scores(name, small_cells):
    spec = catalogue(C.ALL_FEATURES)
    assert set(spec) == set(MODEL_NAMES)
    train, valid = small_cells
    _, factory, grid = spec[name]
    model = factory().set_params(**grid[0]).fit(train[C.ALL_FEATURES], train["label"])
    result = scores(model, valid[C.ALL_FEATURES])
    assert result.shape == (len(valid),)
    assert np.isfinite(result).all()


def test_milestone3_grids():
    spec = catalogue(C.ALL_FEATURES)
    assert {m: len(spec[m][2]) for m in ("nb", "svm_linear", "svm_rbf", "mlp")} == {
        "nb": 24, "svm_linear": 16, "svm_rbf": 24, "mlp": 24}
    assert SIMPLICITY_ORDER == ["logreg", "nb", "svm_linear", "tree", "knn", "gmm_classifier",
                                "logreg_pca", "logreg_kmeans", "logreg_poly2", "svm_rbf", "rf",
                                "adaboost", "gboost", "mlp", "gmm_anomaly"]


@pytest.mark.parametrize("name,label,options", [
    ("logreg_pca", "Logistic regression + PCA",
     {"pca__n_components": [4, 8, 12, 16], "clf__C": [0.03, 0.1, 0.3],
      "clf__class_weight": [None, "balanced"]}),
    ("gboost", "Gradient boosting",
     {"clf__max_depth": [1, 2], "clf__n_estimators": [50, 150],
      "clf__learning_rate": [0.03, 0.1, 0.3], "clf__subsample": [0.7, 1.0]}),
])
def test_new_model_grids_and_pipelines(name, label, options):
    seed = C.SEED + 1
    actual_label, factory, grid = catalogue(C.ALL_FEATURES, seed)[name]
    assert actual_label == label
    assert len(grid) == 24
    assert {json.dumps(p, sort_keys=True) for p in grid} == {
        json.dumps(p, sort_keys=True) for p in ParameterGrid(options)}
    model = factory()
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["pre"], ColumnTransformer)
    assert model.named_steps["clf"].random_state == seed
    if name == "logreg_pca":
        assert list(model.named_steps) == ["pre", "pca", "clf"]
        assert isinstance(model.named_steps["pca"], PCA)
        assert isinstance(model.named_steps["clf"], LogisticRegression)
        assert model.named_steps["pca"].random_state == seed
        assert not hasattr(model.named_steps["pca"], "components_")
        assert factory().named_steps["pca"] is not model.named_steps["pca"]
    else:
        assert list(model.named_steps) == ["pre", "clf"]
        assert isinstance(model.named_steps["clf"], GradientBoostingClassifier)
    assert name in diagnostics.SPLIT_MODELS
    assert name in diagnostics.LEARNING_MODELS


def test_pca_refitted_inside_inner_spatial_folds(small_cells, monkeypatch):
    train, valid = small_cells
    groups = splits.spatial_groups(train).to_numpy()
    y = train["label"].to_numpy()
    folds = splits.inner_folds(groups, y, 0, 0)
    expected = [train.index[folds != f] for f in np.unique(folds)]
    pre_calls, pca_calls = [], []
    original_pre = ColumnTransformer.fit_transform
    original_pca = PCA.fit_transform

    def checked_pre(self, X, y=None, **kwargs):
        assert X.index.isin(train.index).all()
        assert X.index.isin(valid.index).sum() == 0
        pre_calls.append(X.index.copy())
        return original_pre(self, X, y, **kwargs)

    def checked_pca(self, X, y=None):
        assert len(X) == len(pre_calls[-1])
        pca_calls.append(len(X))
        return original_pca(self, X, y)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", checked_pre)
    monkeypatch.setattr(PCA, "fit_transform", checked_pca)
    model, params, ap = fit_tuned("logreg_pca", C.ALL_FEATURES, train, y, groups, folds)
    # Each grid setting fits preprocessing and PCA on each inner training fold;
    # only the final refit sees the whole outer training partition.
    expected = expected * 24 + [train.index]
    assert len(pre_calls) == len(pca_calls) == len(expected)
    for actual, wanted in zip(pre_calls, expected):
        pd.testing.assert_index_equal(actual, wanted)
    assert model.named_steps["pca"].n_components_ == params["pca__n_components"]
    assert np.isfinite(ap)
    assert np.isfinite(scores(model, valid[C.ALL_FEATURES])).all()
    assert len(pca_calls) == len(expected)  # Scoring must never refit PCA.


def test_pca_diagnostics_development_only(partition, tmp_path, monkeypatch):
    dev, _, test, _ = partition
    test_before = test.copy(deep=True)
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    original_pre = ColumnTransformer.fit_transform
    original_pca = PCA.fit
    calls = []

    def checked_pre(self, X, y=None, **kwargs):
        assert y is None
        pd.testing.assert_frame_equal(X, dev[C.ALL_FEATURES])
        assert set(X.index).isdisjoint(test.index)
        calls.append("pre")
        return original_pre(self, X, y, **kwargs)

    def checked_pca(self, X, y=None):
        assert y is None
        assert len(X) == len(dev)
        assert self.random_state == C.SEED
        assert self.n_components is None
        calls.append("pca")
        return original_pca(self, X, y)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", checked_pre)
    monkeypatch.setattr(PCA, "fit", checked_pca)
    # No label column is available to either diagnostic fitting step.
    table = diagnostics.pca_diagnostics(dev.drop(columns="label"))
    assert calls == ["pre", "pca"]
    saved = pd.read_csv(tmp_path / "pca_diagnostics.csv")
    pd.testing.assert_frame_equal(saved, table)
    assert saved.columns.tolist() == ["component", "explained_variance_ratio",
                                      "cumulative_variance_ratio"]
    np.testing.assert_array_equal(saved["component"], np.arange(1, len(saved) + 1))
    assert np.isfinite(saved.to_numpy()).all()
    assert (saved["explained_variance_ratio"] >= 0).all()
    np.testing.assert_allclose(saved["cumulative_variance_ratio"],
                               saved["explained_variance_ratio"].cumsum())
    assert saved["cumulative_variance_ratio"].is_monotonic_increasing
    assert saved["cumulative_variance_ratio"].iloc[-1] == pytest.approx(1.0)
    pd.testing.assert_frame_equal(test, test_before)


@pytest.fixture
def nb_data():
    rng = np.random.default_rng(C.SEED)
    y = np.r_[np.zeros(80, dtype=int), np.ones(20, dtype=int)]
    numeric = rng.normal(size=(100, 3)) + 0.4 * y[:, None]
    binary = (rng.random((100, 2)) < np.where(y[:, None] == 1, 0.85, 0.15)).astype(float)
    return np.c_[numeric, binary], y


def test_numeric_nb_ranking_and_prior(nb_data):
    X, y = nb_data
    model = MixedNaiveBayes(n_num=3, bernoulli_alpha=None).fit(X, y)
    gaussian = GaussianNB().fit(X[:, :3], y)
    logp = gaussian.predict_log_proba(X[:, :3])
    expected = logp[:, 1] - logp[:, 0] - np.log(gaussian.class_prior_[1] / gaussian.class_prior_[0])
    np.testing.assert_allclose(model.decision_function(X), expected)
    assert spearmanr(model.decision_function(X), gaussian.predict_proba(X[:, :3])[:, 1]).statistic == pytest.approx(1.0)
    flipped = X.copy()
    flipped[:, 3:] = 1 - flipped[:, 3:]
    np.testing.assert_array_equal(model.decision_function(X), model.decision_function(flipped))


def test_mixed_nb_binary_likelihood(nb_data):
    X, y = nb_data
    numeric = MixedNaiveBayes(n_num=3).fit(X, y).decision_function(X)
    model = MixedNaiveBayes(n_num=3, bernoulli_alpha=1.0).fit(X, y)
    # Independent conditional Bernoulli likelihood, with no class-prior term.
    probabilities = np.array([(X[y == label, 3:].sum(axis=0) + 1) / ((y == label).sum() + 2)
                              for label in (0, 1)])
    log_likelihood = X[:, 3:] @ np.log(probabilities).T + (1 - X[:, 3:]) @ np.log1p(-probabilities).T
    result = model.decision_function(X)
    np.testing.assert_allclose(result, numeric + log_likelihood[:, 1] - log_likelihood[:, 0])
    assert np.isfinite(result).all()
    assert not np.allclose(result, numeric)


@pytest.mark.parametrize("alpha", [None, 1.0])
def test_nb_without_binary_columns(nb_data, alpha):
    X, y = nb_data
    expected = MixedNaiveBayes(n_num=3).fit(X[:, :3], y).decision_function(X[:, :3])
    model = MixedNaiveBayes(n_num=3, bernoulli_alpha=alpha).fit(X[:, :3], y)
    np.testing.assert_array_equal(model.decision_function(X[:, :3]), expected)
    assert model.bernoulli_ is None


def test_spatial_split_invariants(partition):
    dev, groups, test, test_groups = partition
    assert set(dev.index).isdisjoint(test.index)
    assert set(groups).isdisjoint(test_groups)
    y = dev["label"].to_numpy()
    for repeat in range(C.N_REPEATS):
        outer = splits.outer_folds(groups, y, repeat)
        np.testing.assert_array_equal(outer, splits.outer_folds(groups, y, repeat))
        assert set(outer) == set(range(C.N_OUTER))
        for fold in range(C.N_OUTER):
            tr, va = outer != fold, outer == fold
            assert set(groups[tr]).isdisjoint(groups[va])
            inner = splits.inner_folds(groups[tr], y[tr], repeat, fold)
            assert set(inner) == set(range(C.N_INNER))
            for k in range(C.N_INNER):
                assert set(groups[tr][inner != k]).isdisjoint(groups[tr][inner == k])


def comparison_rows(values):
    return pd.DataFrame([{"model": name, "repeat": i // C.N_OUTER, "fold": i % C.N_OUTER,
                          "ap": ap, "roc_auc": ap, "recall_top10": ap}
                         for name, aps in values.items() for i, ap in enumerate(aps)])


@pytest.mark.parametrize("simpler,complex_model", [("logreg", "nb"), ("nb", "svm_linear"),
                                                  ("svm_linear", "tree"), ("rf", "mlp")])
def test_select_model_tie_breaking(simpler, complex_model):
    rows = comparison_rows({simpler: [0.30] * 5, complex_model: [0.31, 0.32, 0.28, 0.30, 0.31],
                            "baseline": [0.04] * 5})
    selection = select_model(rows, summarise(rows))
    assert selection["leader_by_mean_ap"] == complex_model
    assert selection["selected"] == simpler


def test_select_model_separated_leader():
    rows = comparison_rows({"nb": [0.2] * 5, "mlp": [0.7] * 5, "baseline": [0.04] * 5})
    assert select_model(rows, summarise(rows))["selected"] == "mlp"


def test_paired_difference_antisymmetry():
    rows = comparison_rows({"a": [0.2, 0.4, 0.3, 0.1, 0.5], "b": [0.1, 0.2, 0.4, 0.2, 0.3]})
    rows = rows.sample(frac=1, random_state=C.SEED)  # Pair by fold, not row order.
    ab, ba = paired_difference(rows, "a", "b"), paired_difference(rows, "b", "a")
    assert ab["mean_diff"] == pytest.approx(-ba["mean_diff"])
    assert ab["ci_low"] == pytest.approx(-ba["ci_high"])
    assert ab["ci_high"] == pytest.approx(-ba["ci_low"])
    assert ab["sd_diff"] == pytest.approx(ba["sd_diff"])
    assert ab["folds_a_better"] + ba["folds_a_better"] == ab["folds"]


def test_hyperparam_summary():
    folds = pd.DataFrame({"model": ["nb"] * 3, "params": ['{"b": 1, "a": 2}',
                                                         '{"a": 2, "b": 1}', '{"a": 3}'],
                          "inner_ap": [0.4, 0.5, 0.6], "ap": [0.2, 0.3, 0.4]})
    row = diagnostics.hyperparam_summary(folds).iloc[0]
    assert row["n_folds"] == 3
    assert row["n_unique_configs"] == 2
    assert json.loads(row["top_config"]) == {"a": 2, "b": 1}
    assert row["top_config_count"] == 2
    assert row["inner_minus_outer_ap"] == pytest.approx(0.2)


def test_metric_robustness_aligns_models():
    comparison = pd.DataFrame({"ap_mean": [0.3, 0.2], "roc_auc_mean": [0.7, 0.8]}, index=["nb", "rf"])
    course = pd.DataFrame({"f1_mean": [0.1, 0.2], "recall_mean": [0.2, 0.3],
                           "precision_mean": [0.15, 0.15]}, index=["rf", "nb"])
    sweep = pd.DataFrame({"model": ["rf", "nb", "rf", "nb"], "cutoff": [0.05, 0.05, 0.2, 0.2],
                          "f1_mean": [0.2, 0.3, 0.4, 0.5]})
    ranks = diagnostics.metric_robustness(comparison, course, sweep).set_index("model")
    assert ranks.loc["nb", "ap_mean_rank"] == 1
    assert ranks.loc["nb", "roc_auc_mean_rank"] == 2
    assert ranks.loc["nb", "f1_top10"] == 0.2
    assert ranks.loc["nb", "f1_top5_rank"] == ranks.loc["nb", "f1_top20_rank"] == 1
    assert ranks.loc["nb", "precision_top10_rank"] == 1.5


def test_training_block_sampling(partition):
    dev, groups, _, _ = partition
    y = dev["label"].to_numpy()
    outer = splits.outer_folds(groups, y, 0)
    train, y, groups = dev[outer != 0], y[outer != 0], groups[outer != 0]
    previous = set()
    for fraction in (0.5, 0.75, 1.0):
        hook = diagnostics.sample_training_blocks(fraction)
        subset, sub_y, sub_g = hook(train, y, groups, np.random.default_rng(C.SEED))
        again = hook(train, y, groups, np.random.default_rng(C.SEED))[0]
        assert subset.equals(again)
        assert previous.issubset(set(sub_g))
        assert (pd.Series(sub_y).groupby(sub_g).sum() > 0).sum() >= 4
        np.testing.assert_array_equal(subset.index, train.index[np.isin(groups, sub_g)])
        previous = set(sub_g)
    assert subset.equals(train)


def test_diagnostic_protocols_on_development_only(partition, monkeypatch):
    dev, groups, _, _ = partition
    # Exercise real fold construction, fitting and aggregation with a cheap model.
    monkeypatch.setattr(diagnostics, "SPLIT_MODELS", ["baseline"])
    monkeypatch.setattr(diagnostics, "LEARNING_MODELS", ["baseline"])
    split = diagnostics.split_sensitivity(dev, groups, n_jobs=1)
    assert set(split["protocol"]) == {"spatial_6km", "spatial_10km", "random_stratified"}
    assert (split["folds"] == 15).all()
    assert np.isfinite(split["ap_mean"]).all()
    curve = diagnostics.learning_curve(dev, groups, n_jobs=1)
    assert curve["train_fraction"].tolist() == [0.5, 0.75, 1.0]
    assert curve["mean_train_cells"].is_monotonic_increasing
    assert curve["mean_train_pos"].is_monotonic_increasing


def test_model_agreement_rejects_non_development_scores(partition):
    dev, groups, test, _ = partition
    oof = pd.DataFrame({"cell_id": [test.index[0]]})
    with pytest.raises(ValueError, match="outside the development set"):
        diagnostics.model_agreement(dev, groups, oof, None, None)


def test_model_agreement_uses_fold_percentiles(small_cells, monkeypatch):
    dev = small_cells[0]
    groups = splits.spatial_groups(dev).to_numpy()
    expected_folds = splits.balanced_group_folds(groups, dev["label"], C.N_OUTER, C.SEED + 5)
    calls = []

    def quick_fit(name, features, train, y, g, folds):
        assert train.index.equals(dev.index)
        np.testing.assert_array_equal(g, groups)
        np.testing.assert_array_equal(folds, expected_folds)
        calls.append(name)
        _, factory, grid = catalogue(features)[name]
        params = grid[-1]
        return factory().set_params(**params).fit(train[features], y), params, 0.3

    monkeypatch.setattr(diagnostics, "fit_tuned", quick_fit)
    oof = pd.DataFrame([
        {"cell_id": cell, "model": model, "repeat": r, "fold": i // 2, "score": s}
        for model, values in (("logreg", [1, 2, 100, 200]), ("rf", [20, 10, 200, 100]),
                              ("baseline", [1, 1, 1, 1]))
        for r in range(2) for i, (cell, s) in enumerate(zip(dev.index[:4], values))])
    cv = pd.DataFrame({"model": ["nb"] * 25, "params": [json.dumps({"clf__bernoulli_alpha": a})
                                                       for a in [None] * 10 + [1.0] * 15]})
    robustness = pd.DataFrame({"model": ["logreg", "rf"], "ap_mean": [0.3, 0.2],
                               "roc_auc_mean": [0.6, 0.8], "f1_top10": [0.2, 0.1]})
    result = diagnostics.model_agreement(dev, groups, oof, cv, robustness)
    assert calls == ["logreg", "rf"]
    assert set(result["oof_percentile_spearman"]) == {"logreg", "rf"}
    assert result["oof_percentile_spearman"]["logreg"]["rf"] == pytest.approx(-1)
    assert result["nb_fold_choices"]["numeric_only_share"] == 0.4
    assert result["nb_fold_choices"]["mixed_share"] == 0.6
    coefficients = result["logreg"]["nonzero_coefficients"]
    assert coefficients and all(row["coefficient"] != 0 for row in coefficients)
    importance = result["rf"]["top12_importances"]
    assert len(importance) == 12
    assert importance == sorted(importance, key=lambda row: (-row["importance"], row["feature"]))
    assert result["metric_spearman_nonbaseline"]["ap_vs_roc_auc"] == pytest.approx(-1)
    assert result["metric_spearman_nonbaseline"]["ap_vs_f1_top10"] == pytest.approx(1)
    assert json.loads(pd.Series(result).to_json())["nb_fold_choices"]["n_folds"] == 25


@pytest.mark.parametrize("selected", [None, "nb"])
def test_course_metrics_reference(selected, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    oof = pd.DataFrame([{"model": m, "repeat": 0, "fold": f, "y": y, "score": s}
                        for m in ("baseline", "logreg", "nb") for f in range(5)
                        for y, s in ((1, 0.9), (0, 0.3), (0, 0.2), (0, 0.1))])
    oof.to_csv(tmp_path / "oof_scores.csv", index=False)
    comparison_rows({m: [0.3] * 5 for m in ("baseline", "logreg", "nb")}).to_csv(
        tmp_path / "cv_folds.csv", index=False)
    if selected is not None:
        (tmp_path / "selection.json").write_text(json.dumps({"selected": selected}))
    # Keep the test focused on saved development metrics; no test scores are read.
    monkeypatch.setattr(course_metrics, "test_metrics", lambda: {})
    monkeypatch.setattr(course_metrics, "load_cells", lambda: None)
    monkeypatch.setattr(course_metrics, "development_set", lambda _: (None, None, None, None))
    monkeypatch.setattr(course_metrics, "kmeans_diagnostics", lambda _: pd.DataFrame())
    course_metrics.main()
    paired = pd.read_csv(tmp_path / "course_metrics_paired.csv")
    reference = selected or "logreg"
    assert set(paired["b"]) == {reference}
    assert reference not in set(paired["a"])
    assert set(paired["metric"]) == {"f1", "precision"}
