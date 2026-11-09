"""Preprocessing pipeline and the model catalogue.

Every model receives the same encoded inputs. Every learned preprocessing step
(rare-category grouping, one-hot encoding, median imputation, standardisation,
polynomial expansion, k-means features) sits inside the scikit-learn Pipeline,
so it is re-fitted on the training part of every fold and never sees
evaluation cells.

Each model gets a grid of 12 to 24 configurations, selected by inner spatial
cross-validation on average precision (see src/evaluate.py).
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config as C

RARE_UNIT_MIN_CELLS = 10    # units dominant in fewer training cells are pooled


def load_cells() -> pd.DataFrame:
    """Read the cell table and apply the fixed (not fitted) log transforms."""
    cells = pd.read_csv(C.PROCESSED / "cells.csv", index_col=0)
    for f in C.LOG1P_FEATURES:
        cells[f] = np.log1p(cells[f])
    for f in C.LOG_FEATURES:
        cells[f] = np.log(cells[f])
    return cells


def split_columns(features):
    cat = [f for f in features if f in C.CATEGORICAL]
    flags = [f for f in features if f.endswith("_missing")]
    num = [f for f in features if f not in cat and f not in flags]
    return cat, num, flags


def preprocessor(features, poly_degree: int = 1, numeric_only: bool = False):
    cat, num, flags = split_columns(features)
    num_steps = [("impute", SimpleImputer(strategy="median")),
                 ("scale", StandardScaler())]
    if poly_degree > 1:
        num_steps += [("poly", PolynomialFeatures(poly_degree, include_bias=False)),
                      ("rescale", StandardScaler())]
    parts = [("num", Pipeline(num_steps), num)]
    if not numeric_only:
        if cat:
            parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=RARE_UNIT_MIN_CELLS,
                                               sparse_output=False), cat))
        if flags:
            parts.append(("flags", "passthrough", flags))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


class KMeansFeatures(BaseEstimator, TransformerMixin):
    """Append one-hot k-means cluster membership to the encoded inputs."""

    def __init__(self, n_clusters=8, random_state=0):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.km_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        member = np.eye(self.n_clusters)[self.km_.predict(X)]
        return np.hstack([X, member])


class GMMClassConditional(BaseEstimator, ClassifierMixin):
    """Generative classifier: one Gaussian mixture per class.

    The score is log p(x | gold) - log p(x | background); only its ranking is
    used, so the class prior is irrelevant.
    """

    def __init__(self, k_background=2, k_positive=1, reg_covar=0.1, random_state=0):
        self.k_background = k_background
        self.k_positive = k_positive
        self.reg_covar = reg_covar
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        kw = dict(covariance_type="diag", reg_covar=self.reg_covar, n_init=3,
                  random_state=self.random_state)
        self.bg_ = GaussianMixture(self.k_background, **kw).fit(X[y == 0])
        k_pos = max(1, min(self.k_positive, int((y == 1).sum()) // 5))
        self.pos_ = GaussianMixture(k_pos, **kw).fit(X[y == 1])
        return self

    def decision_function(self, X):
        return self.pos_.score_samples(X) - self.bg_.score_samples(X)


class GMMDensityAnomaly(BaseEstimator, ClassifierMixin):
    """Anomaly detector: fit a mixture to all training cells, ignore labels.

    The score is -log p(x): cells that look unlike the bulk of the area rank
    first. Labels are used only by the outer procedure that picks the mixture
    size, never in fitting.
    """

    def __init__(self, n_components=2, covariance_type="diag", reg_covar=1e-2,
                 random_state=0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.random_state = random_state

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        self.gmm_ = GaussianMixture(self.n_components, covariance_type=self.covariance_type,
                                    reg_covar=self.reg_covar, n_init=3,
                                    random_state=self.random_state).fit(X)
        return self

    def decision_function(self, X):
        return -self.gmm_.score_samples(X)


def scores(model, X) -> np.ndarray:
    """Ranking score for the positive class from any fitted pipeline."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def _grid(**options):
    keys = list(options)
    return [dict(zip(keys, v)) for v in product(*options.values())]


def _logreg(seed):
    return LogisticRegression(solver="liblinear", max_iter=2000, random_state=seed)


def catalogue(features, seed: int = C.SEED) -> dict:
    """Return {name: (label, pipeline factory, parameter grid)}."""
    def pipe(clf, **pre_kw):
        return lambda: Pipeline([("pre", preprocessor(features, **pre_kw)), ("clf", clf)])

    spec = {}
    spec["baseline"] = (
        "Prevalence baseline",
        pipe(DummyClassifier(strategy="prior")),
        [{}])
    spec["logreg"] = (
        "Logistic regression (L1/L2)",
        pipe(_logreg(seed)),
        _grid(clf__C=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0], clf__l1_ratio=[0.0, 1.0],
              clf__class_weight=[None, "balanced"]))
    spec["logreg_poly2"] = (
        "Logistic regression + degree-2 terms",
        pipe(_logreg(seed), poly_degree=2),
        _grid(clf__C=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3], clf__l1_ratio=[0.0, 1.0],
              clf__class_weight=[None, "balanced"]))
    spec["logreg_kmeans"] = (
        "Logistic regression + k-means features",
        lambda: Pipeline([("pre", preprocessor(features)),
                          ("km", KMeansFeatures(random_state=seed)),
                          ("clf", _logreg(seed))]),
        _grid(km__n_clusters=[4, 8, 12], clf__C=[0.03, 0.1, 0.3, 1.0],
              clf__class_weight=[None, "balanced"]))
    spec["knn"] = (
        "k-nearest neighbours",
        pipe(KNeighborsClassifier()),
        _grid(clf__n_neighbors=[5, 11, 21, 41, 81], clf__weights=["uniform", "distance"],
              clf__p=[1, 2]))
    spec["tree"] = (
        "Decision tree",
        pipe(DecisionTreeClassifier(random_state=seed)),
        _grid(clf__max_depth=[2, 3, 5, None], clf__min_samples_leaf=[5, 10, 20],
              clf__class_weight=[None, "balanced"]))
    spec["rf"] = (
        "Random forest",
        pipe(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)),
        _grid(clf__max_features=["sqrt", 0.5], clf__min_samples_leaf=[1, 3, 5, 10],
              clf__class_weight=[None, "balanced_subsample"]))
    spec["adaboost"] = (
        "AdaBoost (shallow trees)",
        lambda: Pipeline([("pre", preprocessor(features)),
                          ("clf", AdaBoostClassifier(
                              estimator=DecisionTreeClassifier(random_state=seed),
                              random_state=seed))]),
        _grid(clf__estimator__max_depth=[1, 2], clf__n_estimators=[50, 150, 300],
              clf__learning_rate=[0.03, 0.1, 0.3, 1.0]))
    spec["gmm_classifier"] = (
        "GMM class-conditional densities",
        pipe(GMMClassConditional(random_state=seed), numeric_only=True),
        _grid(clf__k_background=[1, 2, 4], clf__k_positive=[1, 2],
              clf__reg_covar=[0.01, 0.1, 1.0]))
    spec["gmm_anomaly"] = (
        "Anomaly detection (GMM density)",
        pipe(GMMDensityAnomaly(random_state=seed), numeric_only=True),
        _grid(clf__n_components=[1, 2, 4, 8], clf__covariance_type=["diag", "full"],
              clf__reg_covar=[0.001, 0.01]))
    return spec


# Order used to break near-ties in model selection: simplest first.
SIMPLICITY_ORDER = ["logreg", "tree", "knn", "gmm_classifier", "logreg_kmeans",
                    "logreg_poly2", "rf", "adaboost", "gmm_anomaly"]
