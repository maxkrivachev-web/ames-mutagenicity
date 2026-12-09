"""Model zoo and representation-aware pipelines.

Every model here was covered by the course. No graph neural networks: on 7255
molecules they are not obviously better than gradient boosting on fingerprints,
and a method you cannot defend in detail is worth less than one you can.

Each estimator is wrapped in a Pipeline so that imputation, variance filtering and
scaling are *fitted inside* cross-validation. Doing any of them on the full dataset
first would leak test information into training, which is precisely the failure
this study is about.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.features import tanimoto_similarity_matrix

MODEL_NAMES: tuple[str, ...] = ("dummy", "logreg", "knn_tanimoto", "rf", "lgbm")

BINARY_KINDS: tuple[str, ...] = ("ecfp", "maccs")


def tanimoto_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Tanimoto (Jaccard) distance between two binary fingerprints.

    Reference implementation: readable, and the thing the vectorised
    `tanimoto_similarity_matrix` is tested against.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    intersection = float(np.minimum(u, v).sum())
    union = float(np.maximum(u, v).sum())
    if union == 0.0:
        return 0.0
    return 1.0 - intersection / union


class TanimotoKNNClassifier(ClassifierMixin, BaseEstimator):
    """k-nearest neighbours under Tanimoto similarity.

    This is the similarity principle — "structurally similar molecules have similar
    activity" — stated as a model. The whole QSAR field rests on it, so measuring how
    far it gets on its own is worth a row in the results table.

    Written by hand rather than passing a callable metric to
    `KNeighborsClassifier`, because a Python-level metric costs millions of calls per
    fold; the matrix form runs in BLAS.
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float32)
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        similarity = tanimoto_similarity_matrix(np.asarray(X, dtype=np.float32), self.X_)
        k = min(self.n_neighbors, self.X_.shape[0])
        nearest = np.argpartition(-similarity, kth=k - 1, axis=1)[:, :k]
        votes = self.y_[nearest]
        proba = np.empty((similarity.shape[0], len(self.classes_)), dtype=float)
        for j, label in enumerate(self.classes_):
            proba[:, j] = (votes == label).mean(axis=1)
        return proba

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _replace_non_finite(X):
    """inf -> NaN, so a single overflowing descriptor cannot poison a whole column."""
    X = np.asarray(X, dtype=np.float64)
    return np.where(np.isfinite(X), X, np.nan)


def build_estimator(name: str, feature_kind: str, seed: int) -> tuple[Pipeline, dict]:
    """Return (pipeline, hyper-parameter grid) for one model and one representation.

    Binary fingerprints get no scaling: standardising a bit that is on in 2% of
    molecules only inflates it. They do get variance filtering, because bits that
    never fire are pure noise in the interpretation step.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model: {name!r}; expected one of {MODEL_NAMES}")

    is_binary = feature_kind in BINARY_KINDS

    if name == "dummy":
        model: BaseEstimator = DummyClassifier(strategy="prior")
        grid: dict = {}
    elif name == "logreg":
        model = LogisticRegression(max_iter=3000, random_state=seed)
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
    elif name == "knn_tanimoto":
        # Tanimoto is only meaningful on binary fingerprints; on continuous
        # descriptors the honest neighbour metric is Euclidean on scaled features.
        model = TanimotoKNNClassifier() if is_binary else KNeighborsClassifier()
        grid = {"model__n_neighbors": [1, 5, 11, 25]}
    elif name == "rf":
        model = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=1)
        grid = {
            "model__max_features": ["sqrt", 0.1],
            "model__min_samples_leaf": [1, 5],
        }
    else:
        # Deliberately narrow: the nested protocol refits this grid 60 times over, and
        # the question under test is "which model and which representation", not
        # "what is the last decimal of a tuned booster". Tree count is the parameter
        # that actually moves the result here, so that is the one being searched.
        model = LGBMClassifier(
            random_state=seed, verbose=-1, n_jobs=1, learning_rate=0.05, num_leaves=31
        )
        grid = {"model__n_estimators": [300, 900]}

    steps: list[tuple[str, BaseEstimator]] = []
    if not is_binary:
        steps.append(("clean", FunctionTransformer(_replace_non_finite, feature_names_out="one-to-one")))
        # keep_empty_features: a descriptor that is NaN for every molecule would
        # otherwise be dropped here, shifting every column index after it. The SHAP
        # feature names are matched positionally, so that shift would quietly make
        # the interpretation name the wrong substructures.
        steps.append(("impute", SimpleImputer(strategy="median", keep_empty_features=True)))
    steps.append(("variance", VarianceThreshold(0.0)))
    if not is_binary:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))

    return Pipeline(steps), grid
