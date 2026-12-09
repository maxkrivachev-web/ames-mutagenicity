"""Controls that separate a model which learned chemistry from one that learned noise.

Three of them:

*y-scrambling* — shuffle the training labels and refit. If performance does not
collapse to chance, the apparent signal was an artefact of having 2048 features and
5804 rows, and nothing in the results means anything. Standard practice in QSAR,
and the cheapest insurance there is.

*Applicability domain* — how similar is each test molecule to the nearest thing the
model was trained on, and does accuracy decay as that similarity drops. A model
that cannot say where it should not be trusted is not usable for screening; the
OECD QSAR validation principles ask for this explicitly.

*Learning curve over groups* — would more data help, or is the representation the
ceiling. Subsampling is by scaffold group, not by molecule: sampling molecules
would quietly put analogues of the held-out set back into training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.features import tanimoto_similarity_matrix
from src.models import build_estimator


def max_similarity_to_train(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Nearest-neighbour Tanimoto similarity of each test molecule to the training set."""
    similarity = tanimoto_similarity_matrix(
        np.asarray(X_test, dtype=np.float32), np.asarray(X_train, dtype=np.float32)
    )
    return similarity.max(axis=1).astype(float)


def performance_by_similarity(
    y_true: np.ndarray, y_score: np.ndarray, similarity: np.ndarray, n_bins: int = 4
) -> pd.DataFrame:
    """ROC-AUC within equal-sized bands of distance from the training set."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    similarity = np.asarray(similarity, dtype=float)

    order = np.argsort(similarity, kind="stable")
    rows = []
    for chunk in np.array_split(order, n_bins):
        in_bin = y_true[chunk]
        both_classes = len(np.unique(in_bin)) == 2
        rows.append(
            {
                "sim_low": float(similarity[chunk].min()),
                "sim_high": float(similarity[chunk].max()),
                "n": int(len(chunk)),
                "positive_rate": float(in_bin.mean()),
                "roc_auc": float(roc_auc_score(in_bin, y_score[chunk])) if both_classes else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _fit_default(X, y, model_name: str, feature_kind: str, seed: int):
    """Fit with default hyper-parameters.

    No grid search here on purpose: these controls are repeated many times, and the
    question they answer ("is there signal at all", "does more data help") does not
    hinge on the last bit of tuning.
    """
    pipeline, _ = build_estimator(model_name, feature_kind, seed)
    return pipeline.fit(X, y)


def y_scrambling(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    model_name: str,
    feature_kind: str,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Refit on permuted training labels; the test set is left untouched."""
    X = np.asarray(X)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)

    rows = []
    for repeat in range(n_repeats):
        y_train_shuffled = rng.permutation(y[train_idx])
        model = _fit_default(X[train_idx], y_train_shuffled, model_name, feature_kind, seed)
        score = model.predict_proba(X[test_idx])[:, 1]
        rows.append({"repeat": repeat, "roc_auc": float(roc_auc_score(y[test_idx], score))})
    return pd.DataFrame(rows)


def grouped_learning_curve(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    model_name: str,
    feature_kind: str,
    fractions: list[float],
    seed: int = 42,
) -> pd.DataFrame:
    """Performance against training-set size, subsampled by group."""
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)

    train_groups = np.unique(groups[train_idx])
    shuffled = rng.permutation(train_groups)

    rows = []
    for fraction in fractions:
        keep = shuffled[: max(2, int(round(fraction * len(shuffled))))]
        subset = train_idx[np.isin(groups[train_idx], keep)]
        if len(np.unique(y[subset])) < 2:
            continue
        model = _fit_default(X[subset], y[subset], model_name, feature_kind, seed)
        score = model.predict_proba(X[test_idx])[:, 1]
        rows.append(
            {
                "fraction": float(fraction),
                "n_train": int(len(subset)),
                "n_groups": int(len(keep)),
                "roc_auc": float(roc_auc_score(y[test_idx], score)),
            }
        )
    return pd.DataFrame(rows)
