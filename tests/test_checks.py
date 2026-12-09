import numpy as np

from src.checks import (
    grouped_learning_curve,
    max_similarity_to_train,
    performance_by_similarity,
    y_scrambling,
)

TOY_CFG = {
    "seed": 42,
    "cv": {"n_splits": 3},
    "bootstrap": {"n_resamples": 50},
    "threshold": {"strategy": "max_mcc", "target_sensitivity": 0.9},
}


def separable_toy_problem(seed: int = 0):
    """300 molecules in 100 groups; the label is a clean function of feature 0."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (300, 16))
    y = X[:, 0].copy()
    groups = np.repeat(np.arange(100), 3)
    train_idx = np.flatnonzero(groups < 75)
    test_idx = np.flatnonzero(groups >= 75)
    return X, y, groups, train_idx, test_idx


def test_similarity_of_set_to_itself_is_one():
    X = np.random.default_rng(0).integers(0, 2, (20, 32))
    assert np.allclose(max_similarity_to_train(X, X), 1.0)


def test_similarity_is_between_zero_and_one():
    rng = np.random.default_rng(0)
    s = max_similarity_to_train(rng.integers(0, 2, (30, 32)), rng.integers(0, 2, (10, 32)))
    assert ((s >= 0) & (s <= 1)).all()
    assert s.shape == (10,)


def test_y_scrambling_destroys_signal():
    X, y, groups, tr, te = separable_toy_problem()
    df = y_scrambling(X, y, groups, tr, te, "logreg", "ecfp", n_repeats=5, seed=42)
    assert len(df) == 5
    assert abs(df["roc_auc"].mean() - 0.5) < 0.15


def test_y_scrambling_leaves_test_labels_alone():
    """Scrambling is a control on the training signal, not a corruption of the test set."""
    X, y, groups, tr, te = separable_toy_problem()
    before = y.copy()
    y_scrambling(X, y, groups, tr, te, "logreg", "ecfp", n_repeats=2, seed=42)
    assert np.array_equal(y, before)


def test_performance_by_similarity_returns_one_row_per_bin():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.random(200)
    sim = rng.random(200)
    tab = performance_by_similarity(y, s, sim, n_bins=4)
    assert len(tab) == 4
    assert set(tab.columns) >= {"sim_low", "sim_high", "n", "roc_auc"}
    assert tab["n"].sum() == 200


def test_learning_curve_has_one_row_per_fraction_and_grows():
    X, y, groups, tr, te = separable_toy_problem()
    df = grouped_learning_curve(
        X, y, groups, tr, te, "logreg", "ecfp", fractions=[0.25, 0.5, 1.0], seed=42
    )
    assert len(df) == 3
    assert df["n_train"].is_monotonic_increasing
    assert set(df.columns) >= {"fraction", "n_train", "n_groups", "roc_auc"}
