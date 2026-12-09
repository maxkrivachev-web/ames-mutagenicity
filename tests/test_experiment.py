import numpy as np

from src.experiment import cv_folds, run_single

TOY_CFG = {
    "seed": 42,
    "cv": {"n_splits": 3},
    "bootstrap": {"n_resamples": 50},
    "threshold": {"strategy": "max_mcc", "target_sensitivity": 0.9},
}


def toy_problem(seed: int = 0):
    """60 molecules in 20 groups of 3; the label is driven by the first two features."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (60, 12))
    y = ((X[:, 0] + X[:, 1]) > 0).astype(int)
    groups = np.repeat(np.arange(20), 3)
    train_idx = np.flatnonzero(groups < 14)
    test_idx = np.flatnonzero(groups >= 14)
    return X, y, groups, train_idx, test_idx


def test_run_single_returns_expected_schema():
    X, y, groups, tr, te = toy_problem()
    row = run_single(X, y, groups, tr, te, "logreg", "ecfp", "scaffold", TOY_CFG)
    assert {
        "model",
        "features",
        "split",
        "roc_auc",
        "roc_auc_lo",
        "roc_auc_hi",
        "pr_auc",
        "mcc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "brier",
        "threshold",
        "best_params",
        "fit_seconds",
        "n_train",
        "n_test",
    } <= set(row)
    assert row["n_train"] == len(tr) and row["n_test"] == len(te)
    assert row["roc_auc_lo"] <= row["roc_auc"] <= row["roc_auc_hi"]


def test_test_indices_never_enter_cross_validation():
    """The protocol claim, tested on our own fold generator rather than asserted."""
    X, y, groups, tr, te = toy_problem()
    seen: list[int] = []
    for cv_tr, cv_va in cv_folds(groups, tr, n_splits=3):
        seen.extend(cv_tr.tolist())
        seen.extend(cv_va.tolist())
    assert set(seen).isdisjoint(set(te.tolist()))
    assert set(seen) == set(tr.tolist())


def test_groups_do_not_leak_across_cv_folds():
    X, y, groups, tr, te = toy_problem()
    for cv_tr, cv_va in cv_folds(groups, tr, n_splits=3):
        assert set(groups[cv_tr].tolist()).isdisjoint(set(groups[cv_va].tolist()))


def test_threshold_does_not_depend_on_test_labels():
    """If the operating point were tuned on the test set, shuffling test labels
    would move it. It must not."""
    X, y, groups, tr, te = toy_problem()
    y_shuffled = y.copy()
    rng = np.random.default_rng(123)
    y_shuffled[te] = rng.permutation(y_shuffled[te])

    base = run_single(X, y, groups, tr, te, "logreg", "ecfp", "scaffold", TOY_CFG)
    shuffled = run_single(X, y_shuffled, groups, tr, te, "logreg", "ecfp", "scaffold", TOY_CFG)
    assert base["threshold"] == shuffled["threshold"]
    assert base["best_params"] == shuffled["best_params"]


def test_single_class_test_set_fails_loudly():
    """A split that leaves one class in the test set makes every metric meaningless.
    It must say so, not surface as a solver error from deep inside sklearn."""
    import pytest

    X, y, groups, tr, te = toy_problem()
    y_one_class = y.copy()
    y_one_class[te] = 0
    with pytest.raises(ValueError, match="one class"):
        run_single(X, y_one_class, groups, tr, te, "logreg", "ecfp", "scaffold", TOY_CFG)


def test_dummy_model_scores_around_chance():
    X, y, groups, tr, te = toy_problem()
    row = run_single(X, y, groups, tr, te, "dummy", "ecfp", "scaffold", TOY_CFG)
    assert abs(row["roc_auc"] - 0.5) < 1e-9
