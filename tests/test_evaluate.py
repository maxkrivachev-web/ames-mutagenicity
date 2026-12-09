import numpy as np

from src.evaluate import (
    bootstrap_ci,
    calibration_table,
    classification_metrics,
    select_threshold,
)


def test_perfect_predictor_scores_one():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    m = classification_metrics(y, s, threshold=0.5)
    assert m["roc_auc"] == 1.0
    assert m["mcc"] == 1.0
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 1.0


def test_random_predictor_scores_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s = rng.random(2000)
    assert abs(classification_metrics(y, s)["roc_auc"] - 0.5) < 0.05


def test_metrics_expose_every_documented_key():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 100)
    s = rng.random(100)
    assert set(classification_metrics(y, s)) == {
        "roc_auc",
        "pr_auc",
        "mcc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "brier",
    }


def test_target_sensitivity_threshold_meets_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    s = rng.random(1000) * 0.5 + y * 0.3
    t = select_threshold(y, s, strategy="target_sensitivity", target_sensitivity=0.9)
    assert classification_metrics(y, s, threshold=t)["sensitivity"] >= 0.9


def test_max_mcc_threshold_beats_naive_half():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    # Scores deliberately live in [0, 0.4], so 0.5 would classify everything negative.
    s = rng.random(1000) * 0.2 + y * 0.2
    t = select_threshold(y, s, strategy="max_mcc")
    assert classification_metrics(y, s, threshold=t)["mcc"] > classification_metrics(
        y, s, threshold=0.5
    )["mcc"]


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.random(500) * 0.5 + y * 0.3
    point = classification_metrics(y, s)["roc_auc"]
    lo, hi = bootstrap_ci(y, s, "roc_auc", n_resamples=200, seed=42)
    assert lo <= point <= hi
    assert lo < hi


def test_bootstrap_ci_is_reproducible():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.random(300)
    assert bootstrap_ci(y, s, "roc_auc", n_resamples=100, seed=7) == bootstrap_ci(
        y, s, "roc_auc", n_resamples=100, seed=7
    )


def test_calibration_table_bins_sum_to_n():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    tab = calibration_table(y, p, n_bins=5)
    assert tab["count"].sum() == 300
    assert set(tab.columns) >= {"bin_center", "mean_predicted", "observed_rate", "count"}
