"""Metrics, threshold selection, bootstrap intervals and calibration.

Two choices here carry most of the methodological weight.

*The threshold is not 0.5.* The costs are asymmetric: missing a mutagen in a
screening cascade is worse than flagging a harmless compound for one extra assay.
The operating point is therefore chosen deliberately — and on cross-validated
training predictions, never on the test set.

*Every reported number comes with a bootstrap interval.* Comparing models on the
third decimal of a point estimate is how studies manufacture conclusions out of
noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)

METRIC_NAMES: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "mcc",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "brier",
)


def classification_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """All reported metrics for one set of predictions.

    Sensitivity and specificity are reported separately rather than folded into
    accuracy, because the two error types are not interchangeable in toxicology.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "brier": float(brier_score_loss(y_true, y_score)),
    }


def _candidate_thresholds(y_score: np.ndarray) -> np.ndarray:
    unique = np.unique(np.asarray(y_score, dtype=float))
    if len(unique) == 1:
        return unique
    midpoints = (unique[:-1] + unique[1:]) / 2.0
    return np.concatenate([[unique[0] - 1e-9], midpoints, [unique[-1] + 1e-9]])


def select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    strategy: str = "max_mcc",
    target_sensitivity: float = 0.9,
) -> float:
    """Pick the operating point. Call this on validation predictions only."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    candidates = _candidate_thresholds(y_score)

    if strategy == "max_mcc":
        scores = [matthews_corrcoef(y_true, (y_score >= t).astype(int)) for t in candidates]
        return float(candidates[int(np.argmax(scores))])

    if strategy == "target_sensitivity":
        positives = y_true == 1
        # The highest threshold that still catches the required share of mutagens.
        viable = [
            t
            for t in candidates
            if positives.sum() and (y_score[positives] >= t).mean() >= target_sensitivity
        ]
        return float(max(viable)) if viable else float(candidates[0])

    raise ValueError(f"unknown threshold strategy: {strategy!r}")


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric: str,
    threshold: float = 0.5,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap interval for one metric, resampling the test set.

    Resampling is stratified so every replicate keeps both classes; a replicate that
    somehow still collapses to one class is skipped rather than scored.
    """
    if metric not in METRIC_NAMES:
        raise ValueError(f"unknown metric: {metric!r}")

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    index_by_class = [np.flatnonzero(y_true == label) for label in (0, 1)]

    values: list[float] = []
    for _ in range(n_resamples):
        picked = np.concatenate(
            [rng.choice(idx, size=len(idx), replace=True) for idx in index_by_class if len(idx)]
        )
        if len(np.unique(y_true[picked])) < 2:
            continue
        values.append(classification_metrics(y_true[picked], y_score[picked], threshold)[metric])

    if not values:
        return (float("nan"), float("nan"))
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


def calibration_table(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Predicted probability against observed frequency, bin by bin.

    A model that says "0.8" should be right about 80% of the time, otherwise the
    number cannot be used to prioritise anything.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    membership = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = membership == b
        rows.append(
            {
                "bin_center": float((edges[b] + edges[b + 1]) / 2),
                "mean_predicted": float(y_prob[mask].mean()) if mask.any() else float("nan"),
                "observed_rate": float(y_true[mask].mean()) if mask.any() else float("nan"),
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)
