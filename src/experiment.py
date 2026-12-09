"""The experiment runner: nested, group-aware, test-set-blind.

The protocol in one paragraph. The test set is cut out once by `src.splits` and not
touched again until the very last line. Inside the training set, hyper-parameters
are chosen by GroupKFold cross-validation — grouped, because a plain KFold would
reintroduce exactly the analogue leakage the outer split removed. The decision
threshold is then chosen on out-of-fold predictions from that same training set.
Only after all of that does the fitted model see the test set, once, and every
reported metric carries a bootstrap interval.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict

from src.config import load_config
from src.data import load_clean
from src.evaluate import bootstrap_ci, classification_metrics, select_threshold
from src.features import build_features
from src.models import build_estimator
from src.splits import make_split


def cv_folds(
    groups: np.ndarray, train_idx: np.ndarray, n_splits: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train, validation) index pairs *in original dataset coordinates*.

    Exists so the protocol can be tested rather than asserted: no index outside
    `train_idx` is ever yielded, and no group spans a fold boundary.
    """
    train_idx = np.asarray(train_idx)
    splitter = GroupKFold(n_splits=n_splits)
    for inner_train, inner_val in splitter.split(train_idx, groups=groups[train_idx]):
        yield train_idx[inner_train], train_idx[inner_val]


def _effective_n_splits(groups: np.ndarray, train_idx: np.ndarray, wanted: int) -> int:
    """GroupKFold cannot make more folds than there are groups."""
    return max(2, min(wanted, len(np.unique(groups[train_idx]))))


def run_single(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    model_name: str,
    feature_kind: str,
    split_name: str,
    config: dict,
) -> dict:
    """Fit one (model, representation) pair under one split and score it once."""
    started = time.time()
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)

    # A one-class train or test set makes every metric below meaningless. Say so here,
    # rather than letting it surface as a solver error from inside a CV fold.
    for part, idx in (("training", train_idx), ("test", test_idx)):
        if len(np.unique(y[idx])) < 2:
            raise ValueError(
                f"the {part} set contains only one class; "
                f"split {split_name!r} cannot be evaluated"
            )

    pipeline, grid = build_estimator(model_name, feature_kind, config["seed"])
    n_splits = _effective_n_splits(groups, train_idx, config["cv"]["n_splits"])
    cv = GroupKFold(n_splits=n_splits)

    X_train, y_train, g_train = X[train_idx], y[train_idx], groups[train_idx]

    if grid:
        search = GridSearchCV(pipeline, grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=True)
        search.fit(X_train, y_train, groups=g_train)
        best = search.best_estimator_
        best_params = {k: v for k, v in search.best_params_.items()}
    else:
        best = pipeline.fit(X_train, y_train)
        best_params = {}

    # Operating point from out-of-fold predictions on the TRAINING set only.
    oof = cross_val_predict(
        best, X_train, y_train, groups=g_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold = select_threshold(
        y_train,
        oof,
        strategy=config["threshold"]["strategy"],
        target_sensitivity=config["threshold"]["target_sensitivity"],
    )

    # First and only look at the test set.
    y_score = best.predict_proba(X[test_idx])[:, 1]
    metrics = classification_metrics(y[test_idx], y_score, threshold=threshold)
    lo, hi = bootstrap_ci(
        y[test_idx],
        y_score,
        "roc_auc",
        threshold=threshold,
        n_resamples=config["bootstrap"]["n_resamples"],
        seed=config["seed"],
    )

    return {
        "split": split_name,
        "features": feature_kind,
        "model": model_name,
        **metrics,
        "roc_auc_lo": lo,
        "roc_auc_hi": hi,
        "threshold": threshold,
        "best_params": str(best_params),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "fit_seconds": round(time.time() - started, 1),
    }


def run_grid(config: dict, out_path: Path | None = None, resume: bool = True) -> pd.DataFrame:
    """Every split protocol x representation x model, written out as it goes.

    The full grid takes hours. Each finished cell is flushed to disk immediately and,
    with `resume`, a rerun picks up where the last one stopped instead of repeating
    work that is already on disk.
    """
    out_path = Path(out_path or Path(config["results_dir"]) / "metrics.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    done: set[tuple[str, str, str]] = set()
    if resume and out_path.exists():
        rows = pd.read_csv(out_path).to_dict("records")
        done = {(str(r["split"]), str(r["features"]), str(r["model"])) for r in rows}
        if done:
            print(f"resuming: {len(done)} cells already on disk", flush=True)

    frame = load_clean(config)
    smiles = frame["smiles"].tolist()
    y = frame["y"].to_numpy()

    for protocol in config["splits"]["protocols"]:
        pending = [
            (f, m)
            for f in config["feature_kinds"]
            for m in config["models"]
            if (protocol, f, m) not in done
        ]
        if not pending:
            continue
        train_idx, test_idx, groups = make_split(protocol, smiles, y, config)

        for feature_kind in config["feature_kinds"]:
            if not any(f == feature_kind for f, _ in pending):
                continue
            X, _ = build_features(smiles, feature_kind, config)
            for model_name in config["models"]:
                if (protocol, feature_kind, model_name) in done:
                    continue
                row = run_single(
                    X, y, groups, train_idx, test_idx, model_name, feature_kind, protocol, config
                )
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_path, index=False)
                print(
                    f"{protocol:9s} {feature_kind:17s} {model_name:13s} "
                    f"ROC-AUC={row['roc_auc']:.3f} "
                    f"[{row['roc_auc_lo']:.3f}, {row['roc_auc_hi']:.3f}] "
                    f"({row['fit_seconds']}s)",
                    flush=True,
                )
    return pd.DataFrame(rows)


def _smoke(config: dict) -> pd.DataFrame:
    """The plan's sanity check: Random Forest on ECFP, scaffold vs random split.

    Reference values from the exploratory run: scaffold 0.78-0.84, random 0.87-0.93.
    Anything outside those bands means a bug, not a breakthrough.
    """
    frame = load_clean(config)
    smiles = frame["smiles"].tolist()
    y = frame["y"].to_numpy()
    X, _ = build_features(smiles, "ecfp", config)

    rows = []
    for protocol in ("scaffold", "random"):
        train_idx, test_idx, groups = make_split(protocol, smiles, y, config)
        row = run_single(X, y, groups, train_idx, test_idx, "rf", "ecfp", protocol, config)
        rows.append(row)
        print(
            f"{protocol:9s} ROC-AUC={row['roc_auc']:.3f} "
            f"[{row['roc_auc_lo']:.3f}, {row['roc_auc_hi']:.3f}] "
            f"PR-AUC={row['pr_auc']:.3f} MCC={row['mcc']:.3f} ({row['fit_seconds']}s)",
            flush=True,
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Ames mutagenicity experiments.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--smoke", action="store_true", help="RF on ECFP, scaffold vs random only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    _smoke(cfg) if args.smoke else run_grid(cfg)
