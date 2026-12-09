"""One command from a clean clone to every table and figure in the report.

Order of operations: run the full grid, pick the best model under the honest
(scaffold) protocol, then run the controls and the interpretation on that model.
Everything lands in `results/` as CSV plus PNG, and the notebooks only read those
files — they never recompute, so a figure in the report and a number in the table
can never disagree.
"""

from __future__ import annotations

import argparse
import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import plots
from src.checks import (
    grouped_learning_curve,
    max_similarity_to_train,
    performance_by_similarity,
    y_scrambling,
)
from src.config import load_config
from src.data import load_clean
from src.evaluate import calibration_table
from src.experiment import run_grid
from src.features import build_features, ecfp_matrix
from src.interpret import alert_enrichment, render_bit_examples, top_shap_bits
from src.models import build_estimator
from src.splits import make_split

TREE_MODELS = {"rf", "lgbm"}
HONEST_SPLIT = "scaffold"


def estimator_from_row(row, seed: int):
    """Rebuild the exact estimator a results row describes, tuned parameters included.

    Without this the downstream analysis (calibration, applicability domain, error
    table) would describe a default-parameter twin of the model whose score is in the
    table — close enough to look right, wrong enough to be misleading.
    """
    pipeline, _ = build_estimator(str(row["model"]), str(row["features"]), seed)
    raw = row.get("best_params") if hasattr(row, "get") else row["best_params"]
    params = ast.literal_eval(raw) if isinstance(raw, str) else (raw or {})
    if params:
        pipeline.set_params(**params)
    return pipeline


def _best_row(metrics: pd.DataFrame) -> pd.Series:
    """Best non-trivial model under the scaffold protocol."""
    candidates = metrics[(metrics["split"] == HONEST_SPLIT) & (metrics["model"] != "dummy")]
    if candidates.empty:
        candidates = metrics[metrics["model"] != "dummy"]
    if candidates.empty:
        candidates = metrics
    return candidates.sort_values("roc_auc", ascending=False).iloc[0]


def main_with_config(config: dict) -> None:
    started = time.time()
    results_dir = Path(config["results_dir"])
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = run_grid(config, out_path=results_dir / "metrics.csv")

    frame = load_clean(config)
    smiles = frame["smiles"].tolist()
    y = frame["y"].to_numpy()

    # A tiny committed summary so the deck (and any fresh clone) can print the
    # molecule count and positive rate without the gitignored processed table.
    pd.DataFrame(
        [{"n_molecules": len(frame), "positive_rate": float(frame["y"].mean())}]
    ).to_csv(results_dir / "dataset_summary.csv", index=False)

    # Structural alerts describe the data, not the model, so they need nothing fitted.
    alerts = alert_enrichment(frame)
    alerts.to_csv(results_dir / "alert_enrichment.csv", index=False)
    plots.plot_alert_enrichment(alerts, figures_dir / "alert_enrichment.png")

    plots.plot_split_comparison(metrics, figures_dir / "split_comparison.png")
    plots.plot_model_ranking(metrics, HONEST_SPLIT, figures_dir / "model_ranking.png")
    plots.plot_feature_comparison(metrics, HONEST_SPLIT, figures_dir / "feature_comparison.png")

    best = _best_row(metrics)
    model_name = str(best["model"])
    feature_kind = str(best["features"])
    print(f"\nbest under {HONEST_SPLIT}: {model_name} / {feature_kind} "
          f"ROC-AUC={best['roc_auc']:.3f}", flush=True)

    X, feature_names = build_features(smiles, feature_kind, config)
    train_idx, test_idx, groups = make_split(HONEST_SPLIT, smiles, y, config)

    fitted = estimator_from_row(best, config["seed"]).fit(X[train_idx], y[train_idx])
    y_score = fitted.predict_proba(X[test_idx])[:, 1]

    calibration = calibration_table(y[test_idx], y_score, n_bins=10)
    calibration.to_csv(results_dir / "calibration.csv", index=False)
    plots.plot_calibration(calibration, figures_dir / "calibration.png")

    # Applicability domain is measured on fingerprints regardless of what the model ate.
    X_binary = ecfp_matrix(smiles, config["ecfp"]["radius"], config["ecfp"]["n_bits"])
    similarity = max_similarity_to_train(X_binary[train_idx], X_binary[test_idx])
    domain = performance_by_similarity(y[test_idx], y_score, similarity, n_bins=4)
    domain.to_csv(results_dir / "applicability_domain.csv", index=False)
    plots.plot_similarity_vs_performance(domain, figures_dir / "applicability_domain.png")

    scrambled = y_scrambling(
        X, y, groups, train_idx, test_idx, model_name, feature_kind,
        n_repeats=10, seed=config["seed"],
    )
    scrambled.to_csv(results_dir / "y_scrambling.csv", index=False)
    plots.plot_y_scrambling(scrambled, float(best["roc_auc"]), figures_dir / "y_scrambling.png")

    curve = grouped_learning_curve(
        X, y, groups, train_idx, test_idx, model_name, feature_kind,
        fractions=[0.2, 0.4, 0.6, 0.8, 1.0], seed=config["seed"],
    )
    curve.to_csv(results_dir / "learning_curve.csv", index=False)
    plots.plot_learning_curve(curve, figures_dir / "learning_curve.png")

    _write_error_analysis(frame, test_idx, y_score, float(best["threshold"]), similarity, results_dir)

    if model_name in TREE_MODELS:
        _write_interpretation(fitted, X, train_idx, feature_names, smiles, config,
                              results_dir, figures_dir)

    print(f"\ntotal runtime: {(time.time() - started) / 60:.1f} min", flush=True)


def _write_error_analysis(
    frame: pd.DataFrame,
    test_idx: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    similarity: np.ndarray,
    results_dir: Path,
) -> None:
    """Every test molecule with its prediction, so errors can be looked at as chemistry."""
    out = frame.iloc[test_idx].copy().reset_index(drop=True)
    out["score"] = y_score
    out["predicted"] = (y_score >= threshold).astype(int)
    out["max_similarity_to_train"] = similarity
    out["outcome"] = np.select(
        [
            (out["y"] == 1) & (out["predicted"] == 1),
            (out["y"] == 0) & (out["predicted"] == 0),
            (out["y"] == 0) & (out["predicted"] == 1),
        ],
        ["TP", "TN", "FP"],
        default="FN",
    )
    out.to_csv(results_dir / "test_predictions.csv", index=False)


def _write_interpretation(
    fitted,
    X: np.ndarray,
    train_idx: np.ndarray,
    feature_names: list[str],
    smiles: list[str],
    config: dict,
    results_dir: Path,
    figures_dir: Path,
) -> None:
    """SHAP over the fitted tree model, with the top bits drawn as substructures."""
    model = fitted.named_steps["model"]
    kept = fitted.named_steps["variance"].get_support()
    kept_names = [n for n, keep in zip(feature_names, kept) if keep]
    X_kept = fitted[:-1].transform(X[train_idx])

    top = top_shap_bits(model, X_kept, kept_names, n=20)
    top.to_csv(results_dir / "shap_top_features.csv", index=False)
    plots.plot_shap_bits(top, figures_dir / "shap_top_features.png")

    drawn = []
    for name in top["feature"]:
        if not name.startswith("ecfp_"):
            continue
        bit = int(name.split("_")[1])
        try:
            path = render_bit_examples(
                smiles, bit, config["ecfp"]["radius"], config["ecfp"]["n_bits"],
                figures_dir / "bits" / f"{name}.png",
            )
        except ValueError:
            continue
        drawn.append({"feature": name, "image": str(path)})
        if len(drawn) >= 8:
            break
    pd.DataFrame(drawn).to_csv(results_dir / "shap_bit_images.csv", index=False)


def main(config_path: Path = Path("config.yaml")) -> None:
    main_with_config(load_config(config_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run every experiment and write all results.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    main(parser.parse_args().config)
