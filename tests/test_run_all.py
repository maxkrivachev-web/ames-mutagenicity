import pandas as pd

from src.run_all import main_with_config


RING_SYSTEMS = (
    "c1ccccc1",
    "c1ccc2ccccc2c1",
    "c1ccncc1",
    "c1ccoc1",
    "c1ccsc1",
    "C1CCCCC1",
    "c1ccc2ncccc2c1",
    "c1ccc2[nH]ccc2c1",
    "c1cncnc1",
    "c1ccc(-c2ccccc2)cc1",
)


def tiny_dataset() -> pd.DataFrame:
    """100 molecules over 10 distinct ring systems; a nitro group drives the label.

    Both classes appear within every scaffold group on purpose: a toy set where a
    whole group carries one label would make the grouped splits produce single-class
    folds, which is an artefact of the fixture rather than of the code under test.
    """
    rows = []
    for ring in RING_SYSTEMS:
        for k in range(1, 6):
            chain = "C" * k
            rows.append((f"{chain}{ring}", 0))
            rows.append((f"O=[N+]([O-]){chain}{ring}", 1))
    return pd.DataFrame(rows, columns=["smiles", "y"])


def tiny_config(tmp_path) -> dict:
    processed = tmp_path / "ames_tiny.csv"
    tiny_dataset().to_csv(processed, index=False)
    return {
        "seed": 42,
        "data": {"raw_dir": str(tmp_path / "raw"), "processed_path": str(processed)},
        "ecfp": {"radius": 2, "n_bits": 512},
        "feature_kinds": ["ecfp"],
        "splits": {
            "frac_train": 0.8,
            "protocols": ["scaffold", "random"],
            "butina_cutoff": 0.4,
            "acyclic_as_singletons": True,
        },
        "cv": {"n_splits": 3},
        "models": ["dummy", "logreg"],
        "bootstrap": {"n_resamples": 20},
        "threshold": {"strategy": "max_mcc", "target_sensitivity": 0.9},
        "results_dir": str(tmp_path),
    }


def test_downstream_model_uses_the_tuned_hyperparameters():
    """Calibration, applicability domain and the error table must describe the model
    whose score is in the results table — not an untuned twin of it."""
    from src.run_all import estimator_from_row

    row = {"model": "logreg", "features": "ecfp", "best_params": "{'model__C': 0.5}"}
    pipe = estimator_from_row(row, seed=42)
    assert pipe.named_steps["model"].C == 0.5


def test_estimator_from_row_handles_an_empty_grid():
    from src.run_all import estimator_from_row

    pipe = estimator_from_row({"model": "dummy", "features": "ecfp", "best_params": "{}"}, seed=42)
    assert pipe.named_steps["model"] is not None


def test_full_pipeline_runs_on_tiny_config(tmp_path):
    cfg = tiny_config(tmp_path)
    main_with_config(cfg)

    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == 4
    assert metrics["roc_auc"].between(0, 1).all()
    assert set(metrics["split"]) == {"scaffold", "random"}


def test_grid_resumes_instead_of_recomputing_finished_cells(tmp_path):
    """A two-hour grid must survive an interruption. Cells already in metrics.csv
    are kept as they are, not recomputed."""
    from src.experiment import run_grid

    cfg = tiny_config(tmp_path)
    out = tmp_path / "metrics.csv"

    first = run_grid(cfg, out_path=out)
    assert len(first) == 4

    # Mark one finished cell. If it survives the second run, that cell was skipped.
    marked = pd.read_csv(out)
    marked.loc[0, "roc_auc"] = 0.123456
    marked.to_csv(out, index=False)

    second = run_grid(cfg, out_path=out)
    assert len(second) == 4
    assert 0.123456 in set(second["roc_auc"])


def test_pipeline_writes_every_downstream_artefact(tmp_path):
    cfg = tiny_config(tmp_path)
    main_with_config(cfg)

    for name in (
        "metrics.csv",
        "alert_enrichment.csv",
        "y_scrambling.csv",
        "applicability_domain.csv",
        "learning_curve.csv",
        "calibration.csv",
    ):
        assert (tmp_path / name).exists(), f"missing {name}"
    assert any((tmp_path / "figures").glob("*.png"))
