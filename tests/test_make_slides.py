"""The deck must build from committed results/ alone, without data/processed/."""

from pathlib import Path

import pandas as pd

from src.make_slides import _dataset_stats


def test_dataset_stats_read_committed_summary_without_processed_table(tmp_path: Path):
    pd.DataFrame([{"n_molecules": 7255, "positive_rate": 0.5446}]).to_csv(
        tmp_path / "dataset_summary.csv", index=False
    )
    config = {"data": {"processed_path": str(tmp_path / "missing" / "ames_clean.csv")}}

    n_molecules, positive_rate = _dataset_stats(config, tmp_path)

    assert n_molecules == 7255
    assert abs(positive_rate - 0.5446) < 1e-9


def test_dataset_stats_fall_back_to_processed_table(tmp_path: Path):
    processed = tmp_path / "ames_clean.csv"
    pd.DataFrame({"smiles": ["C", "CC", "CCC", "CCCC"], "y": [1, 1, 0, 0]}).to_csv(
        processed, index=False
    )
    config = {"data": {"processed_path": str(processed)}}

    n_molecules, positive_rate = _dataset_stats(config, tmp_path)

    assert (n_molecules, positive_rate) == (4, 0.5)
