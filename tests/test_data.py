import pandas as pd

from src.data import clean_dataset, standardize_smiles


def test_standardize_strips_counterion():
    # Aniline hydrochloride and free aniline must collapse to one canonical string.
    assert standardize_smiles("Cl.Nc1ccccc1") == standardize_smiles("Nc1ccccc1")


def test_standardize_neutralizes_charge():
    assert standardize_smiles("CC(=O)[O-]") == standardize_smiles("CC(=O)O")


def test_standardize_returns_none_on_garbage():
    assert standardize_smiles("not_a_molecule") is None
    assert standardize_smiles("") is None


def test_clean_dataset_drops_duplicates_and_conflicts():
    raw = pd.DataFrame(
        {
            "Drug": ["c1ccccc1", "c1ccccc1", "CCO", "CCO", "Nc1ccccc1"],
            "Y": [1, 1, 0, 1, 1],
        }
    )
    clean, stats = clean_dataset(raw)
    # Benzene collapses to a single row; ethanol carries conflicting labels and is dropped.
    assert set(clean["smiles"]) == {"c1ccccc1", "Nc1ccccc1"}
    assert stats["n_raw"] == 5
    assert stats["n_duplicate"] == 1
    assert stats["n_conflicting"] == 2
    assert stats["n_final"] == 2
