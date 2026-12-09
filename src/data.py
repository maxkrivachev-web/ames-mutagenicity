"""Download, standardize and de-duplicate the Ames mutagenicity dataset.

Source: Therapeutics Data Commons, ``single_pred.Tox`` dataset ``AMES``.
Primary reference: Xu C. et al., "In silico prediction of chemical Ames
mutagenicity", J. Chem. Inf. Model. 2012, 52(11):2840-2847, doi:10.1021/ci300400a.

Why standardization happens before splitting: it uses no labels and no
dataset-wide statistics, so it cannot leak. De-duplication must happen before
splitting, because the same molecule sitting in both train and test is the most
invisible form of leakage there is.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from src.config import load_config

RDLogger.DisableLog("rdApp.*")

_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def standardize_smiles(smiles: str) -> str | None:
    """Return a canonical SMILES for one molecule, or None if it cannot be read.

    Counter-ions and solvates are dropped (largest fragment wins) and charges are
    neutralized where chemistry allows, so that a hydrochloride salt and the free
    base collapse onto one feature vector instead of two.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        mol = _LARGEST_FRAGMENT.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardize, de-duplicate and resolve label conflicts.

    A structure recorded twice with the same label collapses to one row. A
    structure recorded twice with *different* labels is dropped entirely: it is a
    direct measurement of noise in the annotation, and guessing which record is
    right would be inventing data.

    Returns the clean frame (columns ``smiles``, ``y``) and a stats dict with keys
    ``n_raw``, ``n_unparsed``, ``n_duplicate``, ``n_conflicting``, ``n_final``.
    """
    n_raw = len(raw)
    frame = pd.DataFrame(
        {
            "smiles": [standardize_smiles(s) for s in raw["Drug"]],
            "y": raw["Y"].astype(int).to_numpy(),
        }
    )
    n_unparsed = int(frame["smiles"].isna().sum())
    frame = frame.dropna(subset=["smiles"])

    unique_labels = frame.groupby("smiles")["y"].nunique()
    conflicting = set(unique_labels[unique_labels > 1].index)

    conflict_rows = frame[frame["smiles"].isin(conflicting)]
    agreeing_rows = frame[~frame["smiles"].isin(conflicting)]

    clean = (
        agreeing_rows.drop_duplicates(subset=["smiles"])
        .sort_values("smiles", kind="stable")
        .reset_index(drop=True)
    )

    stats = {
        "n_raw": n_raw,
        "n_unparsed": n_unparsed,
        "n_duplicate": int(len(agreeing_rows) - len(clean)),
        "n_conflicting": int(len(conflict_rows)),
        "n_final": int(len(clean)),
    }
    return clean, stats


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, so a silent upstream data change cannot pass unnoticed."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw(raw_dir: Path) -> Path:
    """Fetch the raw TDC AMES table and store an unmodified copy."""
    from tdc.single_pred import Tox

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = Tox(name="AMES", path=str(raw_dir)).get_data()
    out = raw_dir / "ames_raw.csv"
    raw.to_csv(out, index=False)
    return out


def load_clean(config: dict) -> pd.DataFrame:
    """Return the analysis-ready frame, building it from the raw download if needed."""
    processed_path = Path(config["data"]["processed_path"])
    if processed_path.exists():
        return pd.read_csv(processed_path)

    raw_path = download_raw(Path(config["data"]["raw_dir"]))
    raw = pd.read_csv(raw_path)
    clean, stats = clean_dataset(raw)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(processed_path, index=False)

    print(f"raw file: {raw_path}")
    print(f"sha256:   {sha256_of(raw_path)}")
    for key, value in stats.items():
        print(f"{key:16s} {value}")
    print(f"positive rate:   {clean['y'].mean():.4f}")
    return clean


if __name__ == "__main__":
    load_clean(load_config())
