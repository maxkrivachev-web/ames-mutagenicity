"""Three ways of turning a molecule into a vector, plus their combination.

The point of keeping all three is the comparison itself. ECFP encodes *local
substructures*; the RDKit descriptors encode *global physico-chemical properties*.
Mutagenicity is believed to be driven by reactive fragments (nitroaromatics,
aromatic amines, epoxides), so ECFP should win. If it does not, that is a finding
about the data, not a bug.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

FEATURE_KINDS: tuple[str, ...] = ("ecfp", "maccs", "descriptors", "ecfp+descriptors")

_DESCRIPTORS = list(Descriptors.descList)
DESCRIPTOR_NAMES: list[str] = [name for name, _ in _DESCRIPTORS]


def _to_mols(smiles: list[str]) -> list[Chem.Mol]:
    """Parse SMILES, refusing to continue on anything unreadable.

    These functions run on data that `src.data.clean_dataset` has already
    validated. Garbage arriving here means a bug upstream, and substituting a row
    of zeros would hide it behind a molecule that merely shares no substructures.
    """
    mols = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            raise ValueError(f"cannot parse SMILES: {smi!r}")
        mols.append(mol)
    return mols


def ecfp_matrix(smiles: list[str], radius: int, n_bits: int) -> np.ndarray:
    """Binary Morgan (ECFP) fingerprints, one row per molecule."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    mols = _to_mols(smiles)
    out = np.zeros((len(mols), n_bits), dtype=np.uint8)
    for i, mol in enumerate(mols):
        out[i] = generator.GetFingerprintAsNumPy(mol)
    return out


def maccs_matrix(smiles: list[str]) -> np.ndarray:
    """MACCS structural keys: 167 hand-written questions about a molecule.

    Kept because every bit has a human-readable meaning, which makes a linear model
    on MACCS the most directly interpretable baseline available.
    """
    mols = _to_mols(smiles)
    out = np.zeros((len(mols), 167), dtype=np.uint8)
    for i, mol in enumerate(mols):
        out[i] = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
    return out


def descriptor_matrix(smiles: list[str]) -> tuple[np.ndarray, list[str]]:
    """All 2D RDKit descriptors.

    NaN and inf are deliberately left in place: cleaning them is the pipeline's
    job (see `src.models`), so that it happens inside cross-validation rather than
    on the full dataset.
    """
    mols = _to_mols(smiles)
    out = np.full((len(mols), len(_DESCRIPTORS)), np.nan, dtype=np.float64)
    for i, mol in enumerate(mols):
        for j, (_, fn) in enumerate(_DESCRIPTORS):
            try:
                out[i, j] = fn(mol)
            except Exception:
                out[i, j] = np.nan
    return out, list(DESCRIPTOR_NAMES)


def tanimoto_similarity_matrix(
    X: np.ndarray, Y: np.ndarray | None = None, block: int = 1024
) -> np.ndarray:
    """Pairwise Tanimoto similarity between two sets of binary fingerprints.

    Computed as `|A and B| / |A or B|` via a matrix product, which is what makes
    nearest-neighbour search and the applicability-domain check affordable on this
    dataset: the naive pairwise loop over 7255 molecules is 26M Python calls.
    Two all-zero fingerprints are defined as similarity 1 (identical), matching the
    convention that an empty set equals an empty set.
    """
    Xf = np.asarray(X, dtype=np.float32)
    Yf = Xf if Y is None else np.asarray(Y, dtype=np.float32)
    x_counts = Xf.sum(axis=1)
    y_counts = Yf.sum(axis=1)

    out = np.empty((Xf.shape[0], Yf.shape[0]), dtype=np.float32)
    for start in range(0, Xf.shape[0], block):
        stop = min(start + block, Xf.shape[0])
        intersection = Xf[start:stop] @ Yf.T
        union = x_counts[start:stop, None] + y_counts[None, :] - intersection
        out[start:stop] = np.where(union > 0, intersection / np.where(union > 0, union, 1.0), 1.0)
    return out


def build_features(
    smiles: list[str], kind: str, config: dict
) -> tuple[np.ndarray, list[str]]:
    """Dispatch to one representation and return the matrix with named columns."""
    if kind not in FEATURE_KINDS:
        raise ValueError(f"unknown feature kind: {kind!r}; expected one of {FEATURE_KINDS}")

    radius = config["ecfp"]["radius"]
    n_bits = config["ecfp"]["n_bits"]

    if kind == "ecfp":
        X = ecfp_matrix(smiles, radius, n_bits)
        return X, [f"ecfp_{i}" for i in range(X.shape[1])]

    if kind == "maccs":
        X = maccs_matrix(smiles)
        return X, [f"maccs_{i}" for i in range(X.shape[1])]

    if kind == "descriptors":
        X, names = descriptor_matrix(smiles)
        return X, [f"desc_{n}" for n in names]

    X_ecfp = ecfp_matrix(smiles, radius, n_bits)
    X_desc, desc_names = descriptor_matrix(smiles)
    X = np.hstack([X_ecfp.astype(np.float64), X_desc])
    names = [f"ecfp_{i}" for i in range(X_ecfp.shape[1])] + [f"desc_{n}" for n in desc_names]
    return X, names
