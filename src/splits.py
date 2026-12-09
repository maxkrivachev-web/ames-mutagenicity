"""Three ways of cutting the dataset into train and test.

Molecules in chemical databases are not independent samples: they arrive in series
built around a shared core. Split them at random and a close analogue of almost
every test molecule sits in the training set, so the model is scored on
recognition rather than generalisation. Grouping by Bemis-Murcko scaffold (or by
Butina similarity cluster) and keeping whole groups on one side is what makes the
estimate honest.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.features import ecfp_matrix, tanimoto_similarity_matrix

RDLogger.DisableLog("rdApp.*")


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold as canonical SMILES; empty string for acyclic molecules."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot parse SMILES: {smiles!r}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_groups(
    smiles: list[str], acyclic_as_singletons: bool = True
) -> np.ndarray:
    """Map each molecule to a scaffold group id.

    An acyclic molecule has no scaffold at all, which is not the same as sharing one.
    With `acyclic_as_singletons=True` each such molecule becomes its own group, so
    that 17% of this dataset does not collapse into a single bucket and ride into
    the training set together.
    """
    group_of_scaffold: dict[str, int] = {}
    out = np.empty(len(smiles), dtype=np.int64)
    next_id = 0
    for i, smi in enumerate(smiles):
        scaffold = murcko_scaffold(smi)
        if scaffold == "" and acyclic_as_singletons:
            out[i] = next_id
            next_id += 1
            continue
        if scaffold not in group_of_scaffold:
            group_of_scaffold[scaffold] = next_id
            next_id += 1
        out[i] = group_of_scaffold[scaffold]
    return out


def butina_groups(
    smiles: list[str], cutoff: float, radius: int, n_bits: int
) -> np.ndarray:
    """Taylor-Butina clustering on Tanimoto distance, as a second grouping protocol.

    Two molecules fall in the same cluster when their Tanimoto distance is below
    `cutoff`. Used to check that the scaffold-split conclusion is not an artefact of
    one particular way of grouping analogues.
    """
    X = ecfp_matrix(smiles, radius, n_bits)
    sim = tanimoto_similarity_matrix(X)
    is_neighbour = sim >= (1.0 - cutoff)

    order = np.argsort(-is_neighbour.sum(axis=1), kind="stable")
    out = np.full(len(smiles), -1, dtype=np.int64)
    next_id = 0
    for centroid in order:
        if out[centroid] != -1:
            continue
        members = np.flatnonzero(is_neighbour[centroid] & (out == -1))
        out[members] = next_id
        next_id += 1
    return out


def grouped_split(
    groups: np.ndarray, frac_train: float, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Split whole groups into train/test, largest group first.

    Deterministic by construction: groups are ordered by size and, on ties, by their
    first index. `seed` is accepted so the signature matches `random_split`, but a
    group split does not consume randomness — that is the point of it, since the
    reported gap between protocols must not move between runs.
    """
    members: dict[int, list[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(int(group), []).append(index)

    ordered = sorted(members.values(), key=lambda idx: (-len(idx), idx[0]))
    quota = int(frac_train * len(groups))

    train: list[int] = []
    test: list[int] = []
    for group_indices in ordered:
        if len(train) + len(group_indices) <= quota:
            train.extend(group_indices)
        else:
            test.extend(group_indices)

    # A single group bigger than the whole quota would otherwise leave one side empty.
    if not train or not test:
        source, target = (test, train) if not train else (train, test)
        smallest = min(members.values(), key=lambda idx: (len(idx), idx[0]))
        if set(smallest).issubset(source):
            for index in smallest:
                source.remove(index)
            target.extend(smallest)

    return np.array(sorted(train), dtype=np.int64), np.array(sorted(test), dtype=np.int64)


def random_split(
    y: np.ndarray, frac_train: float, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified random split. Kept only to measure how much it flatters the model."""
    rng = np.random.default_rng(seed)
    train: list[int] = []
    test: list[int] = []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        cut = int(round(frac_train * len(indices)))
        train.extend(indices[:cut].tolist())
        test.extend(indices[cut:].tolist())
    return np.array(sorted(train), dtype=np.int64), np.array(sorted(test), dtype=np.int64)


def make_split(
    protocol: str, smiles: list[str], y: np.ndarray, config: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx, groups) for one protocol.

    `groups` is always returned, including for the random protocol, so that callers
    can hand the same vector to GroupKFold regardless of how the split was made.
    """
    split_cfg = config["splits"]
    frac_train = split_cfg["frac_train"]
    seed = config["seed"]

    if protocol == "scaffold":
        groups = scaffold_groups(smiles, split_cfg["acyclic_as_singletons"])
        train_idx, test_idx = grouped_split(groups, frac_train, seed)
    elif protocol == "butina":
        groups = butina_groups(
            smiles,
            split_cfg["butina_cutoff"],
            config["ecfp"]["radius"],
            config["ecfp"]["n_bits"],
        )
        train_idx, test_idx = grouped_split(groups, frac_train, seed)
    elif protocol == "random":
        groups = np.arange(len(smiles), dtype=np.int64)
        train_idx, test_idx = random_split(np.asarray(y), frac_train, seed)
    else:
        raise ValueError(f"unknown split protocol: {protocol!r}")

    return train_idx, test_idx, groups
