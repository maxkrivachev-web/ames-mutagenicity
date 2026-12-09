import numpy as np

from src.splits import (
    butina_groups,
    grouped_split,
    make_split,
    murcko_scaffold,
    random_split,
    scaffold_groups,
)

CFG = {
    "ecfp": {"radius": 2, "n_bits": 2048},
    "seed": 42,
    "splits": {
        "frac_train": 0.8,
        "butina_cutoff": 0.4,
        "acyclic_as_singletons": True,
    },
}


def test_murcko_scaffold_of_aspirin_is_benzene():
    assert murcko_scaffold("CC(=O)Oc1ccccc1C(=O)O") == "c1ccccc1"


def test_murcko_scaffold_of_acyclic_molecule_is_empty():
    assert murcko_scaffold("CCO") == ""


# Review Focus 2: a missing scaffold is not a shared scaffold. Lumping every acyclic
# molecule into one group would put 17% of this dataset in a single bucket.
def test_acyclic_molecules_are_separate_groups():
    g = scaffold_groups(["CCO", "CCCO", "CCCCO", "c1ccccc1"], acyclic_as_singletons=True)
    assert len(set(g[:3])) == 3


def test_acyclic_molecules_share_group_when_flag_off():
    g = scaffold_groups(["CCO", "CCCO", "CCCCO"], acyclic_as_singletons=False)
    assert len(set(g)) == 1


def test_same_scaffold_shares_group():
    g = scaffold_groups(["CC(=O)Oc1ccccc1C(=O)O", "Nc1ccccc1", "CCCCCCO"])
    assert g[0] == g[1]


def test_grouped_split_never_splits_a_group():
    groups = np.array([0, 0, 0, 1, 1, 2, 3, 4, 5, 6])
    tr, te = grouped_split(groups, frac_train=0.7, seed=42)
    assert set(groups[tr]).isdisjoint(set(groups[te]))
    assert len(tr) + len(te) == len(groups)
    assert set(tr.tolist()) | set(te.tolist()) == set(range(len(groups)))


# Review Focus 3: one group larger than the whole train quota must still yield
# two non-empty parts instead of looping or returning an empty test set.
def test_grouped_split_survives_oversized_group():
    groups = np.array([0] * 9 + [1])
    tr, te = grouped_split(groups, frac_train=0.8, seed=42)
    assert len(tr) > 0 and len(te) > 0


def test_random_split_preserves_class_balance():
    y = np.array([0] * 50 + [1] * 50)
    tr, te = random_split(y, frac_train=0.8, seed=42)
    assert abs(y[tr].mean() - y[te].mean()) < 0.05


def test_butina_groups_cluster_near_identical_molecules():
    g = butina_groups(
        ["CCCCCCCO", "CCCCCCCCO", "c1ccc2ccccc2c1"], cutoff=0.4, radius=2, n_bits=2048
    )
    assert g[0] == g[1] != g[2]


def test_make_split_returns_disjoint_indices_for_every_protocol():
    smiles = ["c1ccccc1", "Nc1ccccc1", "CCO", "CCCO", "c1ccc2ccccc2c1", "CC(=O)O"] * 5
    y = np.array([0, 1] * 15)
    for protocol in ("scaffold", "random", "butina"):
        tr, te, groups = make_split(protocol, smiles, y, CFG)
        assert set(tr.tolist()).isdisjoint(set(te.tolist()))
        assert len(groups) == len(smiles)
        assert len(tr) + len(te) == len(smiles)
