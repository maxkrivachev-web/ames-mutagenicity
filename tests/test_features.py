import numpy as np
import pytest

from src.features import build_features, descriptor_matrix, ecfp_matrix, maccs_matrix

SMILES = ["c1ccccc1", "CCO", "Nc1ccccc1[N+](=O)[O-]"]
CFG = {"ecfp": {"radius": 2, "n_bits": 2048}}


def test_ecfp_shape_and_dtype():
    X = ecfp_matrix(SMILES, radius=2, n_bits=2048)
    assert X.shape == (3, 2048)
    assert set(np.unique(X)) <= {0, 1}


def test_ecfp_is_deterministic():
    assert np.array_equal(ecfp_matrix(SMILES, 2, 2048), ecfp_matrix(SMILES, 2, 2048))


def test_maccs_has_fixed_width():
    assert maccs_matrix(SMILES).shape == (3, 167)


def test_descriptor_matrix_has_named_columns_and_known_value():
    X, names = descriptor_matrix(["CCO"])
    assert X.shape[1] == len(names)
    assert abs(X[0, names.index("MolWt")] - 46.07) < 0.05


def test_combined_width_equals_sum_of_parts():
    X_e, _ = build_features(SMILES, "ecfp", CFG)
    X_d, _ = build_features(SMILES, "descriptors", CFG)
    X_c, names = build_features(SMILES, "ecfp+descriptors", CFG)
    assert X_c.shape[1] == X_e.shape[1] + X_d.shape[1] == len(names)


def test_build_features_rejects_unknown_kind():
    with pytest.raises(ValueError, match="nonsense"):
        build_features(SMILES, "nonsense", CFG)


# Review Focus 1: a molecule that cannot be parsed must not become a silent row of zeros,
# which is indistinguishable from a real molecule sharing no substructures.
def test_invalid_smiles_raises_instead_of_silently_zero():
    with pytest.raises(ValueError, match="not_a_molecule"):
        ecfp_matrix(["not_a_molecule"], radius=2, n_bits=2048)


def test_invalid_smiles_raises_in_every_representation():
    for fn in (maccs_matrix, descriptor_matrix):
        with pytest.raises(ValueError, match="not_a_molecule"):
            fn(["not_a_molecule"])
