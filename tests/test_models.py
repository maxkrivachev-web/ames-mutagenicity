import numpy as np
from scipy.spatial.distance import cdist

from src.models import MODEL_NAMES, build_estimator, tanimoto_distance


def test_tanimoto_distance_known_values():
    a = np.array([1, 1, 0, 0])
    b = np.array([1, 0, 0, 0])
    c = np.array([0, 0, 1, 1])
    assert tanimoto_distance(a, a) == 0.0
    assert abs(tanimoto_distance(a, b) - 0.5) < 1e-9
    assert tanimoto_distance(a, c) == 1.0


def test_tanimoto_distance_of_two_empty_fingerprints_is_zero():
    zeros = np.zeros(8)
    assert tanimoto_distance(zeros, zeros) == 0.0


def test_tanimoto_matches_scipy_jaccard_on_binary_data():
    """Pins the claim that Tanimoto distance on binary vectors is Jaccard distance."""
    rng = np.random.default_rng(0)
    A = rng.integers(0, 2, (12, 20))
    B = rng.integers(0, 2, (9, 20))
    ours = np.array([[tanimoto_distance(a, b) for b in B] for a in A])
    assert np.allclose(ours, cdist(A.astype(bool), B.astype(bool), metric="jaccard"))


def test_every_model_builds_and_fits_on_toy_data():
    X = np.random.default_rng(0).integers(0, 2, (40, 16))
    y = np.array([0, 1] * 20)
    for name in MODEL_NAMES:
        pipe, grid = build_estimator(name, "ecfp", seed=42)
        pipe.fit(X, y)
        assert pipe.predict_proba(X).shape == (40, 2)
        assert all(k.startswith("model__") for k in grid)


def test_knn_tanimoto_recovers_identical_training_molecules():
    X = np.eye(6, dtype=int)
    y = np.array([0, 0, 0, 1, 1, 1])
    pipe, _ = build_estimator("knn_tanimoto", "ecfp", seed=42)
    pipe.set_params(model__n_neighbors=1).fit(X, y)
    assert (pipe.predict(X) == y).all()


# Review Focus 4: RDKit descriptors legitimately produce NaN and inf on exotic
# structures. Without imputation inside the pipeline, StandardScaler poisons the
# whole column and training dies.
def test_descriptor_pipeline_imputes_and_scales():
    X = np.array([[1.0, 2.0], [np.nan, 3.0], [3.0, 4.0], [4.0, 5.0]])
    y = np.array([0, 1, 0, 1])
    pipe, _ = build_estimator("logreg", "descriptors", seed=42)
    pipe.fit(X, y)
    assert np.isfinite(pipe.predict_proba(X)).all()


def test_descriptor_pipeline_survives_infinities():
    X = np.array([[1.0, 2.0], [np.inf, 3.0], [3.0, 4.0], [4.0, 5.0]])
    y = np.array([0, 1, 0, 1])
    pipe, _ = build_estimator("logreg", "descriptors", seed=42)
    pipe.fit(X, y)
    assert np.isfinite(pipe.predict_proba(X)).all()


# Review Focus 5: a fingerprint bit that never fires has zero variance; it breaks
# scaling and pollutes the interpretation step with meaningless features.
def test_constant_column_is_dropped():
    X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [4.0, 7.0]])
    y = np.array([0, 1, 0, 1])
    pipe, _ = build_estimator("logreg", "descriptors", seed=42)
    pipe.fit(X, y)
    assert pipe.named_steps["variance"].get_support().sum() == 1


def test_all_nan_column_is_kept_so_feature_names_stay_aligned():
    """SimpleImputer drops all-NaN columns by default. That silently shifts every
    column index after it, and the SHAP feature names would then name the wrong
    substructures."""
    X = np.array([[1.0, np.nan, 3.0], [2.0, np.nan, 4.0], [3.0, np.nan, 9.0], [4.0, np.nan, 1.0]])
    y = np.array([0, 1, 0, 1])
    pipe, _ = build_estimator("logreg", "descriptors", seed=42)
    pipe.fit(X, y)
    assert pipe.named_steps["impute"].transform(X).shape[1] == 3
    assert pipe.named_steps["variance"].get_support().shape[0] == 3


def test_binary_pipeline_has_no_scaler():
    pipe, _ = build_estimator("logreg", "ecfp", seed=42)
    assert "scale" not in pipe.named_steps
    assert "variance" in pipe.named_steps
