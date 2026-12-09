import numpy as np
import pandas as pd

from src.interpret import (
    STRUCTURAL_ALERTS,
    alert_enrichment,
    match_alerts,
    render_bit_examples,
    top_shap_bits,
)


def test_aromatic_nitro_alert_matches_nitrobenzene_only():
    assert match_alerts("O=[N+]([O-])c1ccccc1")["aromatic_nitro"] is True
    assert match_alerts("c1ccccc1")["aromatic_nitro"] is False


def test_aliphatic_nitro_is_not_an_aromatic_nitro_alert():
    assert match_alerts("CC[N+](=O)[O-]")["aromatic_nitro"] is False


def test_aromatic_amine_alert():
    assert match_alerts("Nc1ccccc1")["aromatic_amine"] is True
    assert match_alerts("CCN")["aromatic_amine"] is False


def test_acetanilide_is_not_an_aromatic_amine():
    """An amide nitrogen is not a free aromatic amine; the SMARTS must exclude it."""
    assert match_alerts("CC(=O)Nc1ccccc1")["aromatic_amine"] is False


def test_epoxide_alert():
    assert match_alerts("C1OC1")["epoxide"] is True
    assert match_alerts("CCOCC")["epoxide"] is False


def test_match_alerts_covers_every_declared_alert():
    assert set(match_alerts("c1ccccc1")) == set(STRUCTURAL_ALERTS)


def test_alert_enrichment_reports_rate_difference():
    df = pd.DataFrame(
        {"smiles": ["O=[N+]([O-])c1ccccc1", "c1ccccc1", "CCO"], "y": [1, 0, 0]}
    )
    out = alert_enrichment(df)
    row = out.set_index("alert").loc["aromatic_nitro"]
    assert row["n_with_alert"] == 1
    assert row["positive_rate_with"] == 1.0
    assert row["positive_rate_without"] == 0.0


def fitted_lgbm_on_toy_ecfp():
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (120, 24))
    y = X[:, 3].copy()
    model = LGBMClassifier(n_estimators=40, verbose=-1, random_state=0).fit(X, y)
    return model, X, [f"ecfp_{i}" for i in range(24)]


def test_top_shap_bits_returns_sorted_frame():
    model, X, names = fitted_lgbm_on_toy_ecfp()
    tab = top_shap_bits(model, X, names, n=5)
    assert len(tab) == 5
    assert tab["mean_abs_shap"].is_monotonic_decreasing
    assert set(tab.columns) >= {"feature", "mean_abs_shap"}


def test_top_shap_bits_finds_the_driving_feature():
    model, X, names = fitted_lgbm_on_toy_ecfp()
    assert top_shap_bits(model, X, names, n=1)["feature"].iloc[0] == "ecfp_3"


def test_render_bit_examples_writes_a_png(tmp_path):
    import pytest

    from src.features import ecfp_matrix

    smiles = ["O=[N+]([O-])c1ccccc1", "Nc1ccccc1"]
    present_bit = int(np.flatnonzero(ecfp_matrix(smiles, 2, 2048)[0])[0])

    out = render_bit_examples(smiles, present_bit, 2, 2048, tmp_path / "bit.png")
    assert out.exists() and out.stat().st_size > 0

    with pytest.raises(ValueError):
        render_bit_examples(["CCO"], present_bit, 2, 2048, tmp_path / "missing.png")
