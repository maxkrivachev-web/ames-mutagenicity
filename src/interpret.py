"""What the model learned, in chemical terms.

A test-set metric says a model works. It does not say it works *for the right
reason*. Two things are checked here.

First, the known structural alerts — the substructures toxicologists associate with
mutagenicity (Benigni-Bossa and related rule sets). If mutagens in this dataset are
enriched in aromatic nitro groups and aromatic amines, the chemistry is in the data
and a model has something real to find.

Second, SHAP attributions over fingerprint bits, mapped back to the substructures
those bits encode and drawn. A model that independently puts an aromatic nitro
group at the top of its attribution list has learned toxicology, not noise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# Substructures associated with mutagenicity in the toxicology literature.
# Used as an independent reference point, never as model input.
STRUCTURAL_ALERTS: dict[str, str] = {
    "aromatic_nitro": "[c][N+](=O)[O-]",
    "aromatic_amine": "[c][NX3;H1,H2;!$([NX3][CX3]=[OX1])]",
    "aromatic_azo": "[c][NX2]=[NX2][c]",
    "n_nitroso": "[NX3][NX2]=[OX1]",
    "epoxide": "[CX4]1[OX2][CX4]1",
    "aziridine": "[CX4]1[NX3][CX4]1",
    "alkyl_halide": "[CX4][Cl,Br,I]",
    "quinone": "[OX1]=[CX3]1[CX3]=[CX3][CX3](=[OX1])[CX3]=[CX3]1",
    "fused_aromatic_rings": "c1ccc2ccccc2c1",
}

_COMPILED_ALERTS = {name: Chem.MolFromSmarts(smarts) for name, smarts in STRUCTURAL_ALERTS.items()}


def match_alerts(smiles: str) -> dict[str, bool]:
    """Which structural alerts one molecule carries."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot parse SMILES: {smiles!r}")
    return {name: bool(mol.HasSubstructMatch(pattern)) for name, pattern in _COMPILED_ALERTS.items()}


def alert_enrichment(df: pd.DataFrame) -> pd.DataFrame:
    """Mutagen rate among molecules that carry each alert, against those that do not."""
    matches = pd.DataFrame([match_alerts(s) for s in df["smiles"]], index=df.index)
    y = df["y"].to_numpy()

    rows = []
    for name in STRUCTURAL_ALERTS:
        has_alert = matches[name].to_numpy()
        with_alert = y[has_alert]
        without_alert = y[~has_alert]
        rows.append(
            {
                "alert": name,
                "n_with_alert": int(has_alert.sum()),
                "n_without_alert": int((~has_alert).sum()),
                "positive_rate_with": float(with_alert.mean()) if len(with_alert) else np.nan,
                "positive_rate_without": float(without_alert.mean())
                if len(without_alert)
                else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out["enrichment"] = out["positive_rate_with"] - out["positive_rate_without"]
    return out.sort_values("enrichment", ascending=False, na_position="last").reset_index(drop=True)


def top_shap_bits(model, X: np.ndarray, feature_names: list[str], n: int = 20) -> pd.DataFrame:
    """Features ranked by mean absolute SHAP value, highest first."""
    import warnings

    import shap

    with warnings.catch_warnings():
        # SHAP warns that its LightGBM output shape changed between versions.
        # Both shapes are handled right below, so the warning is noise here.
        warnings.filterwarnings("ignore", message=".*output has changed.*")
        values = shap.TreeExplainer(model).shap_values(np.asarray(X))

    if isinstance(values, list):  # older SHAP: one array per class
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:  # newer SHAP: (samples, features, classes)
        values = values[:, :, -1]

    importance = np.abs(values).mean(axis=0)
    out = pd.DataFrame({"feature": feature_names, "mean_abs_shap": importance})
    return out.sort_values("mean_abs_shap", ascending=False).head(n).reset_index(drop=True)


def _bit_info(mol: Chem.Mol, radius: int, n_bits: int) -> dict:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    extra = rdFingerprintGenerator.AdditionalOutput()
    extra.AllocateBitInfoMap()
    generator.GetFingerprint(mol, additionalOutput=extra)
    return extra.GetBitInfoMap()


def render_bit_examples(
    smiles: list[str], bit: int, radius: int, n_bits: int, out_path: Path
) -> Path:
    """Draw the substructure one fingerprint bit stands for, from the first molecule that has it.

    This is what turns "feature 1813 matters" into a picture a chemist can argue with.
    """
    out_path = Path(out_path)
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        info = _bit_info(mol, radius, n_bits)
        if bit in info:
            # DrawMorganBit returns encoded PNG bytes when useSVG is False.
            png = Draw.DrawMorganBit(mol, bit, info, useSVG=False)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(png if isinstance(png, bytes) else png.data)
            return out_path
    raise ValueError(f"bit {bit} is not set in any of the {len(smiles)} molecules given")
