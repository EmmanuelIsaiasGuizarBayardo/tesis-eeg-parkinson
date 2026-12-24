"""Comparación pareada de dos análisis sobre los mismos registros (descriptiva).

Que los IC de dos exactitudes se traslapen no prueba que no difieran: ambas se midieron
en las mismas personas. Aquí se remuestrean sujetos y se calcula la diferencia en cada
remuestreo. El IC es condicional a los modelos ya entrenados: no incluye la
variabilidad de volver a entrenarlos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tesis_eeg_parkinson.classification.evaluate import balanced_accuracy

TRANSFER_PAIRS = (
    ("32 a 14 canales", "v1_v1_lr_inter-epocx", "v1_v1_lr_inter-epocx_ch-emotiv"),
    ("14 canales a EPOC X", "v1_v1_lr_inter-epocx_ch-emotiv", "v1_epocx_lr_inter-v1"),
    ("32 canales a EPOC X", "v1_v1_lr_inter-epocx", "v1_epocx_lr_inter-v1"),
)


def paired_difference(
    a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 5000, seed: int = 28
) -> dict[str, float]:
    """Exactitud balanceada de ``b`` menos la de ``a``, con IC 95% por sujetos.

    Parameters
    ----------
    a, b : DataFrame
        Un renglón por registro, con ``recording``, ``subject``, ``y`` y ``proba``.
    """
    m = a.merge(b, on=["recording", "subject", "y"], suffixes=("_a", "_b"), validate="1:1")
    if not len(m) == len(a) == len(b):
        raise ValueError("Los dos análisis no tienen los mismos registros.")

    def diff(t: pd.DataFrame) -> float:
        y = t["y"].to_numpy()
        return balanced_accuracy(y, t["proba_b"].to_numpy()) - balanced_accuracy(
            y, t["proba_a"].to_numpy()
        )

    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in m.groupby("subject")}
    # Estratificado por grupo: cada remuestreo conserva cuántos sujetos hay de cada clase.
    strata: dict[tuple, list[str]] = {}
    for s, g in groups.items():
        strata.setdefault(tuple(sorted(g["y"])), []).append(s)
    boots = [
        diff(pd.concat([groups[s] for ss in strata.values() for s in rng.choice(ss, len(ss))]))
        for _ in range(n_boot)
    ]
    low, high = np.percentile(boots, (2.5, 97.5))
    return {"n": len(m), "diff": diff(m), "ci_low": float(low), "ci_high": float(high)}


def transfer_table(classification: Path, n_boot: int = 5000) -> pd.DataFrame:
    """Diferencias pareadas de la transferencia, por contraste; escribe ``transferencia.tsv``."""
    load = {
        name: pd.read_csv(
            classification / name / "recordings.tsv", sep="\t", dtype={"subject": str}
        )
        for name in {n for _, *pair in TRANSFER_PAIRS for n in pair}
    }
    rows = []
    for label, a, b in TRANSFER_PAIRS:
        for contrast, ta in load[a].groupby("contrast", sort=False):
            tb = load[b][load[b]["contrast"] == contrast]
            rows.append({"step": label, "contrast": contrast, **paired_difference(ta, tb, n_boot)})
    table = pd.DataFrame(rows)
    table.to_csv(classification / "transferencia.tsv", sep="\t", index=False)
    return table


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3] / "results" / "classification"
    print(transfer_table(root).round(3).to_string(index=False))
