"""Pruebas de la comparación pareada entre análisis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tesis_eeg_parkinson.classification.paired import paired_difference


def _table(correct: list[bool]) -> pd.DataFrame:
    y = np.repeat([0, 1], len(correct) // 2)
    proba = np.where(np.array(correct), y * 0.8 + 0.1, 0.9 - y * 0.8)
    ids = [f"s{i}" for i in range(y.size)]
    return pd.DataFrame({"recording": ids, "subject": ids, "y": y, "proba": proba})


def test_identical_analyses_have_zero_difference() -> None:
    t = _table([True, False] * 10)
    r = paired_difference(t, t, n_boot=100)
    assert r["diff"] == r["ci_low"] == r["ci_high"] == 0


def test_known_difference_and_sign() -> None:
    r = paired_difference(_table([True] * 20), _table([True, False] * 10), n_boot=500)
    assert r["diff"] == pytest.approx(-0.5)  # el segundo análisis es peor
    assert r["ci_low"] < -0.5 < r["ci_high"] < 0


def test_different_recordings_are_rejected() -> None:
    t = _table([True] * 10)
    with pytest.raises(ValueError, match="mismos registros"):
        paired_difference(t, t.iloc[1:])
