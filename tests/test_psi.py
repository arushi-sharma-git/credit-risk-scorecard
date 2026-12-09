"""Tests for PSI drift monitoring calculations."""

import numpy as np
import pandas as pd

from scorecard.monitoring.psi import compute_categorical_psi, compute_numeric_psi


def test_psi_identical_distributions_near_zero() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(600, 40, size=5000)
    psi_val, _ = compute_numeric_psi(x, x, bins=10)
    assert psi_val < 1e-6


def test_psi_shifted_distribution_exceeds_alert_threshold() -> None:
    rng = np.random.default_rng(42)
    expected = rng.normal(600, 30, size=5000)
    shifted = rng.normal(650, 30, size=5000)
    psi_val, _ = compute_numeric_psi(expected, shifted, bins=10)
    assert psi_val > 0.25


def test_categorical_psi_shift() -> None:
    exp = pd.Series(["A"] * 800 + ["B"] * 200)
    act = pd.Series(["A"] * 200 + ["B"] * 800)
    psi_val, _ = compute_categorical_psi(exp, act)
    assert psi_val > 0.25
