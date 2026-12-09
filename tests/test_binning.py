"""Tests for WoEBinner WoE/IV math, monotonicity, missing, and unseen categories."""

import math

import numpy as np
import pandas as pd

from scorecard.config import Settings
from scorecard.features.binning import FeatureWoEBinner, WoEBinner


def test_woe_iv_hand_computed_categorical() -> None:
    # 2 categories, no smoothing needed (non-zero cells)
    # Cat A: 8 good, 2 bad (total_good=10, total_bad=10)
    #   %good = 0.8, %bad = 0.2 -> WoE = ln(4) = 1.386294, IV_A = 0.6 * ln(4)
    # Cat B: 2 good, 8 bad
    #   %good = 0.2, %bad = 0.8 -> WoE = ln(0.25) = -1.386294, IV_B = -0.6 * ln(0.25) = 0.6 * ln(4)
    s = pd.Series(["A"] * 10 + ["B"] * 10)
    y = pd.Series([0] * 8 + [1] * 2 + [0] * 2 + [1] * 8)

    fb = FeatureWoEBinner("cat", "categorical", min_bin_fraction=0.05).fit(s, y)
    expected_woe_a = math.log(0.8 / 0.2)
    expected_iv = 2 * 0.6 * expected_woe_a

    assert math.isclose(fb.total_iv, expected_iv, rel_tol=1e-5)
    transformed = fb.transform(pd.Series(["A", "B"]))
    assert math.isclose(transformed.iloc[0], expected_woe_a, rel_tol=1e-5)
    assert math.isclose(transformed.iloc[1], -expected_woe_a, rel_tol=1e-5)


def test_numeric_monotonic_enforcement() -> None:
    rng = np.random.default_rng(42)
    x = np.linspace(0, 100, 1000)
    # Higher x -> higher bad probability (monotonic decreasing WoE)
    prob_bad = 0.05 + 0.30 * (x / 100.0)
    y = (rng.random(1000) < prob_bad).astype(int)

    fb = FeatureWoEBinner(
        "num", "numeric", max_prebins=15, min_bin_fraction=0.05, max_bins=6, enforce_monotonic=True
    ).fit(pd.Series(x), pd.Series(y))

    non_missing_woes = [b.woe for b in fb.bins if not b.is_missing_bin]
    diffs = np.diff(non_missing_woes)
    assert np.all(diffs <= 1e-9) or np.all(diffs >= -1e-9)


def test_missing_and_unseen_category_handling() -> None:
    s = pd.Series(["RENT"] * 40 + ["MORTGAGE"] * 40 + [None] * 20)
    y = pd.Series([1] * 10 + [0] * 30 + [1] * 4 + [0] * 36 + [1] * 8 + [0] * 12)
    df = pd.DataFrame({"home_ownership": s})

    binner = WoEBinner(Settings()).fit(df, y)
    fb = binner.feature_binners["home_ownership"]
    assert any(b.is_missing_bin for b in fb.bins)

    out = binner.transform(pd.DataFrame({"home_ownership": [None, "BRAND_NEW_VALUE", "RENT"]}))
    assert not out["home_ownership"].isna().any()
    assert math.isclose(out["home_ownership"].iloc[0], fb.missing_woe, rel_tol=1e-6)
    assert math.isclose(out["home_ownership"].iloc[1], fb.fallback_woe, rel_tol=1e-6)
