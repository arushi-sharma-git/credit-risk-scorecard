"""Tests for points scaling mathematical identities and points table parity."""

import math

import numpy as np
import pandas as pd

from scorecard.config import Settings
from scorecard.features.binning import WoEBinner
from scorecard.models.scaling import ScalingParams, build_points_table, score_from_points_table


def test_scaling_identities() -> None:
    scaling = ScalingParams.from_config(base_score=600.0, base_odds=50.0, pdo=20.0)
    # Property (b): score of 600 corresponds to odds of 50:1
    assert math.isclose(float(scaling.score_to_odds(600.0)), 50.0, rel_tol=1e-9)
    # Property (c): adding 20 (PDO) to the score doubles the odds
    assert math.isclose(float(scaling.score_to_odds(620.0)), 100.0, rel_tol=1e-9)
    assert math.isclose(float(scaling.score_to_odds(580.0)), 25.0, rel_tol=1e-9)


def test_summed_points_equals_offset_plus_factor_logit() -> None:
    df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0] * 25,
            "x2": ["A", "B", "A", "B"] * 25,
        }
    )
    y = pd.Series([1, 1, 0, 0] * 25)
    binner = WoEBinner(Settings()).fit(df, y)
    X_woe = binner.transform(df)

    intercept = 1.15
    coefs = {"x1": 0.8, "x2": 0.6}
    scaling = ScalingParams.from_config(600.0, 50.0, 20.0)
    pt_table = build_points_table(binner, ["x1", "x2"], intercept, coefs, scaling)

    scores_summed = score_from_points_table(df, binner, pt_table)
    logit_good = intercept + coefs["x1"] * X_woe["x1"] + coefs["x2"] * X_woe["x2"]
    scores_formula = scaling.logit_to_score(logit_good.to_numpy())

    assert np.allclose(scores_summed, scores_formula, atol=1e-4)
