"""Tests for scorecard reason code generation."""

import numpy as np
import pandas as pd

from scorecard.config import Settings
from scorecard.explain.reason_codes import scorecard_reason_codes
from scorecard.features.binning import WoEBinner
from scorecard.models.scorecard import ScorecardModel


def test_reason_codes_top4_positive_sorted() -> None:
    rng = np.random.default_rng(42)
    n = 300
    dti = rng.uniform(5.0, 35.0, size=n)
    revol_util = rng.uniform(10.0, 95.0, size=n)
    annual_inc = rng.uniform(25000.0, 120000.0, size=n)
    inq_last_6mths = rng.integers(0, 5, size=n).astype(float)
    open_acc = rng.integers(3, 15, size=n).astype(float)
    logit_bad = -1.5 + 0.05 * dti + 0.02 * revol_util - 0.00002 * annual_inc + 0.3 * inq_last_6mths
    prob_bad = 1.0 / (1.0 + np.exp(-logit_bad))
    y = pd.Series((rng.random(n) < prob_bad).astype(int))
    df = pd.DataFrame(
        {
            "dti": dti,
            "revol_util": revol_util,
            "annual_inc": annual_inc,
            "inq_last_6mths": inq_last_6mths,
            "open_acc": open_acc,
        }
    )
    cfg = Settings()
    binner = WoEBinner(cfg).fit(df, y)
    X_woe = binner.transform(df)
    sc = ScorecardModel(cfg).fit(X_woe, y, binner, list(df.columns))

    # High-risk applicant (worst bins across all features)
    risky = pd.DataFrame(
        {
            "dti": [35.0],
            "revol_util": [90.0],
            "annual_inc": [25000.0],
            "inq_last_6mths": [4.0],
            "open_acc": [3.0],
        }
    )
    reasons = scorecard_reason_codes(risky, binner, sc, top_k=4)[0]
    assert 1 <= len(reasons) <= 4
    assert all(r["points_lost"] > 0 for r in reasons)
    pts = [r["points_lost"] for r in reasons]
    assert pts == sorted(pts, reverse=True)
