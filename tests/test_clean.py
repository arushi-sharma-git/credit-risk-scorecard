"""Tests for Cleaner train-only fitting and leakage guard."""

import pandas as pd

from scorecard.config import Settings
from scorecard.data.audit import LEAKAGE_BLACKLIST
from scorecard.data.clean import Cleaner, prepare_pre_split


def test_cleaner_fits_on_train_only() -> None:
    cfg = Settings()
    train = pd.DataFrame(
        {
            "annual_inc": [float(i * 1000) for i in range(1, 101)],
            "home_ownership": ["MORTGAGE"] * 99 + ["ANY"],
            "bad": [0, 1] * 50,
        }
    )
    # Extreme outlier and rare category only in valid/test should NOT alter train bounds
    valid = pd.DataFrame(
        {
            "annual_inc": [10_000_000.0, 50_000.0],
            "home_ownership": ["MORTGAGE", "BRAND_NEW_CAT"],
            "bad": [0, 1],
        }
    )
    cleaner = Cleaner(cfg).fit(train)
    train_lo, train_hi = cleaner.winsor_bounds["annual_inc"]
    assert train_hi < 100_000.0

    valid_clean = cleaner.transform(valid)
    assert valid_clean["annual_inc"].iloc[0] == train_hi
    assert valid_clean["home_ownership"].iloc[1] == "OTHER"


def test_leakage_guard_drops_blacklist_columns() -> None:
    cfg = Settings()
    df = pd.DataFrame(
        {
            "id": ["1", "2"],
            "term": [" 36 months", " 36 months"],
            "loan_amnt": [5000.0, 10000.0],
            "annual_inc": [50000.0, 60000.0],
            "installment": [150.0, 300.0],
            "issue_d": ["Jan-2014", "Feb-2014"],
            "earliest_cr_line": ["Jan-2005", "Jan-2006"],
            "total_pymnt": [5500.0, 11000.0],
            "recoveries": [0.0, 500.0],
            "grade": ["B", "C"],
            "int_rate": ["10.5%", "13.2%"],
            "hardship_flag": ["N", "Y"],
            "bad": [0, 1],
        }
    )
    cleaned = prepare_pre_split(df, cfg)
    for col in cleaned.columns:
        assert col not in LEAKAGE_BLACKLIST
        assert not col.startswith("hardship_")
        assert not col.startswith("settlement_")
    assert "grade" not in cleaned.columns
    assert "int_rate" not in cleaned.columns
