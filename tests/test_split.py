"""Tests for time-based splitting."""

import pandas as pd
import pytest

from scorecard.config import Settings
from scorecard.data.split import time_split


def test_time_split_no_overlap_and_ordering() -> None:
    cfg = Settings()
    df = pd.DataFrame(
        {
            "issue_d": [
                "Jan-2012",
                "Dec-2014",
                "Jan-2015",
                "Nov-2015",
                "Feb-2016",
                "Dec-2016",
                "Jan-2017",
            ],
            "bad": [0, 1, 0, 1, 0, 1, 0],
            "loan_amnt": [1000, 2000, 3000, 4000, 5000, 6000, 7000],
        }
    )
    train, valid, test, stats = time_split(df, cfg)
    assert len(train) == 2
    assert len(valid) == 2
    assert len(test) == 2
    assert stats["train"].max_date == "2014-12-01"
    assert stats["valid"].min_date == "2015-01-01"
    assert stats["test"].min_date == "2016-02-01"


def test_time_split_raises_on_empty_split() -> None:
    cfg = Settings()
    df = pd.DataFrame({"issue_d": ["Jan-2012", "Jan-2015"], "bad": [0, 1]})
    with pytest.raises(ValueError, match="Empty split"):
        time_split(df, cfg)
