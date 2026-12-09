"""Time-based out-of-time splitting with strict ordering assertions."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from scorecard.config import Settings
from scorecard.features.engineering import parse_flexible_date

logger = logging.getLogger(__name__)


@dataclass
class SplitStats:
    """Row count and class balance summary for a single split."""

    name: str
    rows: int
    bad_count: int
    good_count: int
    bad_rate: float
    min_date: str
    max_date: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rows": self.rows,
            "bad_count": self.bad_count,
            "good_count": self.good_count,
            "bad_rate": round(self.bad_rate, 6),
            "min_date": self.min_date,
            "max_date": self.max_date,
        }


def _compute_split_stats(name: str, df: pd.DataFrame, date_col: str, target_col: str) -> SplitStats:
    rows = len(df)
    bad_count = int(df[target_col].sum()) if rows > 0 and target_col in df.columns else 0
    good_count = rows - bad_count
    bad_rate = (bad_count / rows) if rows > 0 else 0.0
    dates = df[date_col].dropna()
    min_d = dates.min().strftime("%Y-%m-%d") if len(dates) > 0 else ""
    max_d = dates.max().strftime("%Y-%m-%d") if len(dates) > 0 else ""
    return SplitStats(
        name=name,
        rows=rows,
        bad_count=bad_count,
        good_count=good_count,
        bad_rate=bad_rate,
        min_date=min_d,
        max_date=max_d,
    )


def time_split(
    df: pd.DataFrame,
    cfg: Settings,
    issue_col: str = "issue_d",
    target_col: str = "bad",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, SplitStats]]:
    """Split dataframe by issue_d year into (train, valid, test) with strict assertions."""
    if "issue_d_parsed" in df.columns and pd.api.types.is_datetime64_any_dtype(
        df["issue_d_parsed"]
    ):
        dates = df["issue_d_parsed"]
    else:
        dates = parse_flexible_date(df[issue_col])

    work = df.copy()
    work["_issue_dt"] = dates
    work = work.loc[work["_issue_dt"].notna()].copy()
    years = work["_issue_dt"].dt.year

    train_mask = years.isin(cfg.split.train_years)
    valid_mask = years.isin(cfg.split.valid_years)
    test_mask = years.isin(cfg.split.test_years)

    # Assert disjoint masks
    assert not (train_mask & valid_mask).any(), "Train and valid masks overlap"
    assert not (train_mask & test_mask).any(), "Train and test masks overlap"
    assert not (valid_mask & test_mask).any(), "Valid and test masks overlap"

    train_df = work.loc[train_mask].copy()
    valid_df = work.loc[valid_mask].copy()
    test_df = work.loc[test_mask].copy()

    if len(train_df) == 0 or len(valid_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Empty split detected: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}"
        )

    assert (
        train_df["_issue_dt"].max() < valid_df["_issue_dt"].min()
    ), "Train max date must precede valid min date"
    assert (
        valid_df["_issue_dt"].max() < test_df["_issue_dt"].min()
    ), "Valid max date must precede test min date"

    stats = {
        "train": _compute_split_stats("train", train_df, "_issue_dt", target_col),
        "valid": _compute_split_stats("valid", valid_df, "_issue_dt", target_col),
        "test": _compute_split_stats("test", test_df, "_issue_dt", target_col),
    }

    for name, s in stats.items():
        logger.info(
            "Split %-5s: rows=%d, bad=%d (%.2f%%), dates=[%s .. %s]",
            name,
            s.rows,
            s.bad_count,
            s.bad_rate * 100,
            s.min_date,
            s.max_date,
        )

    train_df = train_df.drop(columns=["_issue_dt"])
    valid_df = valid_df.drop(columns=["_issue_dt"])
    test_df = test_df.drop(columns=["_issue_dt"])

    return train_df, valid_df, test_df, stats
