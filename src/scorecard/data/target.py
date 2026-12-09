"""Target variable definition and resolution filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

BAD_STATUSES: set[str] = {
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
}

GOOD_STATUSES: set[str] = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}

UNRESOLVED_STATUSES: set[str] = {
    "Current",
    "Late (16-30 days)",
    "Late (31-120 days)",
    "In Grace Period",
    "Issued",
}


@dataclass
class TargetSummary:
    """Summary statistics from mapping loan_status to binary bad indicator."""

    total_rows: int
    resolved_rows: int
    dropped_unresolved_rows: int
    bad_count: int
    good_count: int
    bad_rate: float
    status_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "resolved_rows": self.resolved_rows,
            "dropped_unresolved_rows": self.dropped_unresolved_rows,
            "bad_count": self.bad_count,
            "good_count": self.good_count,
            "bad_rate": round(self.bad_rate, 6),
            "status_counts": self.status_counts,
        }


def map_target(
    df: pd.DataFrame, status_col: str = "loan_status", target_col: str = "bad"
) -> tuple[pd.DataFrame, TargetSummary]:
    """Filter to resolved loans and map loan_status to binary bad (1) vs good (0)."""
    if status_col not in df.columns:
        raise KeyError(f"Column '{status_col}' not found in dataframe")

    total_rows = len(df)
    status_series = df[status_col].fillna("Missing").astype(str)
    status_counts = {str(k): int(v) for k, v in status_series.value_counts().items()}

    is_bad = status_series.isin(BAD_STATUSES)
    is_good = status_series.isin(GOOD_STATUSES)
    resolved_mask = is_bad | is_good

    resolved_df = df.loc[resolved_mask].copy()
    resolved_df[target_col] = is_bad.loc[resolved_mask].astype("int8")

    bad_count = int(resolved_df[target_col].sum())
    resolved_rows = len(resolved_df)
    good_count = resolved_rows - bad_count
    bad_rate = (bad_count / resolved_rows) if resolved_rows > 0 else 0.0

    summary = TargetSummary(
        total_rows=total_rows,
        resolved_rows=resolved_rows,
        dropped_unresolved_rows=total_rows - resolved_rows,
        bad_count=bad_count,
        good_count=good_count,
        bad_rate=bad_rate,
        status_counts=status_counts,
    )
    return resolved_df, summary
