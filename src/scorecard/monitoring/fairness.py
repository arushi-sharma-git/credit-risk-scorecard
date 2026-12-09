"""Illustrative fairness and adverse-impact check using proxy groups."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FAIRNESS_LIMITATION_NOTE = (
    "Lending Club public loan data contains NO protected demographic attributes "
    "(such as race, gender, age, or national origin). This analysis uses available "
    "application proxies (addr_state, income bands, and credit-history length bands) "
    "at an illustrative 70% overall approval cutoff. Proxies are imperfect and cannot "
    "establish or rule out fair-lending compliance; results are strictly illustrative."
)


def _group_stats(
    df: pd.DataFrame, group_col: str, top_n: int | None = None
) -> list[dict[str, Any]]:
    work = df.copy()
    if top_n is not None:
        top_vals = set(work[group_col].value_counts().head(top_n).index)
        work[group_col] = work[group_col].where(work[group_col].isin(top_vals), "OTHER_STATES")

    agg = (
        work.groupby(group_col, observed=True)
        .agg(
            count=("approved", "count"),
            approval_rate=("approved", "mean"),
            observed_bad_rate=("bad", "mean"),
        )
        .reset_index()
    )
    max_app = float(agg["approval_rate"].max()) if len(agg) > 0 else 1.0
    rows: list[dict[str, Any]] = []
    for r in agg.sort_values("count", ascending=False).itertuples(index=False):
        air = float(r.approval_rate) / max(max_app, 1e-12)
        rows.append(
            {
                "group": str(getattr(r, group_col)),
                "count": int(r.count),
                "approval_rate": round(float(r.approval_rate), 4),
                "observed_bad_rate": round(float(r.observed_bad_rate), 4),
                "adverse_impact_ratio": round(air, 4),
                "below_80_pct_rule": bool(air < 0.80),
            }
        )
    return rows


def run_fairness_check(
    test_df: pd.DataFrame,
    scores_test: np.ndarray,
    target_approval_rate: float = 0.70,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute illustrative group approval rates and adverse impact ratios on test set."""
    sc = np.asarray(scores_test, dtype=float)
    cutoff = float(np.quantile(sc, 1.0 - target_approval_rate))
    approved = (sc >= cutoff).astype(int)

    work = pd.DataFrame(
        {
            "bad": np.asarray(test_df["bad"], dtype=int),
            "approved": approved,
            "addr_state": (
                test_df["addr_state"].fillna("Missing").astype(str)
                if "addr_state" in test_df.columns
                else "Unknown"
            ),
        }
    )

    if "annual_inc" in test_df.columns:
        inc = pd.to_numeric(test_df["annual_inc"], errors="coerce")
        work["income_band"] = pd.cut(
            inc,
            bins=[-np.inf, 40000, 65000, 100000, np.inf],
            labels=["<$40k", "$40k-$65k", "$65k-$100k", ">$100k"],
        ).astype(str)
    else:
        work["income_band"] = "Unknown"

    if "credit_history_months" in test_df.columns:
        ch = pd.to_numeric(test_df["credit_history_months"], errors="coerce")
        work["credit_history_band"] = pd.cut(
            ch,
            bins=[-np.inf, 84, 144, 240, np.inf],
            labels=["<7 yrs", "7-12 yrs", "12-20 yrs", "20+ yrs"],
        ).astype(str)
    else:
        work["credit_history_band"] = "Unknown"

    result = {
        "limitation_note": FAIRNESS_LIMITATION_NOTE,
        "has_protected_attributes": False,
        "target_approval_rate": target_approval_rate,
        "score_cutoff": round(cutoff, 2),
        "dimensions": {
            "addr_state_top10": _group_stats(work, "addr_state", top_n=10),
            "income_band": _group_stats(work, "income_band"),
            "credit_history_band": _group_stats(work, "credit_history_band"),
        },
    }

    if artifacts_dir is not None:
        reports_dir = artifacts_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "fairness.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result
