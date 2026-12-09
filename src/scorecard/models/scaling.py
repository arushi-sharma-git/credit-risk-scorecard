"""Points scaling for WoE logistic regression scorecards (odds-to-points)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from scorecard.features.binning import WoEBinner


@dataclass
class ScalingParams:
    """Parameters converting log-odds(good) into credit score points."""

    base_score: float
    base_odds: float
    pdo: float
    factor: float
    offset: float

    @classmethod
    def from_config(
        cls, base_score: float = 600.0, base_odds: float = 50.0, pdo: float = 20.0
    ) -> ScalingParams:
        factor = pdo / math.log(2.0)
        offset = base_score - factor * math.log(base_odds)
        return cls(
            base_score=base_score,
            base_odds=base_odds,
            pdo=pdo,
            factor=factor,
            offset=offset,
        )

    def logit_to_score(self, logit_good: float | np.ndarray) -> float | np.ndarray:
        """Convert ln(odds_good) to credit score."""
        return self.offset + self.factor * logit_good

    def score_to_odds(self, score: float | np.ndarray) -> float | np.ndarray:
        """Convert credit score back to good:bad odds."""
        return np.exp((np.asarray(score) - self.offset) / self.factor)

    def pd_to_score(self, pd_val: float | np.ndarray, eps: float = 1e-6) -> float | np.ndarray:
        """Convert probability of default (PD) to the same points scale."""
        p = np.clip(np.asarray(pd_val, dtype=float), eps, 1.0 - eps)
        logit_good = np.log((1.0 - p) / p)
        return self.offset + self.factor * logit_good

    def to_dict(self) -> dict[str, float]:
        return {
            "base_score": self.base_score,
            "base_odds": self.base_odds,
            "pdo": self.pdo,
            "factor": round(self.factor, 8),
            "offset": round(self.offset, 8),
        }


def build_points_table(
    binner: WoEBinner,
    features: list[str],
    intercept: float,
    coefficients: dict[str, float],
    scaling: ScalingParams,
) -> dict[str, list[dict[str, Any]]]:
    """Compute per-variable, per-bin points table."""
    n = len(features)
    if n == 0:
        raise ValueError("Cannot build points table with zero features")
    base_per_var = (scaling.offset + scaling.factor * intercept) / n

    points_table: dict[str, list[dict[str, Any]]] = {}
    for feat in features:
        fb = binner.feature_binners[feat]
        beta = coefficients[feat]
        rows: list[dict[str, Any]] = []
        for b in fb.bins:
            pts = scaling.factor * beta * b.woe + base_per_var
            rows.append(
                {
                    "bin_label": b.bin_label,
                    "lower": b.lower,
                    "upper": b.upper,
                    "categories": b.categories,
                    "includes_missing": b.includes_missing,
                    "is_missing_bin": b.is_missing_bin,
                    "count": b.count,
                    "bad_rate": b.bad_rate,
                    "woe": b.woe,
                    "iv_contribution": b.iv_contribution,
                    "points": float(pts),
                    "points_rounded": int(round(pts)),
                }
            )
        points_table[feat] = rows
    return points_table


def score_from_points_table(
    X_raw: pd.DataFrame,
    binner: WoEBinner,
    points_table: dict[str, list[dict[str, Any]]],
) -> np.ndarray:
    """Compute exact float score by summing per-bin points from the points table."""
    scores = np.zeros(len(X_raw), dtype=float)
    for feat, bin_rows in points_table.items():
        fb = binner.feature_binners[feat]
        col_series = X_raw[feat] if feat in X_raw.columns else pd.Series(np.nan, index=X_raw.index)
        woe_to_pts = {round(r["woe"], 6): float(r["points"]) for r in bin_rows}
        default_pt = float(bin_rows[0]["points"])
        woe_vals = fb.transform(col_series)
        feat_pts = woe_vals.map(lambda w, m=woe_to_pts, d=default_pt: m.get(round(float(w), 6), d))
        scores += feat_pts.to_numpy(dtype=float)
    return scores
