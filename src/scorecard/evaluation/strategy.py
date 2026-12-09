"""Cutoff strategy and score-band portfolio analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scorecard.config import Settings


def analyze_strategy(
    y_true_bad: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    cfg: Settings,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute approval-rate cutoffs and 10-band score distribution analysis on test set."""
    y = np.asarray(y_true_bad, dtype=int)
    sc = np.asarray(scores, dtype=float)
    total_count = len(y)
    total_bads = int(y.sum())
    baseline_bad_rate = float(y.mean()) if total_count > 0 else 0.0

    cutoffs: list[dict[str, Any]] = []
    for rate in cfg.strategy.target_approval_rates:
        # Approve top `rate` fraction (score >= cutoff)
        cutoff = float(np.quantile(sc, 1.0 - rate))
        approved_mask = sc >= cutoff
        rejected_mask = ~approved_mask

        app_n = int(approved_mask.sum())
        rej_n = int(rejected_mask.sum())
        app_bads = int(y[approved_mask].sum()) if app_n > 0 else 0
        rej_bads = int(y[rejected_mask].sum()) if rej_n > 0 else 0

        cutoffs.append(
            {
                "target_approval_rate": rate,
                "actual_approval_rate": round(app_n / max(total_count, 1), 4),
                "score_cutoff": round(cutoff, 2),
                "approved_count": app_n,
                "rejected_count": rej_n,
                "bad_rate_approved": round(app_bads / max(app_n, 1), 6),
                "bad_rate_rejected": round(rej_bads / max(rej_n, 1), 6) if rej_n > 0 else 0.0,
                "bads_avoided": rej_bads,
                "bads_avoided_pct": round(rej_bads / max(total_bads, 1), 4),
            }
        )

    # 10 score bands (deciles of score, lowest score to highest score)
    df = pd.DataFrame({"score": sc, "bad": y}).sort_values(
        "score", ascending=True, kind="mergesort"
    )
    df["band_id"] = pd.qcut(np.arange(len(df)), q=10, labels=False) + 1

    score_bands: list[dict[str, Any]] = []
    for band_id, grp in df.groupby("band_id", sort=True):
        cnt = int(len(grp))
        bads = int(grp["bad"].sum())
        score_bands.append(
            {
                "band": f"Band {int(band_id)}",
                "min_score": round(float(grp["score"].min()), 1),
                "max_score": round(float(grp["score"].max()), 1),
                "count": cnt,
                "share_of_total": round(cnt / max(total_count, 1), 4),
                "bad_count": bads,
                "good_count": cnt - bads,
                "bad_rate": round(bads / max(cnt, 1), 6),
            }
        )

    result = {
        "total_count": total_count,
        "baseline_bad_rate": round(baseline_bad_rate, 6),
        "cutoffs": cutoffs,
        "score_bands": score_bands,
    }

    if artifacts_dir is not None:
        reports_dir = artifacts_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "strategy.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result
