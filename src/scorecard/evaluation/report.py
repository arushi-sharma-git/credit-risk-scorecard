"""Generate JSON evaluation reports consumed by the API and React dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from scorecard.evaluation.metrics import (
    compute_decile_lift,
    compute_ks_curve_points,
    compute_roc_curve_points,
)


def build_score_distribution(
    y_true_bad: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 25,
) -> dict[str, Any]:
    """Compute overlaid histograms of good and bad applicants across credit score."""
    y = np.asarray(y_true_bad, dtype=int)
    sc = np.asarray(scores, dtype=float)
    lo = float(np.floor(np.quantile(sc, 0.002) / 10.0) * 10.0)
    hi = float(np.ceil(np.quantile(sc, 0.998) / 10.0) * 10.0)
    edges = np.linspace(lo, hi, n_bins + 1)

    good_counts, _ = np.histogram(sc[y == 0], bins=edges)
    bad_counts, _ = np.histogram(sc[y == 1], bins=edges)
    total_good = max(int((y == 0).sum()), 1)
    total_bad = max(int((y == 1).sum()), 1)

    bins: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        g_cnt = int(good_counts[i])
        b_cnt = int(bad_counts[i])
        bins.append(
            {
                "bin_start": round(float(edges[i]), 1),
                "bin_end": round(float(edges[i + 1]), 1),
                "label": f"{int(round(edges[i]))}-{int(round(edges[i + 1]))}",
                "good_count": g_cnt,
                "bad_count": b_cnt,
                "good_pct": round(g_cnt / total_good, 5),
                "bad_pct": round(b_cnt / total_bad, 5),
            }
        )
    return {"bins": bins}


def write_evaluation_reports(
    artifacts_dir: Path,
    metrics_payload: dict[str, Any],
    y_test: np.ndarray,
    sc_pd_test: np.ndarray,
    sc_scores_test: np.ndarray,
    ch_pd_test: np.ndarray,
    ch_scores_test: np.ndarray,
    calibration_report: dict[str, Any],
) -> None:
    """Write metrics.json, roc.json, ks.json, calibration.json, score_distribution.json."""
    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload["decile_lift"] = {
        "scorecard": compute_decile_lift(y_test, sc_pd_test),
        "challenger": compute_decile_lift(y_test, ch_pd_test),
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    roc_payload = {
        "scorecard": compute_roc_curve_points(y_test, sc_pd_test),
        "challenger": compute_roc_curve_points(y_test, ch_pd_test),
    }
    (reports_dir / "roc.json").write_text(json.dumps(roc_payload, indent=2), encoding="utf-8")

    ks_payload = {
        "scorecard": compute_ks_curve_points(y_test, sc_scores_test),
        "challenger": compute_ks_curve_points(y_test, ch_scores_test),
        "scorecard_ks": metrics_payload["scorecard"]["test"]["ks"],
        "scorecard_ks_at": metrics_payload["scorecard"]["test"]["ks_at_score"],
        "challenger_ks": metrics_payload["challenger"]["test"]["ks"],
        "challenger_ks_at": metrics_payload["challenger"]["test"]["ks_at_score"],
    }
    (reports_dir / "ks.json").write_text(json.dumps(ks_payload, indent=2), encoding="utf-8")

    (reports_dir / "calibration.json").write_text(
        json.dumps(calibration_report, indent=2), encoding="utf-8"
    )

    dist_payload = build_score_distribution(y_test, sc_scores_test)
    (reports_dir / "score_distribution.json").write_text(
        json.dumps(dist_payload, indent=2), encoding="utf-8"
    )
