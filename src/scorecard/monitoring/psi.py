"""Population Stability Index (PSI) computation and drift monitoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scorecard.config import Settings


def _psi_from_shares(
    expected_pct: np.ndarray, actual_pct: np.ndarray, floor: float = 1e-4
) -> float:
    exp_c = np.maximum(np.asarray(expected_pct, dtype=float), floor)
    act_c = np.maximum(np.asarray(actual_pct, dtype=float), floor)
    return float(np.sum((act_c - exp_c) * np.log(act_c / exp_c)))


def compute_numeric_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
) -> tuple[float, dict[str, Any]]:
    """Compute PSI for numeric arrays using expected-distribution quantile edges."""
    exp_s = pd.to_numeric(pd.Series(expected), errors="coerce")
    act_s = pd.to_numeric(pd.Series(actual), errors="coerce")

    exp_non_na = exp_s.dropna().to_numpy(dtype=float)
    act_non_na = act_s.dropna().to_numpy(dtype=float)

    if len(exp_non_na) == 0:
        return 0.0, {"type": "numeric", "edges": [], "expected_shares": []}

    edges = np.unique(np.quantile(exp_non_na, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) <= 2:
        # Degenerate constant distribution
        inner_edges = np.array([], dtype=float)
    else:
        inner_edges = edges[1:-1]
    full_edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))

    exp_counts, _ = np.histogram(exp_non_na, bins=full_edges)
    act_counts, _ = np.histogram(act_non_na, bins=full_edges)

    # Include Missing share if either dataset has missing values
    exp_miss = int(exp_s.isna().sum())
    act_miss = int(act_s.isna().sum())
    if exp_miss > 0 or act_miss > 0:
        exp_counts = np.append(exp_counts, exp_miss)
        act_counts = np.append(act_counts, act_miss)

    exp_pct = exp_counts / max(len(exp_s), 1)
    act_pct = act_counts / max(len(act_s), 1)
    psi_val = _psi_from_shares(exp_pct, act_pct)

    ref = {
        "type": "numeric",
        "inner_edges": [round(float(x), 6) for x in inner_edges],
        "expected_shares": [round(float(x), 6) for x in exp_pct],
    }
    return psi_val, ref


def compute_categorical_psi(
    expected: pd.Series,
    actual: pd.Series,
) -> tuple[float, dict[str, Any]]:
    """Compute PSI for categorical series based on category shares."""
    exp_vals = expected.fillna("__MISSING__").astype(str)
    act_vals = actual.fillna("__MISSING__").astype(str)

    exp_vc = exp_vals.value_counts(normalize=True)
    act_vc = act_vals.value_counts(normalize=True)

    categories = sorted(set(exp_vc.index) | set(act_vc.index))
    exp_pct = np.array([float(exp_vc.get(c, 0.0)) for c in categories], dtype=float)
    act_pct = np.array([float(act_vc.get(c, 0.0)) for c in categories], dtype=float)

    psi_val = _psi_from_shares(exp_pct, act_pct)
    ref = {
        "type": "categorical",
        "categories": {str(k): round(float(v), 6) for k, v in exp_vc.items()},
    }
    return psi_val, ref


def classify_psi(psi_val: float, warn: float = 0.10, alert: float = 0.25) -> str:
    if psi_val >= alert:
        return "alert"
    if psi_val >= warn:
        return "warning"
    return "stable"


def compute_psi_report(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_scores: np.ndarray,
    valid_scores: np.ndarray,
    test_scores: np.ndarray,
    features: list[str],
    cfg: Settings,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute PSI for score and all model features across train->valid and train->test."""
    bins = cfg.monitoring.psi_bins
    warn = cfg.monitoring.psi_warn
    alert = cfg.monitoring.psi_alert

    psi_valid_score, ref_score = compute_numeric_psi(train_scores, valid_scores, bins=bins)
    psi_test_score, _ = compute_numeric_psi(train_scores, test_scores, bins=bins)

    reference: dict[str, Any] = {"score": ref_score}
    rows: list[dict[str, Any]] = [
        {
            "variable": "score",
            "type": "score",
            "psi_valid": round(psi_valid_score, 6),
            "status_valid": classify_psi(psi_valid_score, warn, alert),
            "psi_test": round(psi_test_score, 6),
            "status_test": classify_psi(psi_test_score, warn, alert),
        }
    ]

    for feat in features:
        is_num = pd.api.types.is_numeric_dtype(train_df[feat])
        if is_num:
            pv, ref_f = compute_numeric_psi(train_df[feat], valid_df[feat], bins=bins)
            pt, _ = compute_numeric_psi(train_df[feat], test_df[feat], bins=bins)
        else:
            pv, ref_f = compute_categorical_psi(train_df[feat], valid_df[feat])
            pt, _ = compute_categorical_psi(train_df[feat], test_df[feat])
        reference[feat] = ref_f
        rows.append(
            {
                "variable": feat,
                "type": "numeric" if is_num else "categorical",
                "psi_valid": round(pv, 6),
                "status_valid": classify_psi(pv, warn, alert),
                "psi_test": round(pt, 6),
                "status_test": classify_psi(pt, warn, alert),
            }
        )

    rows_sorted = [rows[0]] + sorted(rows[1:], key=lambda r: r["psi_test"], reverse=True)
    report = {
        "thresholds": {"warn": warn, "alert": alert, "bins": bins},
        "items": rows_sorted,
    }

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "psi_reference.json").write_text(
            json.dumps(reference, indent=2), encoding="utf-8"
        )
        reports_dir = artifacts_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "psi.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
