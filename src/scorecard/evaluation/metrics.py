"""Credit-risk evaluation metrics: AUC, Gini, KS, Brier, log loss, lift, ROC/KS curves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def compute_auc(y_true_bad: np.ndarray | pd.Series, pd_pred: np.ndarray | pd.Series) -> float:
    """Compute ROC AUC for binary bad (1) vs good (0)."""
    y = np.asarray(y_true_bad, dtype=int)
    p = np.asarray(pd_pred, dtype=float)
    return float(roc_auc_score(y, p))


def compute_gini(y_true_bad: np.ndarray | pd.Series, pd_pred: np.ndarray | pd.Series) -> float:
    """Compute Gini coefficient = 2 * AUC - 1."""
    return 2.0 * compute_auc(y_true_bad, pd_pred) - 1.0


def compute_ks(
    y_true_bad: np.ndarray | pd.Series,
    pd_pred: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series | None = None,
) -> tuple[float, float]:
    """Compute Kolmogorov-Smirnov statistic and the score/PD threshold where it occurs."""
    y = np.asarray(y_true_bad, dtype=int)
    p = np.asarray(pd_pred, dtype=float)
    n_bad = int((y == 1).sum())
    n_good = int((y == 0).sum())
    if n_bad == 0 or n_good == 0:
        raise ValueError("KS requires both bad (1) and good (0) observations")

    if scores is not None:
        key = np.asarray(scores, dtype=float)
        order = np.argsort(key, kind="mergesort")
    else:
        key = p
        order = np.argsort(-key, kind="mergesort")

    y_sorted = y[order]
    key_sorted = key[order]
    cum_bad = np.cumsum(y_sorted == 1) / n_bad
    cum_good = np.cumsum(y_sorted == 0) / n_good
    diff = np.abs(cum_bad - cum_good)
    max_idx = int(np.argmax(diff))
    return float(diff[max_idx]), float(key_sorted[max_idx])


def compute_brier(y_true_bad: np.ndarray | pd.Series, pd_pred: np.ndarray | pd.Series) -> float:
    """Compute Brier score loss."""
    y = np.asarray(y_true_bad, dtype=int)
    p = np.clip(np.asarray(pd_pred, dtype=float), 1e-12, 1.0 - 1e-12)
    return float(brier_score_loss(y, p))


def compute_log_loss(y_true_bad: np.ndarray | pd.Series, pd_pred: np.ndarray | pd.Series) -> float:
    """Compute binary log loss."""
    y = np.asarray(y_true_bad, dtype=int)
    p = np.clip(np.asarray(pd_pred, dtype=float), 1e-12, 1.0 - 1e-12)
    return float(log_loss(y, p))


def compute_all_metrics(
    y_true_bad: np.ndarray | pd.Series,
    pd_pred: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series | None = None,
) -> dict[str, float]:
    """Return dictionary of AUC, Gini, KS, KS threshold, Brier, and log loss."""
    auc_val = compute_auc(y_true_bad, pd_pred)
    ks_val, ks_at = compute_ks(y_true_bad, pd_pred, scores=scores)
    return {
        "auc": round(auc_val, 6),
        "gini": round(2.0 * auc_val - 1.0, 6),
        "ks": round(ks_val, 6),
        "ks_at_score": round(ks_at, 2),
        "brier": round(compute_brier(y_true_bad, pd_pred), 6),
        "log_loss": round(compute_log_loss(y_true_bad, pd_pred), 6),
    }


def compute_decile_lift(
    y_true_bad: np.ndarray | pd.Series,
    pd_pred: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute decile lift and cumulative bad capture ordered highest PD -> lowest PD."""
    df = pd.DataFrame(
        {
            "bad": np.asarray(y_true_bad, dtype=int),
            "pd": np.asarray(pd_pred, dtype=float),
        }
    ).sort_values("pd", ascending=False, kind="mergesort")
    df["decile"] = pd.qcut(np.arange(len(df)), q=n_bins, labels=False) + 1

    total_bad = max(int(df["bad"].sum()), 1)
    overall_bad_rate = float(df["bad"].mean())
    cum_bads = 0
    rows: list[dict[str, Any]] = []
    for dec, grp in df.groupby("decile", sort=True):
        cnt = len(grp)
        bads = int(grp["bad"].sum())
        cum_bads += bads
        bad_rate = bads / max(cnt, 1)
        rows.append(
            {
                "decile": int(dec),
                "count": cnt,
                "bad_count": bads,
                "bad_rate": round(bad_rate, 6),
                "avg_pd": round(float(grp["pd"].mean()), 6),
                "lift": round(bad_rate / max(overall_bad_rate, 1e-12), 4),
                "cum_bad_capture": round(cum_bads / total_bad, 6),
            }
        )
    return rows


def compute_roc_curve_points(
    y_true_bad: np.ndarray | pd.Series,
    pd_pred: np.ndarray | pd.Series,
    max_points: int = 120,
) -> list[dict[str, float]]:
    """Compute downsampled ROC curve points for JSON serialization."""
    fpr, tpr, _ = roc_curve(np.asarray(y_true_bad, dtype=int), np.asarray(pd_pred, dtype=float))
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]
    return [
        {"fpr": round(float(f), 5), "tpr": round(float(t), 5)}
        for f, t in zip(fpr, tpr, strict=True)
    ]


def compute_ks_curve_points(
    y_true_bad: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    n_points: int = 60,
) -> list[dict[str, float]]:
    """Compute cumulative good/bad curves across score grid for dashboard visualization."""
    y = np.asarray(y_true_bad, dtype=int)
    sc = np.asarray(scores, dtype=float)
    n_bad = max(int((y == 1).sum()), 1)
    n_good = max(int((y == 0).sum()), 1)

    grid = np.quantile(sc, np.linspace(0.0, 1.0, n_points))
    points: list[dict[str, float]] = []
    for s_val in grid:
        mask = sc <= s_val
        cum_bad = float((y[mask] == 1).sum() / n_bad)
        cum_good = float((y[mask] == 0).sum() / n_good)
        points.append(
            {
                "score": round(float(s_val), 2),
                "cum_bad": round(cum_bad, 5),
                "cum_good": round(cum_good, 5),
                "ks": round(abs(cum_bad - cum_good), 5),
            }
        )
    return points
