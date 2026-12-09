"""Probability calibration (isotonic & Platt) and reliability diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from scorecard.evaluation.metrics import compute_brier, compute_log_loss


def compute_calibration_slope_intercept(
    y_true_bad: np.ndarray, pd_pred: np.ndarray
) -> tuple[float, float]:
    """Fit logistic regression of y_bad on logit(pd_pred) to get (intercept, slope)."""
    p = np.clip(np.asarray(pd_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    x_logit = logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500)
    lr.fit(x_logit, np.asarray(y_true_bad, dtype=int))
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def compute_reliability_bins(
    y_true_bad: np.ndarray, pd_pred: np.ndarray, n_bins: int = 10
) -> list[dict[str, Any]]:
    """Compute decile reliability curve points (mean predicted PD vs observed bad rate)."""
    df = pd.DataFrame(
        {
            "bad": np.asarray(y_true_bad, dtype=int),
            "pd": np.asarray(pd_pred, dtype=float),
        }
    ).sort_values("pd", ascending=True, kind="mergesort")
    df["bin"] = pd.qcut(np.arange(len(df)), q=n_bins, labels=False) + 1
    rows: list[dict[str, Any]] = []
    for b, grp in df.groupby("bin", sort=True):
        rows.append(
            {
                "bin": int(b),
                "count": int(len(grp)),
                "mean_predicted_pd": round(float(grp["pd"].mean()), 6),
                "observed_bad_rate": round(float(grp["bad"].mean()), 6),
            }
        )
    return rows


def evaluate_calibration(y_true_bad: np.ndarray, pd_pred: np.ndarray) -> dict[str, Any]:
    """Compute summary calibration metrics and reliability bins."""
    intercept, slope = compute_calibration_slope_intercept(y_true_bad, pd_pred)
    return {
        "brier": round(compute_brier(y_true_bad, pd_pred), 6),
        "log_loss": round(compute_log_loss(y_true_bad, pd_pred), 6),
        "calibration_intercept": round(intercept, 4),
        "calibration_slope": round(slope, 4),
        "reliability_bins": compute_reliability_bins(y_true_bad, pd_pred),
    }


class ProbabilityCalibrator:
    """Wrapper supporting isotonic and Platt calibration fit on validation data only."""

    def __init__(self, method: str = "isotonic") -> None:
        self.method = method
        self.model: Any = None

    def fit(self, pd_valid: np.ndarray, y_bad_valid: np.ndarray) -> ProbabilityCalibrator:
        p = np.clip(np.asarray(pd_valid, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_bad_valid, dtype=int)
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
            iso.fit(p, y)
            self.model = iso
        elif self.method == "platt":
            lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500)
            lr.fit(logit(p).reshape(-1, 1), y)
            self.model = lr
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def transform(self, pd_pred: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Calibrator must be fitted before calling transform()")
        p = np.clip(np.asarray(pd_pred, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            return np.clip(self.model.predict(p), 1e-6, 1.0 - 1e-6)
        return np.clip(self.model.predict_proba(logit(p).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)


def fit_and_select_calibrator(
    pd_valid: np.ndarray,
    y_bad_valid: np.ndarray,
    pd_test: np.ndarray,
    y_bad_test: np.ndarray,
    artifacts_dir: Path | None = None,
) -> tuple[ProbabilityCalibrator, dict[str, Any]]:
    """Fit isotonic and Platt calibrators on validation, pick best, and report test metrics."""
    iso_cal = ProbabilityCalibrator("isotonic").fit(pd_valid, y_bad_valid)
    platt_cal = ProbabilityCalibrator("platt").fit(pd_valid, y_bad_valid)

    # Choose based on validation log_loss (since test is touched once for final reporting)
    iso_valid_ll = compute_log_loss(y_bad_valid, iso_cal.transform(pd_valid))
    platt_valid_ll = compute_log_loss(y_bad_valid, platt_cal.transform(pd_valid))
    chosen = iso_cal if iso_valid_ll <= platt_valid_ll else platt_cal

    pd_test_cal = chosen.transform(pd_test)
    report = {
        "chosen_method": chosen.method,
        "valid_before": evaluate_calibration(y_bad_valid, pd_valid),
        "valid_after": evaluate_calibration(y_bad_valid, chosen.transform(pd_valid)),
        "test_before": evaluate_calibration(y_bad_test, pd_test),
        "test_after": evaluate_calibration(y_bad_test, pd_test_cal),
    }

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(chosen, artifacts_dir / "calibrator.pkl")

    return chosen, report
