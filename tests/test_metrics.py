"""Tests for AUC, Gini, KS, Brier, and log loss evaluation metrics."""

import math

import numpy as np
from sklearn.metrics import roc_auc_score

from scorecard.evaluation.metrics import (
    compute_auc,
    compute_brier,
    compute_gini,
    compute_ks,
    compute_log_loss,
)


def test_auc_and_gini_match_sklearn() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    pd_pred = np.array([0.1, 0.2, 0.4, 0.3, 0.8, 0.9])
    expected_auc = float(roc_auc_score(y, pd_pred))

    assert math.isclose(compute_auc(y, pd_pred), expected_auc, rel_tol=1e-9)
    assert math.isclose(compute_gini(y, pd_pred), 2.0 * expected_auc - 1.0, rel_tol=1e-9)


def test_ks_perfect_separation() -> None:
    y = np.array([1, 1, 0, 0])
    scores = np.array([400.0, 450.0, 650.0, 700.0])
    pd_pred = np.array([0.8, 0.7, 0.1, 0.05])
    ks_val, ks_score = compute_ks(y, pd_pred, scores=scores)
    assert math.isclose(ks_val, 1.0, rel_tol=1e-9)
    assert ks_score == 450.0


def test_brier_and_log_loss() -> None:
    y = np.array([0, 1])
    pd_pred = np.array([0.2, 0.8])
    assert math.isclose(compute_brier(y, pd_pred), 0.04, rel_tol=1e-9)
    assert math.isclose(compute_log_loss(y, pd_pred), -math.log(0.8), rel_tol=1e-9)
