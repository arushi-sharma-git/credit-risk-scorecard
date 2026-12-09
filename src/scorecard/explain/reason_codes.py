"""Per-applicant reason code generation for Scorecard and LightGBM Challenger."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from scorecard.features.binning import WoEBinner
from scorecard.models.challenger import ChallengerModel
from scorecard.models.scorecard import ScorecardModel

REASON_MAP: dict[str, str] = {
    "loan_amnt": "Loan amount relative to credit profile",
    "installment": "Monthly installment burden",
    "emp_length": "Limited employment tenure",
    "emp_length_missing": "Employment length not reported",
    "home_ownership": "Housing / home ownership status",
    "annual_inc": "Lower annual income relative to obligations",
    "verification_status": "Income verification status",
    "purpose": "Loan purpose risk category",
    "addr_state": "Geographic risk profile",
    "dti": "High debt-to-income ratio",
    "delinq_2yrs": "Recent delinquencies in past 2 years",
    "credit_history_months": "Short credit history length",
    "inq_last_6mths": "Recent credit inquiries in past 6 months",
    "mths_since_last_delinq": "Recent delinquency history",
    "mths_since_last_record": "Public record recency",
    "open_acc": "Number of open credit accounts",
    "pub_rec": "Derogatory public records on file",
    "revol_bal": "High total revolving balance",
    "revol_util": "High utilization of revolving credit",
    "total_acc": "Limited total credit accounts",
    "mort_acc": "Absence or low count of mortgage accounts",
    "pub_rec_bankruptcies": "Prior bankruptcy public record",
    "application_type": "Application type profile",
    "loan_to_income": "High loan amount relative to annual income",
    "installment_to_income": "High monthly payment relative to monthly income",
    "int_rate": "Elevated assigned interest rate",
    "grade": "Lending Club risk grade",
    "sub_grade": "Lending Club risk sub-grade",
    "fico_avg": "Lower bureau credit score range",
}


def get_reason_text(feature: str) -> str:
    return REASON_MAP.get(feature, f"Elevated risk contribution from {feature}")


def scorecard_reason_codes(
    applicant_df: pd.DataFrame,
    binner: WoEBinner,
    scorecard: ScorecardModel,
    top_k: int = 4,
) -> list[list[dict[str, Any]]]:
    """Compute top-k positive points-lost reason codes per row for the scorecard."""
    max_pts_per_feat: dict[str, float] = {
        feat: max(float(r["points"]) for r in rows) for feat, rows in scorecard.points_table.items()
    }
    woe_to_pts: dict[str, dict[float, float]] = {
        feat: {round(float(r["woe"]), 6): float(r["points"]) for r in rows}
        for feat, rows in scorecard.points_table.items()
    }

    # Compute per-feature points arrays
    per_feat_lost: dict[str, np.ndarray] = {}
    for feat in scorecard.features:
        fb = binner.feature_binners[feat]
        series = (
            applicant_df[feat]
            if feat in applicant_df.columns
            else pd.Series(np.nan, index=applicant_df.index)
        )
        woes = fb.transform(series)
        pts_map = woe_to_pts[feat]
        default_pt = scorecard.points_table[feat][0]["points"]
        app_pts = woes.map(
            lambda w, m=pts_map, d=default_pt: m.get(round(float(w), 6), d)
        ).to_numpy(dtype=float)
        per_feat_lost[feat] = max_pts_per_feat[feat] - app_pts

    results: list[list[dict[str, Any]]] = []
    n_rows = len(applicant_df)
    for row_idx in range(n_rows):
        reasons: list[dict[str, Any]] = []
        for feat in scorecard.features:
            lost = float(per_feat_lost[feat][row_idx])
            if lost > 1e-6:
                reasons.append(
                    {
                        "feature": feat,
                        "reason": get_reason_text(feat),
                        "points_lost": round(lost, 2),
                    }
                )
        reasons.sort(key=lambda r: r["points_lost"], reverse=True)
        results.append(reasons[:top_k])
    return results


class ChallengerExplainer:
    """Cached SHAP TreeExplainer for LightGBM challenger reason codes."""

    def __init__(self, challenger: ChallengerModel, factor: float = 28.8539) -> None:
        self.challenger = challenger
        self.factor = factor
        self.explainer = shap.TreeExplainer(challenger.booster)

    def reason_codes(
        self, applicant_df: pd.DataFrame, top_k: int = 4
    ) -> list[list[dict[str, Any]]]:
        """Compute top-k positive SHAP risk drivers expressed in score-point equivalents."""
        X_mat = self.challenger.prepare_features_for_shap(applicant_df)
        shap_vals = self.explainer.shap_values(X_mat)
        if isinstance(shap_vals, list):
            # Binary classifier list: index 1 is positive class (bad=1)
            arr = np.asarray(shap_vals[1], dtype=float)
        else:
            arr = np.asarray(shap_vals, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]

        results: list[list[dict[str, Any]]] = []
        for row_idx in range(len(X_mat)):
            reasons: list[dict[str, Any]] = []
            for col_idx, feat in enumerate(self.challenger.features):
                sv = float(arr[row_idx, col_idx])
                if sv > 1e-6:
                    # Positive SHAP toward default reduces score by factor * sv points
                    pts_equiv = sv * self.factor
                    reasons.append(
                        {
                            "feature": feat,
                            "reason": get_reason_text(feat),
                            "points_lost": round(pts_equiv, 2),
                        }
                    )
            reasons.sort(key=lambda r: r["points_lost"], reverse=True)
            results.append(reasons[:top_k])
        return results
