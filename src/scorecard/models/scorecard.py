"""WoE Logistic Regression scorecard model with coefficient sanity checks."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from scorecard.config import Settings
from scorecard.features.binning import WoEBinner
from scorecard.models.scaling import ScalingParams, build_points_table

logger = logging.getLogger(__name__)


class ScorecardModel:
    """Interpretable logistic regression scorecard fit on WoE features."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.features: list[str] = []
        self.intercept: float = 0.0
        self.coefficients: dict[str, float] = {}
        self.statsmodels_table: list[dict[str, Any]] = []
        self.fit_iterations: list[dict[str, Any]] = []
        self.scaling = ScalingParams.from_config(
            base_score=cfg.scorecard.base_score,
            base_odds=cfg.scorecard.base_odds,
            pdo=cfg.scorecard.pdo,
        )
        self.points_table: dict[str, list[dict[str, Any]]] = {}

    def fit(
        self,
        X_woe_train: pd.DataFrame,
        y_bad_train: pd.Series,
        binner: WoEBinner,
        selected_features: list[str],
    ) -> ScorecardModel:
        """Fit L2 logistic regression predicting good (1) vs bad (0) on WoE features.

        Iteratively removes any variable whose coefficient becomes <= 0 (sign reversal)
        due to residual collinearity and logs each refit iteration.
        """
        y_good = (1 - pd.Series(y_bad_train).astype(int)).to_numpy()
        active_features = list(selected_features)
        self.fit_iterations = []

        iteration = 0
        while active_features:
            iteration += 1
            X_mat = X_woe_train[active_features].to_numpy(dtype=float)
            lr = LogisticRegression(
                C=self.cfg.scorecard.regularization_C,
                solver="lbfgs",
                max_iter=1000,
                random_state=self.cfg.seed,
            )
            lr.fit(X_mat, y_good)
            coefs = {f: float(c) for f, c in zip(active_features, lr.coef_[0], strict=True)}
            intercept = float(lr.intercept_[0])

            non_positive = [f for f, c in coefs.items() if c <= 1e-5]
            self.fit_iterations.append(
                {
                    "iteration": iteration,
                    "features": list(active_features),
                    "intercept": round(intercept, 6),
                    "coefficients": {k: round(v, 6) for k, v in coefs.items()},
                    "dropped_non_positive": non_positive,
                }
            )
            if not non_positive:
                self.features = active_features
                self.intercept = intercept
                self.coefficients = coefs
                break

            worst = min(non_positive, key=lambda f: coefs[f])
            logger.warning(
                "Scorecard iteration %d: dropping '%s' (coef=%.6f <= 0)",
                iteration,
                worst,
                coefs[worst],
            )
            active_features.remove(worst)

        if not self.features:
            raise RuntimeError("All features were dropped due to non-positive coefficients")

        # Fit statsmodels Logit for standard errors and p-values
        X_sm = sm.add_constant(X_woe_train[self.features].astype(float), has_constant="add")
        self.statsmodels_table = []
        try:
            sm_res = sm.Logit(y_good, X_sm).fit(disp=False)
            for param_name in sm_res.params.index:
                self.statsmodels_table.append(
                    {
                        "variable": str(param_name),
                        "coef": round(float(sm_res.params[param_name]), 6),
                        "std_err": round(float(sm_res.bse[param_name]), 6),
                        "z_value": round(float(sm_res.tvalues[param_name]), 4),
                        "p_value": float(sm_res.pvalues[param_name]),
                    }
                )
        except Exception as exc:  # pragma: no cover - fallback for collinear synthetic tests
            logger.warning("statsmodels Logit failed (%s); falling back to sklearn coefs", exc)
            self.statsmodels_table.append(
                {
                    "variable": "const",
                    "coef": round(self.intercept, 6),
                    "std_err": None,
                    "z_value": None,
                    "p_value": None,
                }
            )
            for feat in self.features:
                self.statsmodels_table.append(
                    {
                        "variable": feat,
                        "coef": round(self.coefficients[feat], 6),
                        "std_err": None,
                        "z_value": None,
                        "p_value": None,
                    }
                )

        self.points_table = build_points_table(
            binner=binner,
            features=self.features,
            intercept=self.intercept,
            coefficients=self.coefficients,
            scaling=self.scaling,
        )
        return self

    def predict_logit_good(self, X_woe: pd.DataFrame) -> np.ndarray:
        """Compute ln(odds_good) = alpha + sum(beta_i * WoE_i)."""
        X_sub = X_woe[self.features].to_numpy(dtype=float)
        beta = np.array([self.coefficients[f] for f in self.features], dtype=float)
        return self.intercept + X_sub @ beta

    def predict_pd(self, X_woe: pd.DataFrame) -> np.ndarray:
        """Predict probability of default PD = 1 / (1 + exp(logit_good))."""
        logit_good = self.predict_logit_good(X_woe)
        return expit(-logit_good)

    def predict_score(self, X_woe: pd.DataFrame) -> np.ndarray:
        """Predict continuous credit score from WoE features."""
        logit_good = self.predict_logit_good(X_woe)
        return np.asarray(self.scaling.logit_to_score(logit_good), dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": "1.0.0",
            "features": self.features,
            "intercept": round(self.intercept, 8),
            "coefficients": {k: round(v, 8) for k, v in self.coefficients.items()},
            "scaling": self.scaling.to_dict(),
            "statsmodels_summary": self.statsmodels_table,
            "fit_iterations": self.fit_iterations,
            "points_table": self.points_table,
        }

    def save(self, artifacts_dir: Path) -> Path:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        out_path = artifacts_dir / "scorecard.json"
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, cfg: Settings, artifacts_dir: Path) -> ScorecardModel:
        in_path = artifacts_dir / "scorecard.json"
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        model = cls(cfg)
        model.features = payload["features"]
        model.intercept = float(payload["intercept"])
        model.coefficients = {k: float(v) for k, v in payload["coefficients"].items()}
        sc = payload["scaling"]
        model.scaling = ScalingParams.from_config(
            base_score=float(sc["base_score"]),
            base_odds=float(sc["base_odds"]),
            pdo=float(sc["pdo"]),
        )
        model.statsmodels_table = payload.get("statsmodels_summary", [])
        model.fit_iterations = payload.get("fit_iterations", [])
        model.points_table = payload["points_table"]
        return model
