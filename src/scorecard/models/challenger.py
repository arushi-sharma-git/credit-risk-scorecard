"""LightGBM challenger model with monotonic constraints and hyperparameter search."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from scorecard.config import Settings
from scorecard.evaluation.metrics import compute_auc

logger = logging.getLogger(__name__)

# Domain-logical monotonic constraints: +1 increases default probability, -1 decreases it
DEFAULT_MONOTONE_DIRECTIONS: dict[str, int] = {
    "loan_amnt": 1,
    "installment": 1,
    "emp_length": -1,
    "annual_inc": -1,
    "dti": 1,
    "delinq_2yrs": 1,
    "inq_last_6mths": 1,
    "mths_since_last_delinq": -1,
    "mths_since_last_record": -1,
    "open_acc": 0,
    "pub_rec": 1,
    "revol_bal": 0,
    "revol_util": 1,
    "total_acc": -1,
    "mort_acc": -1,
    "pub_rec_bankruptcies": 1,
    "credit_history_months": -1,
    "loan_to_income": 1,
    "installment_to_income": 1,
    "int_rate": 1,
    "fico_avg": -1,
}


class ChallengerModel:
    """LightGBM binary classifier predicting bad (1) with optional monotonic constraints."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.booster: lgb.Booster | None = None
        self.features: list[str] = []
        self.categorical_features: list[str] = []
        self.category_levels: dict[str, list[str]] = {}
        self.monotone_constraints: dict[str, int] = {}
        self.best_params: dict[str, Any] = {}
        self.tuning_trials: list[dict[str, Any]] = []

    def _prepare_matrix(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        if fit:
            self.features = [c for c in df.columns if c != "bad"]
            self.categorical_features = [
                c for c in self.features if not pd.api.types.is_numeric_dtype(df[c])
            ]
            self.category_levels = {}
            for col in self.categorical_features:
                levels = sorted(df[col].dropna().astype(str).unique().tolist())
                if "OTHER" not in levels:
                    levels.append("OTHER")
                self.category_levels[col] = levels

        out = pd.DataFrame(index=df.index)
        for col in self.features:
            if col not in df.columns:
                series = pd.Series(np.nan, index=df.index)
            else:
                series = df[col]
            if col in self.categorical_features:
                levels = self.category_levels[col]
                s_str = series.astype("object")
                mask_na = series.isna()
                mapped = s_str.where(~mask_na, np.nan)
                valid_set = set(levels)
                mapped = mapped.map(
                    lambda v, vs=valid_set: v if pd.isna(v) or str(v) in vs else "OTHER"
                )
                out[col] = pd.Categorical(mapped, categories=levels)
            else:
                out[col] = pd.to_numeric(series, errors="coerce").astype("float64")
        return out

    def fit(
        self,
        train_df: pd.DataFrame,
        y_bad_train: pd.Series,
        valid_df: pd.DataFrame,
        y_bad_valid: pd.Series,
        use_monotone_constraints: bool = True,
        tune_hyperparams: bool = True,
    ) -> ChallengerModel:
        """Train LightGBM on cleaned raw features using validation early stopping."""
        X_train = self._prepare_matrix(train_df, fit=True)
        X_valid = self._prepare_matrix(valid_df, fit=False)
        y_tr = np.asarray(y_bad_train, dtype=int)
        y_va = np.asarray(y_bad_valid, dtype=int)

        # Build monotonic constraints list aligned with self.features
        configured_mc = self.cfg.monotone_constraints or DEFAULT_MONOTONE_DIRECTIONS
        self.monotone_constraints = {}
        mc_list: list[int] = []
        for col in self.features:
            if not use_monotone_constraints or col in self.categorical_features:
                mc_val = 0
            else:
                mc_val = int(configured_mc.get(col, DEFAULT_MONOTONE_DIRECTIONS.get(col, 0)))
            self.monotone_constraints[col] = mc_val
            mc_list.append(mc_val)

        if tune_hyperparams:
            candidate_grids = [
                {
                    "num_leaves": self.cfg.challenger.num_leaves,
                    "min_child_samples": self.cfg.challenger.min_child_samples,
                    "colsample_bytree": 0.85,
                    "subsample": 0.85,
                    "reg_alpha": 1.0,
                    "reg_lambda": 5.0,
                },
                {
                    "num_leaves": 15,
                    "min_child_samples": max(300, self.cfg.challenger.min_child_samples),
                    "colsample_bytree": 0.8,
                    "subsample": 0.8,
                    "reg_alpha": 2.0,
                    "reg_lambda": 10.0,
                },
                {
                    "num_leaves": 31,
                    "min_child_samples": 500,
                    "colsample_bytree": 0.7,
                    "subsample": 0.8,
                    "reg_alpha": 5.0,
                    "reg_lambda": 10.0,
                },
                {
                    "num_leaves": 63,
                    "min_child_samples": 500,
                    "colsample_bytree": 0.75,
                    "subsample": 0.85,
                    "reg_alpha": 2.0,
                    "reg_lambda": 5.0,
                },
            ]
        else:
            candidate_grids = [
                {
                    "num_leaves": self.cfg.challenger.num_leaves,
                    "min_child_samples": self.cfg.challenger.min_child_samples,
                    "colsample_bytree": 0.85,
                    "subsample": 0.85,
                    "reg_alpha": 1.0,
                    "reg_lambda": 5.0,
                }
            ]

        best_auc = -1.0
        best_booster: lgb.Booster | None = None
        best_params: dict[str, Any] = {}
        self.tuning_trials = []

        dtrain = lgb.Dataset(
            X_train,
            label=y_tr,
            categorical_feature=self.categorical_features,
            free_raw_data=False,
        )
        dvalid = lgb.Dataset(
            X_valid,
            label=y_va,
            categorical_feature=self.categorical_features,
            reference=dtrain,
            free_raw_data=False,
        )

        for idx, trial_params in enumerate(candidate_grids, start=1):
            params: dict[str, Any] = {
                "objective": "binary",
                "metric": "auc",
                "learning_rate": self.cfg.challenger.learning_rate,
                "subsample_freq": 1,
                "random_state": self.cfg.seed,
                "n_jobs": -1,
                "verbose": -1,
                **trial_params,
            }
            if use_monotone_constraints:
                params["monotone_constraints"] = mc_list

            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=self.cfg.challenger.n_estimators,
                valid_sets=[dvalid],
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=self.cfg.challenger.early_stopping_rounds,
                        verbose=False,
                    )
                ],
            )
            valid_preds = booster.predict(X_valid, num_iteration=booster.best_iteration)
            val_auc = compute_auc(y_va, valid_preds)
            self.tuning_trials.append(
                {
                    "trial": idx,
                    "params": trial_params,
                    "best_iteration": int(booster.best_iteration),
                    "valid_auc": round(val_auc, 6),
                }
            )
            logger.info(
                "Challenger trial %d (monotone=%s): valid_auc=%.5f at iter=%d",
                idx,
                use_monotone_constraints,
                val_auc,
                booster.best_iteration,
            )
            if val_auc > best_auc:
                best_auc = val_auc
                best_booster = booster
                best_params = params

        self.booster = best_booster
        self.best_params = best_params
        return self

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        """Predict probability of default (bad=1)."""
        if self.booster is None:
            raise RuntimeError("ChallengerModel must be fitted or loaded before predicting")
        X = self._prepare_matrix(df, fit=False)
        return np.asarray(
            self.booster.predict(X, num_iteration=self.booster.best_iteration), dtype=float
        )

    def prepare_features_for_shap(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return properly typed feature matrix matching the fitted LightGBM booster."""
        return self._prepare_matrix(df, fit=False)

    def save(self, artifacts_dir: Path) -> Path:
        if self.booster is None:
            raise RuntimeError("No trained booster to save")
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifacts_dir / "challenger.txt"
        self.booster.save_model(str(model_path), num_iteration=self.booster.best_iteration)

        meta = {
            "features": self.features,
            "categorical_features": self.categorical_features,
            "category_levels": self.category_levels,
            "monotone_constraints": self.monotone_constraints,
            "best_iteration": int(self.booster.best_iteration),
            "best_params": {
                k: v for k, v in self.best_params.items() if k != "monotone_constraints"
            },
            "tuning_trials": self.tuning_trials,
        }
        (artifacts_dir / "challenger_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return model_path

    @classmethod
    def load(cls, cfg: Settings, artifacts_dir: Path) -> ChallengerModel:
        model = cls(cfg)
        model.booster = lgb.Booster(model_file=str(artifacts_dir / "challenger.txt"))
        meta = json.loads((artifacts_dir / "challenger_meta.json").read_text(encoding="utf-8"))
        model.features = meta["features"]
        model.categorical_features = meta["categorical_features"]
        model.category_levels = meta["category_levels"]
        model.monotone_constraints = meta["monotone_constraints"]
        model.best_params = meta.get("best_params", {})
        model.tuning_trials = meta.get("tuning_trials", [])
        return model
