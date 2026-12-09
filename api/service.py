"""Artifact loader and inference service reusing training preprocessing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from scorecard.config import Settings, load_config
from scorecard.data.clean import Cleaner
from scorecard.explain.reason_codes import ChallengerExplainer, scorecard_reason_codes
from scorecard.features.binning import WoEBinner
from scorecard.models.challenger import ChallengerModel
from scorecard.models.scorecard import ScorecardModel

ALLOWED_REPORTS: dict[str, tuple[str, ...]] = {
    "metrics": ("reports", "metrics.json"),
    "ks": ("reports", "ks.json"),
    "roc": ("reports", "roc.json"),
    "calibration": ("reports", "calibration.json"),
    "psi": ("reports", "psi.json"),
    "fairness": ("reports", "fairness.json"),
    "score_distribution": ("reports", "score_distribution.json"),
    "strategy": ("reports", "strategy.json"),
    "feature_selection": ("reports", "feature_selection.json"),
    "data_audit": ("reports", "data_audit.json"),
    "scorecard": ("scorecard.json",),
}


def score_to_risk_band(score: float) -> str:
    """Assign risk band A (lowest risk) through E (highest risk)."""
    if score >= 660:
        return "A"
    if score >= 620:
        return "B"
    if score >= 580:
        return "C"
    if score >= 540:
        return "D"
    return "E"


class ScorecardService:
    """Loads trained artifacts once and scores single or batch applicants."""

    def __init__(self, cfg: Settings, artifacts_dir: Path) -> None:
        required_files = [
            "cleaning_params.json",
            "binning_tables.json",
            "scorecard.json",
            "challenger.txt",
            "challenger_meta.json",
            "model_info.json",
        ]
        missing = [f for f in required_files if not (artifacts_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing required artifacts in {artifacts_dir}: {missing}. "
                "Run `make train` before starting the API."
            )

        self.cfg = cfg
        self.artifacts_dir = artifacts_dir
        self.cleaner = Cleaner.load(cfg, artifacts_dir)
        self.binner = WoEBinner.load(artifacts_dir, cfg=cfg)
        self.scorecard = ScorecardModel.load(cfg, artifacts_dir)
        self.challenger = ChallengerModel.load(cfg, artifacts_dir)
        self.challenger_explainer = ChallengerExplainer(
            self.challenger, factor=self.scorecard.scaling.factor
        )
        self.model_info: dict[str, Any] = json.loads(
            (artifacts_dir / "model_info.json").read_text(encoding="utf-8")
        )
        self.model_version: str = self.model_info.get("model_version", "1.0.0")

    @classmethod
    def from_env(cls) -> ScorecardService:
        config_path = Path(os.environ.get("SCORECARD_CONFIG", "config.yaml"))
        cfg = load_config(config_path)
        artifacts_override = os.environ.get("SCORECARD_ARTIFACTS_DIR")
        artifacts_dir = (
            Path(artifacts_override).resolve()
            if artifacts_override
            else cfg.resolve_path(cfg.paths.artifacts_dir)
        )
        return cls(cfg=cfg, artifacts_dir=artifacts_dir)

    def score_records(
        self,
        records: list[dict[str, Any]],
        model_type: Literal["scorecard", "challenger"] = "scorecard",
    ) -> list[dict[str, Any]]:
        """Preprocess applicant dicts with Cleaner and return score, PD, band, and reasons."""
        raw_df = pd.DataFrame(records)
        cleaned_df = self.cleaner.transform(raw_df, is_inference=True)

        if model_type == "scorecard":
            X_woe = self.binner.transform(cleaned_df, features=self.scorecard.features)
            pds = self.scorecard.predict_pd(X_woe)
            scores = self.scorecard.predict_score(X_woe)
            reasons_list = scorecard_reason_codes(cleaned_df, self.binner, self.scorecard, top_k=4)
        else:
            pds = self.challenger.predict_pd(cleaned_df)
            scores = self.scorecard.scaling.pd_to_score(pds)
            reasons_list = self.challenger_explainer.reason_codes(cleaned_df, top_k=4)

        responses: list[dict[str, Any]] = []
        for idx in range(len(records)):
            sc_float = float(scores[idx])
            pd_float = float(pds[idx])
            responses.append(
                {
                    "score": int(round(sc_float)),
                    "probability_of_default": round(pd_float, 6),
                    "risk_band": score_to_risk_band(sc_float),
                    "model": model_type,
                    "reason_codes": reasons_list[idx],
                    "model_version": self.model_version,
                }
            )
        return responses

    def get_report(self, name: str) -> dict[str, Any] | list[Any]:
        """Load a precomputed JSON report by canonical name."""
        if name not in ALLOWED_REPORTS:
            raise KeyError(f"Unknown report '{name}'")
        path = self.artifacts_dir.joinpath(*ALLOWED_REPORTS[name])
        if not path.exists():
            raise FileNotFoundError(f"Report file missing: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
