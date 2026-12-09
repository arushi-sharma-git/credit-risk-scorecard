"""Configuration loader and Pydantic validation for config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class PathsConfig(BaseModel):
    """Filesystem paths for raw data, processed cache, and artifacts."""

    raw_data: Path = Path("data/raw/accepted_2007_to_2018Q4.csv")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")


class DataConfig(BaseModel):
    """Data filtering and cleaning parameters."""

    term_filter: int | None = 36
    max_missing_rate: float = Field(default=0.60, ge=0.0, le=1.0)
    rare_category_threshold: float = Field(default=0.005, ge=0.0, le=0.5)
    winsor_lower: float = Field(default=0.01, ge=0.0, lt=0.5)
    winsor_upper: float = Field(default=0.99, gt=0.5, le=1.0)

    @model_validator(mode="after")
    def check_winsor_bounds(self) -> DataConfig:
        if self.winsor_lower >= self.winsor_upper:
            raise ValueError("winsor_lower must be strictly less than winsor_upper")
        return self


class SplitConfig(BaseModel):
    """Out-of-time split year lists."""

    train_years: list[int] = Field(default_factory=lambda: [2012, 2013, 2014])
    valid_years: list[int] = Field(default_factory=lambda: [2015])
    test_years: list[int] = Field(default_factory=lambda: [2016])

    @model_validator(mode="after")
    def check_non_overlapping_and_ordered(self) -> SplitConfig:
        train_set, valid_set, test_set = (
            set(self.train_years),
            set(self.valid_years),
            set(self.test_years),
        )
        if train_set & valid_set or train_set & test_set or valid_set & test_set:
            raise ValueError("train_years, valid_years, and test_years must not overlap")
        if max(self.train_years) >= min(self.valid_years):
            raise ValueError("train_years must strictly precede valid_years")
        if max(self.valid_years) >= min(self.test_years):
            raise ValueError("valid_years must strictly precede test_years")
        return self


class FeaturesConfig(BaseModel):
    """Ablation feature toggles."""

    include_lc_grade: bool = False
    include_fico: bool = False


class BinningConfig(BaseModel):
    """WoE binning configuration."""

    max_prebins: int = Field(default=20, ge=2)
    min_bin_fraction: float = Field(default=0.05, gt=0.0, le=0.5)
    max_bins: int = Field(default=8, ge=2)
    enforce_monotonic: bool = True


class SelectionConfig(BaseModel):
    """Feature selection thresholds."""

    iv_min: float = Field(default=0.02, ge=0.0)
    iv_max_suspicious: float = Field(default=0.50, gt=0.0)
    corr_threshold: float = Field(default=0.70, gt=0.0, le=1.0)
    vif_max: float = Field(default=5.0, gt=1.0)


class ScorecardConfig(BaseModel):
    """Logistic regression and points scaling parameters."""

    base_score: float = 600.0
    base_odds: float = Field(default=50.0, gt=0.0)
    pdo: float = Field(default=20.0, gt=0.0)
    regularization_C: float = Field(default=1.0, gt=0.0)


class ChallengerConfig(BaseModel):
    """LightGBM challenger hyperparameters."""

    n_estimators: int = Field(default=2000, ge=10)
    learning_rate: float = Field(default=0.03, gt=0.0, le=1.0)
    early_stopping_rounds: int = Field(default=100, ge=1)
    num_leaves: int = Field(default=31, ge=2)
    min_child_samples: int = Field(default=200, ge=1)


class MonitoringConfig(BaseModel):
    """PSI monitoring thresholds."""

    psi_bins: int = Field(default=10, ge=2)
    psi_warn: float = Field(default=0.10, gt=0.0)
    psi_alert: float = Field(default=0.25, gt=0.0)


class StrategyConfig(BaseModel):
    """Approval rate targets for cutoff analysis."""

    target_approval_rates: list[float] = Field(default_factory=lambda: [0.5, 0.6, 0.7, 0.8, 0.9])


class Settings(BaseModel):
    """Top-level configuration loaded from config.yaml."""

    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    binning: BinningConfig = Field(default_factory=BinningConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    scorecard: ScorecardConfig = Field(default_factory=ScorecardConfig)
    challenger: ChallengerConfig = Field(default_factory=ChallengerConfig)
    monotone_constraints: dict[str, int] = Field(default_factory=dict)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    project_root: Path = Path(".")

    def resolve_path(self, path: Path) -> Path:
        """Resolve a relative config path against project_root."""
        return path if path.is_absolute() else (self.project_root / path).resolve()


def load_config(config_path: str | Path = "config.yaml") -> Settings:
    """Load and validate YAML configuration into a Settings instance."""
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    raw["project_root"] = cfg_path.parent
    return Settings.model_validate(raw)
