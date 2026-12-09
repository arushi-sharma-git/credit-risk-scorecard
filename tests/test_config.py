"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest

from scorecard.config import Settings, load_config


def test_load_default_config() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    assert cfg.seed == 42
    assert cfg.data.term_filter == 36
    assert cfg.split.train_years == [2012, 2013, 2014]
    assert cfg.scorecard.base_score == 600
    assert cfg.scorecard.base_odds == 50
    assert cfg.scorecard.pdo == 20


def test_invalid_split_overlap_raises() -> None:
    with pytest.raises(ValueError, match="overlap"):
        Settings.model_validate({"split": {"train_years": [2014, 2015], "valid_years": [2015]}})
