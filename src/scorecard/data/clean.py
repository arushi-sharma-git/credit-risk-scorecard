"""Data cleaning pipeline with train-only parameter fitting and audit logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scorecard.config import Settings
from scorecard.data.audit import LEAKAGE_BLACKLIST
from scorecard.features.engineering import apply_stateless_engineering, parse_term

logger = logging.getLogger(__name__)

HIGH_CARDINALITY_TEXT_COLS: list[str] = ["emp_title", "title", "desc", "zip_code"]
LC_GRADE_COLS: list[str] = ["grade", "sub_grade", "int_rate"]
FICO_RAW_COLS: list[str] = ["fico_range_low", "fico_range_high"]

# Meaningful missingness: null means "never had delinquency / public record"
MEANINGFUL_MISSING_COLS: set[str] = {"mths_since_last_delinq", "mths_since_last_record"}

CATEGORICAL_FEATURES: list[str] = [
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "application_type",
]

NUMERIC_WINSOR_CANDIDATES: list[str] = [
    "loan_amnt",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "credit_history_months",
    "loan_to_income",
    "installment_to_income",
    "int_rate",
    "fico_avg",
]


def prepare_pre_split(
    df: pd.DataFrame, cfg: Settings, cleaning_log: list[dict[str, Any]] | None = None
) -> pd.DataFrame:
    """Apply stateless pre-split cleaning: deduplication, term filter, leakage drop, parsing."""
    log = cleaning_log if cleaning_log is not None else []
    out = df.copy()

    # 1. Deduplicate on id
    if "id" in out.columns:
        before = len(out)
        non_null_mask = out["id"].notna()
        dup_mask = non_null_mask & out["id"].duplicated(keep="first")
        n_dups = int(dup_mask.sum())
        if n_dups > 0:
            out = out.loc[~dup_mask].copy()
        log.append(
            {
                "step": "deduplicate_id",
                "columns": ["id"],
                "rows_affected": n_dups,
                "reason": "Remove duplicate loan ids keeping first occurrence",
            }
        )
        logger.info("Deduplicated id: removed %d rows (from %d)", n_dups, before)

    # 2. Term filter (maturity bias mitigation)
    if cfg.data.term_filter is not None and "term" in out.columns:
        before = len(out)
        parsed_term = parse_term(out["term"])
        keep_mask = parsed_term == float(cfg.data.term_filter)
        dropped = int((~keep_mask).sum())
        out = out.loc[keep_mask].copy()
        out = out.drop(columns=["term"])
        log.append(
            {
                "step": "filter_term_and_drop_constant",
                "columns": ["term"],
                "rows_affected": dropped,
                "reason": (
                    f"Keep only {cfg.data.term_filter}-month loans to prevent maturity bias; "
                    "drop constant term column"
                ),
            }
        )

    # 3. Stateless feature engineering (string casts, dates, ratios)
    out = apply_stateless_engineering(out, include_fico=cfg.features.include_fico)
    log.append(
        {
            "step": "stateless_parsing_and_engineering",
            "columns": [
                "int_rate",
                "revol_util",
                "emp_length",
                "emp_length_missing",
                "credit_history_months",
                "loan_to_income",
                "installment_to_income",
            ],
            "rows_affected": len(out),
            "reason": "Cast percent/text fields, parse dates, derive financial ratios",
        }
    )

    # 4. Drop leakage blacklist & raw date/identifier columns (keep issue_d_parsed temporarily for split)
    cols_to_drop: list[str] = []
    for col in list(out.columns):
        if col in LEAKAGE_BLACKLIST or col.startswith("hardship_") or col.startswith("settlement_"):
            cols_to_drop.append(col)
        elif col in HIGH_CARDINALITY_TEXT_COLS:
            cols_to_drop.append(col)
        elif col in ("issue_d", "earliest_cr_line"):
            cols_to_drop.append(col)
        elif col in FICO_RAW_COLS:
            # Either averaged into fico_avg (if include_fico) or excluded
            cols_to_drop.append(col)
        elif not cfg.features.include_lc_grade and col in LC_GRADE_COLS:
            cols_to_drop.append(col)

    cols_to_drop = sorted(set(cols_to_drop))
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)
        log.append(
            {
                "step": "drop_leakage_text_and_disabled_ablations",
                "columns": cols_to_drop,
                "rows_affected": 0,
                "reason": (
                    "Exclude post-origination leakage, identifiers, high-cardinality text, "
                    "raw date strings, and disabled ablation features"
                ),
            }
        )

    return out


class Cleaner:
    """Stateful cleaner fit exclusively on training data and reused at inference."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.dropped_high_missing_cols: list[str] = []
        self.winsor_bounds: dict[str, tuple[float, float]] = {}
        self.kept_categories: dict[str, list[str]] = {}
        self.feature_columns: list[str] = []
        self.cleaning_log: list[dict[str, Any]] = []
        self.is_fitted: bool = False

    def fit(
        self, train_df: pd.DataFrame, log_prefix: list[dict[str, Any]] | None = None
    ) -> Cleaner:
        """Learn missingness drops, winsorization bounds, and rare categories on train_df only."""
        self.cleaning_log = list(log_prefix) if log_prefix else []
        df = train_df.copy()

        # Drop helper split date column if present
        if "issue_d_parsed" in df.columns:
            df = df.drop(columns=["issue_d_parsed"])

        # 1. High-missing column drop (exempting meaningful-missingness whitelist fields)
        missing_rates = df.isna().mean()
        dropped_missing: list[str] = []
        for col, rate in missing_rates.items():
            if col in ("bad",) or col in MEANINGFUL_MISSING_COLS:
                continue
            if float(rate) > self.cfg.data.max_missing_rate:
                dropped_missing.append(str(col))
        self.dropped_high_missing_cols = sorted(dropped_missing)
        if self.dropped_high_missing_cols:
            df = df.drop(columns=self.dropped_high_missing_cols)
        self.cleaning_log.append(
            {
                "step": "drop_high_missing_columns",
                "columns": self.dropped_high_missing_cols,
                "rows_affected": 0,
                "reason": (
                    f"Drop columns with missing rate > {self.cfg.data.max_missing_rate:.2f} on train "
                    "(exempting meaningful-missingness fields)"
                ),
            }
        )

        # 2. Winsorization bounds (1st / 99th percentiles fit on train only)
        self.winsor_bounds = {}
        winsor_cols: list[str] = []
        winsor_rows_affected = 0
        for col in NUMERIC_WINSOR_CANDIDATES:
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) < 10:
                continue
            lo = float(np.quantile(s, self.cfg.data.winsor_lower))
            hi = float(np.quantile(s, self.cfg.data.winsor_upper))
            if lo < hi:
                self.winsor_bounds[col] = (lo, hi)
                winsor_cols.append(col)
                winsor_rows_affected += int(((s < lo) | (s > hi)).sum())
        self.cleaning_log.append(
            {
                "step": "fit_winsorization_bounds",
                "columns": winsor_cols,
                "rows_affected": winsor_rows_affected,
                "reason": (
                    f"Clip numeric outliers at train {self.cfg.data.winsor_lower:.0%} / "
                    f"{self.cfg.data.winsor_upper:.0%} percentiles"
                ),
            }
        )

        # 3. Rare category grouping fit on train only
        self.kept_categories = {}
        cat_cols = list(CATEGORICAL_FEATURES)
        if self.cfg.features.include_lc_grade:
            for gcol in ("grade", "sub_grade"):
                if gcol in df.columns:
                    cat_cols.append(gcol)

        rare_merged_cols: list[str] = []
        for col in cat_cols:
            if col not in df.columns:
                continue
            series = df[col].dropna().astype(str).str.strip()
            freqs = series.value_counts(normalize=True)
            kept = sorted(
                [
                    str(cat)
                    for cat, freq in freqs.items()
                    if float(freq) >= self.cfg.data.rare_category_threshold
                    and str(cat) not in {"ANY", "NONE", "OTHER"}
                ]
            )
            self.kept_categories[col] = kept
            rare_merged_cols.append(col)

        self.cleaning_log.append(
            {
                "step": "fit_rare_category_merge",
                "columns": rare_merged_cols,
                "rows_affected": 0,
                "reason": (
                    f"Merge categories below {self.cfg.data.rare_category_threshold:.2%} "
                    "(and ANY/NONE) into OTHER based on train frequencies"
                ),
            }
        )

        self.feature_columns = [c for c in df.columns if c != "bad"]
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame, is_inference: bool = False) -> pd.DataFrame:
        """Apply fitted cleaning transforms to train, valid, test, or inference data."""
        if not self.is_fitted:
            raise RuntimeError("Cleaner must be fitted before calling transform()")

        out = df.copy()
        if is_inference:
            # Ensure inference rows pass through exact same stateless parsing & ratios
            out = apply_stateless_engineering(out, include_fico=self.cfg.features.include_fico)

        # Drop high-missing & leakage/unused columns if present
        drop_cols = [
            c
            for c in (
                self.dropped_high_missing_cols
                + ["issue_d_parsed", "issue_d", "earliest_cr_line", "term", "id", "loan_status"]
            )
            if c in out.columns
        ]
        if not self.cfg.features.include_lc_grade:
            drop_cols.extend([c for c in LC_GRADE_COLS if c in out.columns])
        if FICO_RAW_COLS:
            drop_cols.extend([c for c in FICO_RAW_COLS if c in out.columns])
        if drop_cols:
            out = out.drop(columns=sorted(set(drop_cols)))

        # Winsorize numeric columns using train-fitted bounds
        for col, (lo, hi) in self.winsor_bounds.items():
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").clip(lower=lo, upper=hi)

        # Merge rare / unseen categories into "OTHER", preserving explicit NaN for missing
        for col, kept in self.kept_categories.items():
            if col in out.columns:
                kept_set = set(kept)
                s = out[col]
                mask_na = s.isna()
                mapped = (
                    s.astype(str)
                    .str.strip()
                    .where(s.astype(str).str.strip().isin(kept_set), "OTHER")
                )
                mapped = mapped.where(~mask_na, np.nan)
                out[col] = mapped

        # Guarantee all expected feature columns exist during inference
        if is_inference:
            for col in self.feature_columns:
                if col not in out.columns:
                    out[col] = np.nan
            out = out[self.feature_columns].copy()

        return out

    def save(self, artifacts_dir: Path) -> None:
        """Persist cleaning_params.json and cleaning_log.json to artifacts/."""
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        params = {
            "dropped_high_missing_cols": self.dropped_high_missing_cols,
            "winsor_bounds": {k: [v[0], v[1]] for k, v in self.winsor_bounds.items()},
            "kept_categories": self.kept_categories,
            "feature_columns": self.feature_columns,
            "include_lc_grade": self.cfg.features.include_lc_grade,
            "include_fico": self.cfg.features.include_fico,
        }
        (artifacts_dir / "cleaning_params.json").write_text(
            json.dumps(params, indent=2), encoding="utf-8"
        )
        (artifacts_dir / "cleaning_log.json").write_text(
            json.dumps(self.cleaning_log, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, cfg: Settings, artifacts_dir: Path) -> Cleaner:
        """Reconstruct a fitted Cleaner from artifacts/cleaning_params.json."""
        params_path = artifacts_dir / "cleaning_params.json"
        params = json.loads(params_path.read_text(encoding="utf-8"))
        cleaner = cls(cfg)
        cleaner.dropped_high_missing_cols = params["dropped_high_missing_cols"]
        cleaner.winsor_bounds = {
            k: (float(v[0]), float(v[1])) for k, v in params["winsor_bounds"].items()
        }
        cleaner.kept_categories = params["kept_categories"]
        cleaner.feature_columns = params["feature_columns"]
        cleaner.is_fitted = True
        return cleaner
