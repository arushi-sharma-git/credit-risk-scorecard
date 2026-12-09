"""Stateless feature engineering and parsing helpers shared by training and serving."""

from __future__ import annotations

import re
from datetime import UTC, datetime

import numpy as np
import pandas as pd

EMP_LENGTH_MAP: dict[str, float] = {
    "< 1 year": 0.0,
    "1 year": 1.0,
    "2 years": 2.0,
    "3 years": 3.0,
    "4 years": 4.0,
    "5 years": 5.0,
    "6 years": 6.0,
    "7 years": 7.0,
    "8 years": 8.0,
    "9 years": 9.0,
    "10+ years": 10.0,
}

_TERM_RE = re.compile(r"(\d+)")


def parse_term(series: pd.Series) -> pd.Series:
    """Parse Lending Club term strings (e.g., ' 36 months') into numeric months."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("float64")
    extracted = series.astype(str).str.extract(_TERM_RE, expand=False)
    return pd.to_numeric(extracted, errors="coerce").astype("float64")


def parse_percent_string(series: pd.Series) -> pd.Series:
    """Strip '%' and cast numeric strings (e.g., '13.99%') to float64."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("float64")
    cleaned = series.astype(str).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def parse_emp_length(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Map employment length strings to 0..10 numeric and return (values, missing_flag)."""
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype("float64")
        missing = vals.isna().astype("int8")
        return vals, missing

    stripped = series.where(series.notna(), np.nan)
    mapped = stripped.map(
        lambda v: EMP_LENGTH_MAP.get(str(v).strip(), np.nan) if pd.notna(v) else np.nan
    )
    # Also support already-numeric strings like "5"
    numeric_fallback = pd.to_numeric(stripped, errors="coerce")
    vals = mapped.fillna(numeric_fallback).astype("float64")
    missing = vals.isna().astype("int8")
    return vals, missing


def parse_flexible_date(series: pd.Series) -> pd.Series:
    """Parse Lending Club date strings ('Dec-2014', '2008-03', ISO dates) into datetime64."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    s = series.astype("string").str.strip()
    parsed = pd.to_datetime(s, format="%b-%Y", errors="coerce")
    mask_na = parsed.isna() & s.notna()
    if mask_na.any():
        parsed.loc[mask_na] = pd.to_datetime(s.loc[mask_na], format="%Y-%m", errors="coerce")
    mask_na2 = parsed.isna() & s.notna()
    if mask_na2.any():
        parsed.loc[mask_na2] = pd.to_datetime(s.loc[mask_na2], errors="coerce")
    return parsed


def compute_credit_history_months(issue_dates: pd.Series, earliest_cr_line: pd.Series) -> pd.Series:
    """Compute credit history length in months at issue/application date, clipped at 0."""
    months = (issue_dates.dt.year - earliest_cr_line.dt.year) * 12 + (
        issue_dates.dt.month - earliest_cr_line.dt.month
    )
    months = months.astype("float64")
    return months.clip(lower=0.0)


def apply_stateless_engineering(
    df: pd.DataFrame,
    include_fico: bool = False,
    default_reference_date: datetime | None = None,
) -> pd.DataFrame:
    """Apply deterministic parsing and derived ratio features without fitting on data."""
    out = df.copy()

    if "term" in out.columns:
        out["term"] = parse_term(out["term"])

    if "int_rate" in out.columns:
        out["int_rate"] = parse_percent_string(out["int_rate"])

    if "revol_util" in out.columns:
        out["revol_util"] = parse_percent_string(out["revol_util"])

    if "emp_length" in out.columns:
        emp_vals, emp_missing = parse_emp_length(out["emp_length"])
        out["emp_length"] = emp_vals
        out["emp_length_missing"] = emp_missing

    if "issue_d" in out.columns and out["issue_d"].notna().any():
        issue_dt = parse_flexible_date(out["issue_d"])
        out["issue_d_parsed"] = issue_dt
    else:
        ref_dt = pd.Timestamp(default_reference_date or datetime.now(UTC).replace(tzinfo=None))
        issue_dt = pd.Series(ref_dt, index=out.index)

    if "earliest_cr_line" in out.columns:
        ecl_dt = parse_flexible_date(out["earliest_cr_line"])
        out["credit_history_months"] = compute_credit_history_months(issue_dt, ecl_dt)

    if "loan_amnt" in out.columns and "annual_inc" in out.columns:
        inc = pd.to_numeric(out["annual_inc"], errors="coerce")
        loan = pd.to_numeric(out["loan_amnt"], errors="coerce")
        out["loan_to_income"] = np.where(inc > 0, loan / inc, np.nan)

    if "installment" in out.columns and "annual_inc" in out.columns:
        inc = pd.to_numeric(out["annual_inc"], errors="coerce")
        inst = pd.to_numeric(out["installment"], errors="coerce")
        monthly_inc = inc / 12.0
        out["installment_to_income"] = np.where(monthly_inc > 0, inst / monthly_inc, np.nan)

    if include_fico and "fico_range_low" in out.columns and "fico_range_high" in out.columns:
        low = pd.to_numeric(out["fico_range_low"], errors="coerce")
        high = pd.to_numeric(out["fico_range_high"], errors="coerce")
        out["fico_avg"] = (low + high) / 2.0

    return out
