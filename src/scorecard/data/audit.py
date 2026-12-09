"""Full-dataset audit report generator (streaming over raw CSV)."""

from __future__ import annotations

import argparse
import json
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from scorecard.config import Settings, load_config
from scorecard.data.target import BAD_STATUSES, GOOD_STATUSES

logger = logging.getLogger(__name__)

# Blacklist from PRD Section 2.4
LEAKAGE_BLACKLIST: set[str] = {
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "out_prncp",
    "out_prncp_inv",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    "pymnt_plan",
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "funded_amnt",
    "funded_amnt_inv",
    "policy_code",
    "url",
    "id",
    "member_id",
    "loan_status",
}

LEAKAGE_NAME_PATTERNS: tuple[str, ...] = (
    "pymnt",
    "recover",
    "settle",
    "hardship",
    "last_",
    "next_",
    "out_",
)

CANDIDATE_WHITELIST: list[str] = [
    "loan_amnt",
    "installment",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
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
    "application_type",
]

KEY_NUMERIC_FIELDS: list[str] = [
    "loan_amnt",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
]

NUMERIC_LIKE_RE = re.compile(r"^\s*[-+]?\d+(\.\d+)?\s*%?\s*(months|years?)?\s*$", re.IGNORECASE)


# Origination-time credit bureau lookback fields that happen to contain "last_"
ORIGINATION_LAST_EXCEPTIONS: set[str] = {
    "inq_last_6mths",
    "inq_last_12m",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "mths_since_last_major_derog",
    "sec_app_inq_last_6mths",
    "sec_app_mths_since_last_major_derog",
}


def _is_leakage_column(col: str) -> bool:
    if col in LEAKAGE_BLACKLIST:
        return True
    if col in ORIGINATION_LAST_EXCEPTIONS:
        return False
    if col.startswith("hardship_") or col.startswith("settlement_"):
        return True
    lower = col.lower()
    return any(pat in lower for pat in LEAKAGE_NAME_PATTERNS)


def run_data_audit(cfg: Settings, chunksize: int = 200_000) -> dict[str, Any]:
    """Stream through raw CSV to compute full audit stats and write markdown + JSON reports."""
    raw_path = cfg.resolve_path(cfg.paths.raw_data)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")

    compression = "gzip" if str(raw_path).endswith(".gz") else "infer"
    all_columns = list(pd.read_csv(raw_path, nrows=0, compression=compression).columns)
    num_cols = len(all_columns)

    total_rows = 0
    memory_bytes_sum = 0
    null_counts = pd.Series(0, index=all_columns, dtype="int64")
    status_counts: dict[str, int] = {}
    year_row_counts: dict[int, int] = {}
    year_non_null: dict[int, pd.Series] = {}

    # Track object columns that look numeric on first non-null sample
    object_numeric_candidates: dict[str, list[str]] = {}
    inferred_dtypes: dict[str, str] = {}

    # Track duplicate IDs (non-null IDs only)
    seen_ids: set[str] = set()
    duplicate_id_count = 0
    non_null_id_count = 0

    # Collect key numeric values for exact percentiles (2.2M * 12 floats is ~200MB, compact as float32)
    numeric_samples: dict[str, list[np.ndarray]] = {
        c: [] for c in KEY_NUMERIC_FIELDS if c in all_columns
    }

    for chunk_idx, chunk in enumerate(
        pd.read_csv(
            raw_path,
            chunksize=chunksize,
            low_memory=False,
            compression=compression,
        )
    ):
        total_rows += len(chunk)
        memory_bytes_sum += int(chunk.memory_usage(deep=False).sum())
        null_counts += chunk.isna().sum()

        if chunk_idx == 0:
            for col in all_columns:
                inferred_dtypes[col] = str(chunk[col].dtype)
                if pd.api.types.is_string_dtype(chunk[col]) or chunk[col].dtype == object:
                    non_null = chunk[col].dropna().astype(str).head(50)
                    if len(non_null) > 0:
                        match_rate = float(non_null.str.match(NUMERIC_LIKE_RE).mean())
                        if match_rate >= 0.8:
                            object_numeric_candidates[col] = non_null.head(3).tolist()

        if "loan_status" in chunk.columns:
            vc = chunk["loan_status"].fillna("Missing").astype(str).value_counts()
            for k, v in vc.items():
                status_counts[k] = status_counts.get(k, 0) + int(v)

        if "id" in chunk.columns:
            ids = chunk["id"].dropna().astype(str)
            non_null_id_count += len(ids)
            for val in ids:
                if val in seen_ids:
                    duplicate_id_count += 1
                else:
                    seen_ids.add(val)

        if "issue_d" in chunk.columns:
            parsed_dates = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
            years = parsed_dates.dt.year
            for yr_val, grp_idx in years.groupby(years).groups.items():
                yr = int(yr_val)
                year_row_counts[yr] = year_row_counts.get(yr, 0) + len(grp_idx)
                nn = chunk.loc[grp_idx].notna().sum()
                if yr not in year_non_null:
                    year_non_null[yr] = nn.astype("int64")
                else:
                    year_non_null[yr] += nn.astype("int64")

        for col in numeric_samples:
            arr = pd.to_numeric(chunk[col], errors="coerce").dropna().to_numpy(dtype=np.float32)
            if len(arr) > 0:
                numeric_samples[col].append(arr)

    # Free seen_ids immediately
    seen_ids.clear()

    missing_rates = (null_counts / max(total_rows, 1)).sort_values(ascending=False)
    high_missing_cols = [
        {"column": col, "missing_rate": round(float(rate), 4)}
        for col, rate in missing_rates.items()
        if rate > cfg.data.max_missing_rate
    ]

    # Target counts & bad rate
    bad_count = sum(status_counts.get(s, 0) for s in BAD_STATUSES)
    good_count = sum(status_counts.get(s, 0) for s in GOOD_STATUSES)
    resolved_count = bad_count + good_count
    bad_rate = (bad_count / resolved_count) if resolved_count > 0 else 0.0

    # Availability matrix by issue year
    sorted_years = sorted(year_row_counts.keys())
    availability_matrix: dict[str, dict[str, float]] = {}
    for col in all_columns:
        availability_matrix[col] = {}
        for yr in sorted_years:
            denom = year_row_counts[yr]
            nn = int(year_non_null[yr].get(col, 0)) if yr in year_non_null else 0
            availability_matrix[col][str(yr)] = round(nn / max(denom, 1), 4)

    # Structural break check & additional candidate columns across train + valid + test years
    required_years = [
        str(y) for y in (cfg.split.train_years + cfg.split.valid_years + cfg.split.test_years)
    ]
    structural_breaks: list[dict[str, Any]] = []
    additional_candidates: list[dict[str, Any]] = []
    whitelist_set = set(CANDIDATE_WHITELIST) | {"issue_d", "term"}
    ablation_set = {"grade", "sub_grade", "int_rate", "fico_range_low", "fico_range_high"}

    for col in all_columns:
        rates_req = [availability_matrix[col].get(y, 0.0) for y in required_years]
        min_r = min(rates_req) if rates_req else 0.0
        max_r = max(rates_req) if rates_req else 0.0
        if max_r - min_r >= 0.50:
            structural_breaks.append(
                {"column": col, "min_rate_in_split": min_r, "max_rate_in_split": max_r}
            )
        if (
            col not in whitelist_set
            and col not in ablation_set
            and not _is_leakage_column(col)
            and col not in {"emp_title", "title", "desc", "zip_code"}
            and all(r >= (1.0 - cfg.data.max_missing_rate) for r in rates_req)
        ):
            additional_candidates.append(
                {
                    "column": col,
                    "min_non_null_rate": round(min_r, 4),
                    "dtype": inferred_dtypes.get(col, "unknown"),
                }
            )

    # Leakage candidates
    leakage_candidates = sorted([col for col in all_columns if _is_leakage_column(col)])

    # Outlier summary
    outlier_summary: dict[str, dict[str, float]] = {}
    for col, chunks_arr in numeric_samples.items():
        if not chunks_arr:
            continue
        merged = np.concatenate(chunks_arr)
        p1, p50, p99 = np.percentile(merged, [1, 50, 99])
        outlier_summary[col] = {
            "count": int(len(merged)),
            "min": round(float(np.min(merged)), 4),
            "p01": round(float(p1), 4),
            "median": round(float(p50), 4),
            "p99": round(float(p99), 4),
            "max": round(float(np.max(merged)), 4),
        }

    audit_summary: dict[str, Any] = {
        "raw_path": str(raw_path),
        "total_rows": total_rows,
        "total_columns": num_cols,
        "estimated_memory_mb": round(memory_bytes_sum / (1024 * 1024), 2),
        "duplicate_id_count": duplicate_id_count,
        "non_null_id_count": non_null_id_count,
        "loan_status_counts": status_counts,
        "target_summary": {
            "resolved_rows": resolved_count,
            "bad_count": bad_count,
            "good_count": good_count,
            "bad_rate": round(bad_rate, 6),
        },
        "high_missing_columns_count": len(high_missing_cols),
        "high_missing_columns": high_missing_cols,
        "missing_rate_per_column": {
            col: round(float(rate), 4) for col, rate in missing_rates.items()
        },
        "object_numeric_candidates": object_numeric_candidates,
        "leakage_candidates": leakage_candidates,
        "structural_breaks": structural_breaks,
        "additional_candidate_columns": additional_candidates,
        "candidate_whitelist_availability": {
            c: availability_matrix[c] for c in CANDIDATE_WHITELIST if c in availability_matrix
        },
        "year_row_counts": {str(y): year_row_counts[y] for y in sorted_years},
        "outlier_summary": outlier_summary,
    }

    artifacts_dir = cfg.resolve_path(cfg.paths.artifacts_dir)
    (artifacts_dir / "reports").mkdir(parents=True, exist_ok=True)
    json_path = artifacts_dir / "reports" / "data_audit.json"
    json_path.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    docs_dir = cfg.project_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / "data_audit.md"
    md_path.write_text(_render_audit_markdown(audit_summary, cfg), encoding="utf-8")

    logger.info("Audit complete: %s and %s", md_path, json_path)
    return audit_summary


def _render_audit_markdown(summary: dict[str, Any], cfg: Settings) -> str:
    lines: list[str] = [
        "# Lending Club Data Audit Report",
        "",
        "## 1. Dataset Overview",
        f"- **Rows:** {summary['total_rows']:,}",
        f"- **Columns:** {summary['total_columns']}",
        f"- **Estimated in-memory footprint (unoptimized pandas):** {summary['estimated_memory_mb']:,.2f} MB",
        f"- **Non-null `id` values:** {summary['non_null_id_count']:,}",
        f"- **Duplicate `id` count:** {summary['duplicate_id_count']:,}",
        "",
        "## 2. Target Definition & `loan_status` Breakdown",
        f"- **Resolved loans:** {summary['target_summary']['resolved_rows']:,}",
        f"- **Bad (Default / Charged Off):** {summary['target_summary']['bad_count']:,}",
        f"- **Good (Fully Paid):** {summary['target_summary']['good_count']:,}",
        f"- **Overall resolved bad rate:** {summary['target_summary']['bad_rate']:.2%}",
        "",
        "| `loan_status` | Count | Share |",
        "|---|---:|---:|",
    ]
    total = max(summary["total_rows"], 1)
    for status, cnt in sorted(summary["loan_status_counts"].items(), key=lambda x: -x[1]):
        lines.append(f"| {status} | {cnt:,} | {cnt / total:.2%} |")

    lines.extend(
        [
            "",
            f"## 3. High-Missing Columns (> {cfg.data.max_missing_rate:.0%})",
            f"Total columns exceeding threshold: **{summary['high_missing_columns_count']}**",
            "",
            "| Column | Missing Rate |",
            "|---|---:|",
        ]
    )
    for item in summary["high_missing_columns"][:40]:
        lines.append(f"| `{item['column']}` | {item['missing_rate']:.2%} |")
    if len(summary["high_missing_columns"]) > 40:
        lines.append(f"| *(+{len(summary['high_missing_columns']) - 40} more in JSON)* | |")

    lines.extend(
        [
            "",
            "## 4. Object Columns Looking Numeric (Cast Candidates)",
            "| Column | Sample Values |",
            "|---|---|",
        ]
    )
    for col, samples in summary["object_numeric_candidates"].items():
        lines.append(f"| `{col}` | {', '.join(repr(s) for s in samples)} |")

    lines.extend(
        [
            "",
            "## 5. Leakage Blacklist & Post-Origination Candidates",
            f"Identified **{len(summary['leakage_candidates'])}** leakage/identifier columns:",
            "",
            ", ".join(f"`{c}`" for c in summary["leakage_candidates"]),
            "",
            "## 6. Whitelist Feature Availability by Issue Year",
        ]
    )
    years = sorted(summary["year_row_counts"].keys())
    header = "| Feature | " + " | ".join(years) + " |"
    sep = "|---|" + "|".join(["---:"] * len(years)) + "|"
    lines.extend([header, sep])
    for feat, yr_map in summary["candidate_whitelist_availability"].items():
        row_vals = " | ".join(f"{yr_map.get(y, 0.0):.0%}" for y in years)
        lines.append(f"| `{feat}` | {row_vals} |")

    lines.extend(
        [
            "",
            "## 7. Structural Break Columns (>= 50pp Availability Shift Across Split Years)",
            "| Column | Min Rate (2012-2016) | Max Rate (2012-2016) |",
            "|---|---:|---:|",
        ]
    )
    for item in summary["structural_breaks"][:30]:
        lines.append(
            f"| `{item['column']}` | {item['min_rate_in_split']:.1%} | {item['max_rate_in_split']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## 8. Additional Candidate Fields Available Across All Split Years",
            "Fields outside the core whitelist/ablation lists with >= 40% non-null in every train/valid/test year (not added automatically):",
            "",
            "| Column | Min Non-Null Rate | Dtype |",
            "|---|---:|---|",
        ]
    )
    for item in summary["additional_candidate_columns"]:
        lines.append(
            f"| `{item['column']}` | {item['min_non_null_rate']:.1%} | `{item['dtype']}` |"
        )

    lines.extend(
        [
            "",
            "## 9. Outlier Summary (Key Numeric Fields)",
            "| Column | Count | Min | 1st Pct | Median | 99th Pct | Max |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for col, stats in summary["outlier_summary"].items():
        lines.append(
            f"| `{col}` | {stats['count']:,} | {stats['min']:,.2f} | {stats['p01']:,.2f} | "
            f"{stats['median']:,.2f} | {stats['p99']:,.2f} | {stats['max']:,.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run full Lending Club data audit.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_data_audit(cfg)


if __name__ == "__main__":
    main()
