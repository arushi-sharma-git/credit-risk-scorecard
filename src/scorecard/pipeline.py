"""End-to-end training, validation, calibration, monitoring, and artifact pipeline."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from scorecard.config import Settings, load_config
from scorecard.data.audit import run_data_audit
from scorecard.data.clean import Cleaner, prepare_pre_split
from scorecard.data.load import load_raw_subset
from scorecard.data.split import time_split
from scorecard.data.target import map_target
from scorecard.evaluation.metrics import compute_all_metrics
from scorecard.evaluation.report import write_evaluation_reports
from scorecard.evaluation.strategy import analyze_strategy
from scorecard.explain.reason_codes import ChallengerExplainer, scorecard_reason_codes
from scorecard.features.binning import WoEBinner
from scorecard.features.selection import save_selection_report, select_features
from scorecard.models.calibration import fit_and_select_calibrator
from scorecard.models.challenger import DEFAULT_MONOTONE_DIRECTIONS, ChallengerModel
from scorecard.models.scorecard import ScorecardModel
from scorecard.monitoring.fairness import run_fairness_check
from scorecard.monitoring.psi import compute_psi_report

logger = logging.getLogger(__name__)


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _run_ablation(
    raw_resolved: pd.DataFrame,
    base_cfg: Settings,
    include_fico: bool,
    include_lc_grade: bool,
) -> dict[str, Any]:
    """Run an ablation variant (with FICO or with Lending Club grade/int_rate)."""
    ab_cfg = copy.deepcopy(base_cfg)
    ab_cfg.features.include_fico = include_fico
    ab_cfg.features.include_lc_grade = include_lc_grade

    pre = prepare_pre_split(raw_resolved, ab_cfg, cleaning_log=[])
    tr_raw, va_raw, te_raw, _ = time_split(pre, ab_cfg)

    cleaner = Cleaner(ab_cfg).fit(tr_raw)
    tr_c = cleaner.transform(tr_raw)
    va_c = cleaner.transform(va_raw)
    te_c = cleaner.transform(te_raw)

    y_tr, y_va, y_te = tr_c["bad"], va_c["bad"], te_c["bad"]
    X_tr = tr_c.drop(columns=["bad"])
    X_va = va_c.drop(columns=["bad"])
    X_te = te_c.drop(columns=["bad"])

    binner = WoEBinner(ab_cfg).fit(X_tr, y_tr)
    X_woe_tr = binner.transform(X_tr)
    X_woe_va = binner.transform(X_va)
    X_woe_te = binner.transform(X_te)

    selected, _ = select_features(X_woe_tr, binner, ab_cfg)
    sc = ScorecardModel(ab_cfg).fit(X_woe_tr, y_tr, binner, selected)

    ch = ChallengerModel(ab_cfg).fit(
        X_tr, y_tr, X_va, y_va, use_monotone_constraints=True, tune_hyperparams=False
    )

    sc_va_pd = sc.predict_pd(X_woe_va)
    sc_te_pd = sc.predict_pd(X_woe_te)
    sc_va_scores = sc.predict_score(X_woe_va)
    sc_te_scores = sc.predict_score(X_woe_te)

    ch_va_pd = ch.predict_pd(X_va)
    ch_te_pd = ch.predict_pd(X_te)
    ch_va_scores = sc.scaling.pd_to_score(ch_va_pd)
    ch_te_scores = sc.scaling.pd_to_score(ch_te_pd)

    return {
        "include_fico": include_fico,
        "include_lc_grade": include_lc_grade,
        "scorecard_features": sc.features,
        "scorecard": {
            "valid": compute_all_metrics(y_va, sc_va_pd, sc_va_scores),
            "test": compute_all_metrics(y_te, sc_te_pd, sc_te_scores),
        },
        "challenger": {
            "valid": compute_all_metrics(y_va, ch_va_pd, ch_va_scores),
            "test": compute_all_metrics(y_te, ch_te_pd, ch_te_scores),
        },
    }


def run_pipeline(cfg: Settings, run_audit: bool = False) -> dict[str, Any]:
    """Execute the full credit risk scorecard training and reporting pipeline."""
    _set_seeds(cfg.seed)
    artifacts_dir = cfg.resolve_path(cfg.paths.artifacts_dir)
    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit (if requested or not yet generated)
    audit_json = reports_dir / "data_audit.json"
    audit_md = cfg.project_root / "docs" / "data_audit.md"
    if run_audit or not audit_json.exists() or not audit_md.exists():
        logger.info("Running full dataset audit...")
        run_data_audit(cfg)

    # 2. Load cached subset & map target
    raw_df = load_raw_subset(cfg)
    resolved_df, target_summary = map_target(raw_df)
    logger.info(
        "Target summary: resolved=%d, bad=%d (%.2f%%)",
        target_summary.resolved_rows,
        target_summary.bad_count,
        target_summary.bad_rate * 100,
    )

    # 3. Pre-split stateless cleaning & time-based split
    cleaning_log: list[dict[str, Any]] = [
        {
            "step": "target_resolution_filter",
            "columns": ["loan_status"],
            "rows_affected": target_summary.dropped_unresolved_rows,
            "reason": (
                f"Keep resolved statuses only (bad rate={target_summary.bad_rate:.4%}); "
                "drop Current/Late/Grace/Issued loans"
            ),
        }
    ]
    pre_split_df = prepare_pre_split(resolved_df, cfg, cleaning_log=cleaning_log)
    train_raw, valid_raw, test_raw, split_stats = time_split(pre_split_df, cfg)

    # Keep 20 valid raw test rows (matching original columns) for API train/serve parity tests
    valid_parity_mask = (
        resolved_df.loc[test_raw.index, "loan_amnt"].gt(0)
        & resolved_df.loc[test_raw.index, "annual_inc"].gt(0)
        & resolved_df.loc[test_raw.index, "dti"].ge(0)
        & resolved_df.loc[test_raw.index, "home_ownership"].notna()
        & resolved_df.loc[test_raw.index, "addr_state"].notna()
    )
    test_sample_indices = test_raw.index[valid_parity_mask][:20]
    raw_test_samples = resolved_df.loc[test_sample_indices].copy()
    test_sample_pos = [int(test_raw.index.get_loc(idx)) for idx in test_sample_indices]

    # 4. Fit Cleaner on train only, transform all splits
    cleaner = Cleaner(cfg).fit(train_raw, log_prefix=cleaning_log)
    train_clean = cleaner.transform(train_raw)
    valid_clean = cleaner.transform(valid_raw)
    test_clean = cleaner.transform(test_raw)
    cleaner.save(artifacts_dir)

    y_train = train_clean["bad"]
    y_valid = valid_clean["bad"]
    y_test = test_clean["bad"]
    X_train = train_clean.drop(columns=["bad"])
    X_valid = valid_clean.drop(columns=["bad"])
    X_test = test_clean.drop(columns=["bad"])

    # 5. WoE Binning & Variable Selection (train only)
    binner = WoEBinner(cfg).fit(X_train, y_train)
    binner.save(artifacts_dir)

    X_woe_train = binner.transform(X_train)
    X_woe_valid = binner.transform(X_valid)
    X_woe_test = binner.transform(X_test)

    selected_features, selection_report = select_features(X_woe_train, binner, cfg)
    save_selection_report(selection_report, artifacts_dir)
    logger.info("Selected %d scorecard features: %s", len(selected_features), selected_features)

    # 6. Fit Scorecard & Points Scaling
    scorecard = ScorecardModel(cfg).fit(X_woe_train, y_train, binner, selected_features)
    scorecard.save(artifacts_dir)
    for feat, coef in scorecard.coefficients.items():
        assert coef > 0, f"Scorecard coefficient for {feat} is non-positive: {coef}"

    sc_pd_train = scorecard.predict_pd(X_woe_train)
    sc_pd_valid = scorecard.predict_pd(X_woe_valid)
    sc_pd_test = scorecard.predict_pd(X_woe_test)
    sc_scores_train = scorecard.predict_score(X_woe_train)
    sc_scores_valid = scorecard.predict_score(X_woe_valid)
    sc_scores_test = scorecard.predict_score(X_woe_test)

    # Leakage sanity ceiling check (PRD Section 11)
    sc_test_auc = compute_all_metrics(y_test, sc_pd_test, sc_scores_test)["auc"]
    if sc_test_auc > 0.80 and not cfg.features.include_lc_grade:
        raise RuntimeError(
            f"Scorecard test AUC={sc_test_auc:.4f} exceeds 0.80 ceiling without LC grade; "
            "investigate potential data leakage!"
        )

    # 7. Fit Constrained & Unconstrained LightGBM Challengers
    if not cfg.monotone_constraints:
        cfg.monotone_constraints = {
            c: DEFAULT_MONOTONE_DIRECTIONS.get(c, 0)
            for c in X_train.columns
            if pd.api.types.is_numeric_dtype(X_train[c])
        }
    challenger = ChallengerModel(cfg).fit(
        X_train, y_train, X_valid, y_valid, use_monotone_constraints=True, tune_hyperparams=True
    )
    challenger.save(artifacts_dir)

    challenger_unconstrained = ChallengerModel(cfg).fit(
        X_train, y_train, X_valid, y_valid, use_monotone_constraints=False, tune_hyperparams=False
    )

    ch_pd_train = challenger.predict_pd(X_train)
    ch_pd_valid = challenger.predict_pd(X_valid)
    ch_pd_test = challenger.predict_pd(X_test)
    ch_scores_train = scorecard.scaling.pd_to_score(ch_pd_train)
    ch_scores_valid = scorecard.scaling.pd_to_score(ch_pd_valid)
    ch_scores_test = scorecard.scaling.pd_to_score(ch_pd_test)

    chu_pd_train = challenger_unconstrained.predict_pd(X_train)
    chu_pd_valid = challenger_unconstrained.predict_pd(X_valid)
    chu_pd_test = challenger_unconstrained.predict_pd(X_test)

    # 8. Calibration (fit on validation, evaluate on test)
    calibrator, sc_cal_report = fit_and_select_calibrator(
        sc_pd_valid, y_valid.to_numpy(), sc_pd_test, y_test.to_numpy(), artifacts_dir=artifacts_dir
    )
    # Also evaluate challenger calibration diagnostics
    _, ch_cal_report = fit_and_select_calibrator(
        ch_pd_valid, y_valid.to_numpy(), ch_pd_test, y_test.to_numpy(), artifacts_dir=None
    )
    calibration_report = {
        "scorecard": sc_cal_report,
        "challenger": ch_cal_report,
    }

    # 9. Ablations (with FICO, with LC grade)
    logger.info("Running ablations (with_fico and with_lc_grade)...")
    ablation_fico = _run_ablation(resolved_df, cfg, include_fico=True, include_lc_grade=False)
    ablation_grade = _run_ablation(resolved_df, cfg, include_fico=False, include_lc_grade=True)

    # 10. Assemble & save evaluation reports
    metrics_payload: dict[str, Any] = {
        "target_summary": target_summary.to_dict(),
        "splits": {k: v.to_dict() for k, v in split_stats.items()},
        "scorecard": {
            "train": compute_all_metrics(y_train, sc_pd_train, sc_scores_train),
            "valid": compute_all_metrics(y_valid, sc_pd_valid, sc_scores_valid),
            "test": compute_all_metrics(y_test, sc_pd_test, sc_scores_test),
        },
        "challenger": {
            "train": compute_all_metrics(y_train, ch_pd_train, ch_scores_train),
            "valid": compute_all_metrics(y_valid, ch_pd_valid, ch_scores_valid),
            "test": compute_all_metrics(y_test, ch_pd_test, ch_scores_test),
        },
        "challenger_unconstrained": {
            "train": compute_all_metrics(y_train, chu_pd_train),
            "valid": compute_all_metrics(y_valid, chu_pd_valid),
            "test": compute_all_metrics(y_test, chu_pd_test),
        },
        "ablations": {
            "with_fico": ablation_fico,
            "with_lc_grade": ablation_grade,
        },
    }

    write_evaluation_reports(
        artifacts_dir=artifacts_dir,
        metrics_payload=metrics_payload,
        y_test=y_test.to_numpy(),
        sc_pd_test=sc_pd_test,
        sc_scores_test=sc_scores_test,
        ch_pd_test=ch_pd_test,
        ch_scores_test=ch_scores_test,
        calibration_report=calibration_report,
    )

    # 11. Strategy analysis
    analyze_strategy(y_test.to_numpy(), sc_scores_test, cfg, artifacts_dir=artifacts_dir)

    # 12. Reason codes smoke test & save test parity rows
    X_test_sample = X_test.iloc[test_sample_pos]
    sc_reasons_sample = scorecard_reason_codes(X_test_sample, binner, scorecard)
    ch_explainer = ChallengerExplainer(challenger, factor=scorecard.scaling.factor)
    ch_reasons_sample = ch_explainer.reason_codes(X_test_sample)

    parity_rows: list[dict[str, Any]] = []
    for i, pos in enumerate(test_sample_pos):
        raw_rec = raw_test_samples.iloc[i].to_dict()
        clean_rec = {
            k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for k, v in raw_rec.items()
        }
        parity_rows.append(
            {
                "input": clean_rec,
                "scorecard_score": float(sc_scores_test[pos]),
                "scorecard_pd": float(sc_pd_test[pos]),
                "scorecard_reasons": sc_reasons_sample[i],
                "challenger_pd": float(ch_pd_test[pos]),
                "challenger_score": float(ch_scores_test[pos]),
                "challenger_reasons": ch_reasons_sample[i],
            }
        )
    (artifacts_dir / "test_sample_rows.json").write_text(
        json.dumps(parity_rows, indent=2), encoding="utf-8"
    )

    # 13. PSI drift & Fairness
    psi_report = compute_psi_report(
        train_df=X_train,
        valid_df=X_valid,
        test_df=X_test,
        train_scores=sc_scores_train,
        valid_scores=sc_scores_valid,
        test_scores=sc_scores_test,
        features=scorecard.features,
        cfg=cfg,
        artifacts_dir=artifacts_dir,
    )
    fairness_report = run_fairness_check(
        test_df=test_clean,
        scores_test=sc_scores_test,
        target_approval_rate=0.70,
        artifacts_dir=artifacts_dir,
    )

    # 14. Save model_info.json for API /model-info
    model_info = {
        "model_version": "1.0.0",
        "training_date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_years": cfg.split.train_years,
        "valid_years": cfg.split.valid_years,
        "test_years": cfg.split.test_years,
        "term_filter": cfg.data.term_filter,
        "sample_sizes": {k: v.rows for k, v in split_stats.items()},
        "headline_metrics": {
            "scorecard_test": metrics_payload["scorecard"]["test"],
            "challenger_test": metrics_payload["challenger"]["test"],
        },
        "variables": scorecard.features,
        "scaling": scorecard.scaling.to_dict(),
    }
    (artifacts_dir / "model_info.json").write_text(
        json.dumps(model_info, indent=2), encoding="utf-8"
    )

    _print_console_summary(metrics_payload, psi_report, fairness_report)
    return metrics_payload


def _print_console_summary(
    metrics: dict[str, Any], psi_report: dict[str, Any], fairness_report: dict[str, Any]
) -> None:
    print("\n" + "=" * 78)
    print("CREDIT RISK SCORECARD TRAINING COMPLETE - SUMMARY")
    print("=" * 78)
    print(f"{'Model':<28} {'Split':<8} {'AUC':>8} {'Gini':>8} {'KS':>8} {'Brier':>8}")
    print("-" * 78)
    for model_key, label in [
        ("scorecard", "WoE Scorecard"),
        ("challenger", "LightGBM (Constrained)"),
        ("challenger_unconstrained", "LightGBM (Unconstrained)"),
    ]:
        for sp in ("train", "valid", "test"):
            m = metrics[model_key][sp]
            print(
                f"{label:<28} {sp:<8} {m['auc']:>8.4f} {m['gini']:>8.4f} "
                f"{m['ks']:>8.4f} {m['brier']:>8.4f}"
            )
    print("-" * 78)
    score_psi = psi_report["items"][0]
    print(
        f"Score PSI (train->valid / train->test): "
        f"{score_psi['psi_valid']:.4f} ({score_psi['status_valid']}) / "
        f"{score_psi['psi_test']:.4f} ({score_psi['status_test']})"
    )
    print("=" * 78 + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train full credit risk scorecard pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--audit", action="store_true", help="Force re-running full CSV audit")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_pipeline(cfg, run_audit=args.audit)


if __name__ == "__main__":
    main()
