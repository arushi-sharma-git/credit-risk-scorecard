"""Variable selection using Information Value, correlation, and VIF."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from scorecard.config import Settings
from scorecard.features.binning import WoEBinner

logger = logging.getLogger(__name__)


def select_features(
    X_woe_train: pd.DataFrame,
    binner: WoEBinner,
    cfg: Settings,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Filter WoE features by IV, pairwise correlation, and iterative VIF."""
    iv_map = {name: fb.total_iv for name, fb in binner.feature_binners.items()}
    decisions: dict[str, dict[str, Any]] = {}

    # 1. IV threshold filter & suspicious IV flag
    candidates: list[str] = []
    for feat in sorted(X_woe_train.columns):
        iv = float(iv_map.get(feat, 0.0))
        suspicious = iv > cfg.selection.iv_max_suspicious
        if iv < cfg.selection.iv_min:
            decisions[feat] = {
                "variable": feat,
                "iv": round(iv, 6),
                "suspicious_iv": suspicious,
                "status": "dropped",
                "reason": f"IV ({iv:.4f}) below iv_min ({cfg.selection.iv_min})",
            }
        elif X_woe_train[feat].nunique(dropna=False) <= 1:
            decisions[feat] = {
                "variable": feat,
                "iv": round(iv, 6),
                "suspicious_iv": suspicious,
                "status": "dropped",
                "reason": "Constant WoE feature (single bin)",
            }
        else:
            candidates.append(feat)
            decisions[feat] = {
                "variable": feat,
                "iv": round(iv, 6),
                "suspicious_iv": suspicious,
                "status": "kept",
                "reason": "Passed IV, correlation, and VIF checks",
            }
            if suspicious:
                logger.warning("Feature '%s' has suspiciously high IV=%.4f", feat, iv)

    # 2. Pairwise Pearson correlation filter (drop lower-IV member)
    if len(candidates) > 1:
        corr_matrix = X_woe_train[candidates].corr().abs()
        dropped_corr: set[str] = set()
        # Sort pairs by descending correlation
        pairs: list[tuple[float, str, str]] = []
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                c1, c2 = candidates[i], candidates[j]
                r = float(corr_matrix.loc[c1, c2])
                if not np.isnan(r) and r > cfg.selection.corr_threshold:
                    pairs.append((r, c1, c2))
        pairs.sort(reverse=True, key=lambda t: t[0])

        for r, c1, c2 in pairs:
            if c1 in dropped_corr or c2 in dropped_corr:
                continue
            loser, winner = (c1, c2) if iv_map[c1] < iv_map[c2] else (c2, c1)
            dropped_corr.add(loser)
            decisions[loser]["status"] = "dropped"
            decisions[loser]["reason"] = (
                f"Correlation |r|={r:.3f} > {cfg.selection.corr_threshold} with '{winner}' "
                f"(lower IV: {iv_map[loser]:.4f} vs {iv_map[winner]:.4f})"
            )
        candidates = [c for c in candidates if c not in dropped_corr]

    # 3. Iterative VIF filter
    while len(candidates) > 1:
        mat = X_woe_train[candidates].to_numpy(dtype=float)
        # Add intercept column for standard VIF computation
        mat_with_const = np.column_stack([np.ones(len(mat)), mat])
        vifs: list[tuple[float, str]] = []
        for idx, feat in enumerate(candidates):
            vif_val = float(variance_inflation_factor(mat_with_const, idx + 1))
            vifs.append((vif_val, feat))
        max_vif, worst_feat = max(vifs, key=lambda t: t[0])
        if max_vif <= cfg.selection.vif_max:
            break
        candidates.remove(worst_feat)
        decisions[worst_feat]["status"] = "dropped"
        decisions[worst_feat][
            "reason"
        ] = f"VIF={max_vif:.2f} exceeds vif_max ({cfg.selection.vif_max})"

    # Sort kept features by descending IV
    selected = sorted(candidates, key=lambda c: iv_map[c], reverse=True)
    report = sorted(decisions.values(), key=lambda d: d["iv"], reverse=True)
    return selected, report


def save_selection_report(report: list[dict[str, Any]], artifacts_dir: Path) -> Path:
    """Persist selection report to artifacts/reports/feature_selection.json."""
    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "feature_selection.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path
