"""Custom Weight of Evidence (WoE) binning with monotonic enforcement."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scorecard.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class BinRecord:
    """Single bin metadata and statistics."""

    bin_label: str
    count: int
    good: int
    bad: int
    bad_rate: float
    woe: float
    iv_contribution: float
    lower: float | None = None
    upper: float | None = None
    categories: list[str] = field(default_factory=list)
    includes_missing: bool = False
    is_missing_bin: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_label": self.bin_label,
            "lower": self.lower,
            "upper": self.upper,
            "categories": self.categories,
            "includes_missing": self.includes_missing,
            "is_missing_bin": self.is_missing_bin,
            "count": self.count,
            "good": self.good,
            "bad": self.bad,
            "bad_rate": round(self.bad_rate, 6),
            "woe": round(self.woe, 6),
            "iv_contribution": round(self.iv_contribution, 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BinRecord:
        return cls(**data)


def _compute_woe_iv(
    good: int, bad: int, total_good: int, total_bad: int, smooth: float = 0.5
) -> tuple[float, float]:
    """Compute WoE = ln(%good / %bad) and IV contribution with zero-cell smoothing."""
    g = float(good)
    b = float(bad)
    tg = float(total_good)
    tb = float(total_bad)
    if g == 0.0 or b == 0.0:
        g += smooth
        b += smooth
        tg += smooth
        tb += smooth
    pct_good = g / max(tg, 1e-12)
    pct_bad = b / max(tb, 1e-12)
    woe = float(np.log(pct_good / pct_bad))
    iv = float((pct_good - pct_bad) * woe)
    return woe, iv


def _format_interval_label(lo: float | None, hi: float | None, includes_missing: bool) -> str:
    lo_str = "-inf" if lo is None or np.isneginf(lo) else f"{lo:.4g}"
    hi_str = "+inf" if hi is None or np.isposinf(hi) else f"{hi:.4g}"
    base = f"({lo_str}, {hi_str}]"
    return f"{base} + Missing" if includes_missing else base


class FeatureWoEBinner:
    """WoE binner for a single numeric or categorical feature."""

    def __init__(
        self,
        feature: str,
        feature_type: str,
        max_prebins: int = 20,
        min_bin_fraction: float = 0.05,
        max_bins: int = 8,
        enforce_monotonic: bool = True,
    ) -> None:
        self.feature = feature
        self.feature_type = feature_type  # "numeric" or "categorical"
        self.max_prebins = max_prebins
        self.min_bin_fraction = min_bin_fraction
        self.max_bins = max_bins
        self.enforce_monotonic = enforce_monotonic
        self.bins: list[BinRecord] = []
        self.total_iv: float = 0.0
        self.fallback_woe: float = 0.0
        self.missing_woe: float = 0.0

    def fit(self, series: pd.Series, y_bad: pd.Series) -> FeatureWoEBinner:
        y = pd.Series(y_bad).astype(int).reset_index(drop=True)
        s = pd.Series(series).reset_index(drop=True)
        total_bad = int(y.sum())
        total_good = int(len(y) - total_bad)
        if total_bad == 0 or total_good == 0:
            raise ValueError(
                f"Feature '{self.feature}': target must contain both good and bad cases"
            )

        if self.feature_type == "numeric":
            self._fit_numeric(s, y, total_good, total_bad)
        else:
            self._fit_categorical(s, y, total_good, total_bad)

        self.total_iv = float(sum(b.iv_contribution for b in self.bins))
        # Set missing / fallback WoE cleanly
        missing_bins = [b for b in self.bins if b.is_missing_bin or b.includes_missing]
        self.missing_woe = missing_bins[0].woe if missing_bins else 0.0
        other_bins = [b for b in self.bins if "OTHER" in b.categories]
        if other_bins:
            self.fallback_woe = other_bins[0].woe
        elif missing_bins:
            self.fallback_woe = missing_bins[0].woe
        else:
            self.fallback_woe = 0.0
        return self

    def _fit_numeric(self, s: pd.Series, y: pd.Series, total_good: int, total_bad: int) -> None:
        s_num = pd.to_numeric(s, errors="coerce")
        missing_mask = s_num.isna()
        non_missing = s_num.loc[~missing_mask]
        y_non_missing = y.loc[~missing_mask]

        n_total = len(s_num)
        min_count = max(1, int(np.ceil(self.min_bin_fraction * n_total)))

        # Build quantile prebins
        if len(non_missing) == 0:
            raw_groups: list[dict[str, Any]] = []
        else:
            qs = np.linspace(0.0, 1.0, self.max_prebins + 1)
            edges = np.unique(np.quantile(non_missing.to_numpy(), qs))
            if len(edges) <= 2:
                raw_groups = [
                    {
                        "lower": float("-inf"),
                        "upper": float("inf"),
                        "good": int((y_non_missing == 0).sum()),
                        "bad": int((y_non_missing == 1).sum()),
                        "includes_missing": False,
                    }
                ]
            else:
                inner_edges = edges[1:-1]
                full_edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
                bin_idx = np.searchsorted(inner_edges, non_missing.to_numpy(), side="left")
                raw_groups = []
                for idx in range(len(full_edges) - 1):
                    mask_i = bin_idx == idx
                    if not mask_i.any():
                        continue
                    yi = y_non_missing.iloc[mask_i]
                    raw_groups.append(
                        {
                            "lower": float(full_edges[idx]),
                            "upper": float(full_edges[idx + 1]),
                            "good": int((yi == 0).sum()),
                            "bad": int((yi == 1).sum()),
                            "includes_missing": False,
                        }
                    )

        def refresh_stats(groups: list[dict[str, Any]]) -> None:
            for g in groups:
                g["count"] = g["good"] + g["bad"]
                woe, iv = _compute_woe_iv(g["good"], g["bad"], total_good, total_bad)
                g["woe"] = woe
                g["iv"] = iv

        def merge_pair(groups: list[dict[str, Any]], i: int) -> None:
            left, right = groups[i], groups[i + 1]
            merged = {
                "lower": left["lower"],
                "upper": right["upper"],
                "good": left["good"] + right["good"],
                "bad": left["bad"] + right["bad"],
                "includes_missing": left["includes_missing"] or right["includes_missing"],
            }
            groups[i : i + 2] = [merged]
            refresh_stats(groups)

        refresh_stats(raw_groups)

        # 1. Merge bins smaller than min_count
        while len(raw_groups) > 1:
            small_indices = [i for i, g in enumerate(raw_groups) if g["count"] < min_count]
            if not small_indices:
                break
            idx = min(small_indices, key=lambda i: raw_groups[i]["count"])
            if idx == 0:
                merge_pair(raw_groups, 0)
            elif idx == len(raw_groups) - 1:
                merge_pair(raw_groups, idx - 1)
            else:
                diff_left = abs(raw_groups[idx]["woe"] - raw_groups[idx - 1]["woe"])
                diff_right = abs(raw_groups[idx]["woe"] - raw_groups[idx + 1]["woe"])
                merge_pair(raw_groups, idx - 1 if diff_left <= diff_right else idx)

        # 2. Enforce max_bins
        while len(raw_groups) > self.max_bins:
            best_i = min(
                range(len(raw_groups) - 1),
                key=lambda i: abs(raw_groups[i]["woe"] - raw_groups[i + 1]["woe"]),
            )
            merge_pair(raw_groups, best_i)

        # 3. Enforce monotonicity on non-missing bins
        if self.enforce_monotonic and len(raw_groups) > 2:
            woes = np.array([g["woe"] for g in raw_groups])
            corr, _ = spearmanr(np.arange(len(woes)), woes)
            increasing = True if np.isnan(corr) or corr >= 0 else False
            while len(raw_groups) > 2:
                woes = [g["woe"] for g in raw_groups]
                if increasing:
                    violations = [i for i in range(len(woes) - 1) if woes[i] > woes[i + 1]]
                else:
                    violations = [i for i in range(len(woes) - 1) if woes[i] < woes[i + 1]]
                if not violations:
                    break
                best_v = min(
                    violations,
                    key=lambda i: abs(raw_groups[i]["woe"] - raw_groups[i + 1]["woe"]),
                )
                merge_pair(raw_groups, best_v)

        # 4. Handle Missing bin
        final_bins: list[BinRecord] = []
        miss_count = int(missing_mask.sum())
        if miss_count > 0:
            y_miss = y.loc[missing_mask]
            m_good = int((y_miss == 0).sum())
            m_bad = int((y_miss == 1).sum())
            m_woe, m_iv = _compute_woe_iv(m_good, m_bad, total_good, total_bad)

            # Merge only if too small AND statistically similar (|dWoE| < 0.15)
            if raw_groups and miss_count < min_count:
                closest_idx = min(
                    range(len(raw_groups)), key=lambda i: abs(raw_groups[i]["woe"] - m_woe)
                )
                if abs(raw_groups[closest_idx]["woe"] - m_woe) < 0.15:
                    raw_groups[closest_idx]["good"] += m_good
                    raw_groups[closest_idx]["bad"] += m_bad
                    raw_groups[closest_idx]["includes_missing"] = True
                    refresh_stats(raw_groups)
                    miss_count = 0  # merged

            if miss_count > 0:
                final_bins.append(
                    BinRecord(
                        bin_label="Missing",
                        count=miss_count,
                        good=m_good,
                        bad=m_bad,
                        bad_rate=m_bad / miss_count,
                        woe=m_woe,
                        iv_contribution=m_iv,
                        is_missing_bin=True,
                        includes_missing=True,
                    )
                )

        for g in raw_groups:
            lo = None if np.isneginf(g["lower"]) else g["lower"]
            hi = None if np.isposinf(g["upper"]) else g["upper"]
            cnt = g["count"]
            final_bins.append(
                BinRecord(
                    bin_label=_format_interval_label(g["lower"], g["upper"], g["includes_missing"]),
                    lower=lo,
                    upper=hi,
                    includes_missing=g["includes_missing"],
                    count=cnt,
                    good=g["good"],
                    bad=g["bad"],
                    bad_rate=g["bad"] / max(cnt, 1),
                    woe=g["woe"],
                    iv_contribution=g["iv"],
                )
            )
        self.bins = final_bins

    def _fit_categorical(self, s: pd.Series, y: pd.Series, total_good: int, total_bad: int) -> None:
        missing_mask = s.isna()
        n_total = len(s)
        min_count = max(1, int(np.ceil(self.min_bin_fraction * n_total)))

        non_miss = s.loc[~missing_mask].astype(str)
        y_non_miss = y.loc[~missing_mask]

        groups: list[dict[str, Any]] = []
        if len(non_miss) > 0:
            df_tmp = pd.DataFrame({"cat": non_miss, "bad": y_non_miss})
            agg = df_tmp.groupby("cat")["bad"].agg(count="count", bad="sum").reset_index()
            agg["good"] = agg["count"] - agg["bad"]
            agg["bad_rate"] = agg["bad"] / agg["count"]
            agg = agg.sort_values("bad_rate")

            for row in agg.itertuples(index=False):
                woe, iv = _compute_woe_iv(int(row.good), int(row.bad), total_good, total_bad)
                groups.append(
                    {
                        "categories": [str(row.cat)],
                        "good": int(row.good),
                        "bad": int(row.bad),
                        "count": int(row.count),
                        "woe": woe,
                        "iv": iv,
                        "includes_missing": False,
                    }
                )

        def refresh_cat(grps: list[dict[str, Any]]) -> None:
            for g in grps:
                g["count"] = g["good"] + g["bad"]
                woe, iv = _compute_woe_iv(g["good"], g["bad"], total_good, total_bad)
                g["woe"] = woe
                g["iv"] = iv

        def merge_cat(grps: list[dict[str, Any]], i: int) -> None:
            left, right = grps[i], grps[i + 1]
            merged = {
                "categories": left["categories"] + right["categories"],
                "good": left["good"] + right["good"],
                "bad": left["bad"] + right["bad"],
                "includes_missing": left["includes_missing"] or right["includes_missing"],
            }
            grps[i : i + 2] = [merged]
            refresh_cat(grps)

        # Merge small categories into closest neighbor by WoE
        while len(groups) > 1:
            small_indices = [i for i, g in enumerate(groups) if g["count"] < min_count]
            if not small_indices:
                break
            idx = min(small_indices, key=lambda i: groups[i]["count"])
            if idx == 0:
                merge_cat(groups, 0)
            elif idx == len(groups) - 1:
                merge_cat(groups, idx - 1)
            else:
                dl = abs(groups[idx]["woe"] - groups[idx - 1]["woe"])
                dr = abs(groups[idx]["woe"] - groups[idx + 1]["woe"])
                merge_cat(groups, idx - 1 if dl <= dr else idx)

        # Enforce max_bins
        while len(groups) > self.max_bins:
            best_i = min(
                range(len(groups) - 1),
                key=lambda i: abs(groups[i]["woe"] - groups[i + 1]["woe"]),
            )
            merge_cat(groups, best_i)

        final_bins: list[BinRecord] = []
        miss_count = int(missing_mask.sum())
        if miss_count > 0:
            y_miss = y.loc[missing_mask]
            m_good = int((y_miss == 0).sum())
            m_bad = int((y_miss == 1).sum())
            m_woe, m_iv = _compute_woe_iv(m_good, m_bad, total_good, total_bad)
            if groups and miss_count < min_count:
                closest_idx = min(range(len(groups)), key=lambda i: abs(groups[i]["woe"] - m_woe))
                if abs(groups[closest_idx]["woe"] - m_woe) < 0.15:
                    groups[closest_idx]["good"] += m_good
                    groups[closest_idx]["bad"] += m_bad
                    groups[closest_idx]["includes_missing"] = True
                    refresh_cat(groups)
                    miss_count = 0
            if miss_count > 0:
                final_bins.append(
                    BinRecord(
                        bin_label="Missing",
                        count=miss_count,
                        good=m_good,
                        bad=m_bad,
                        bad_rate=m_bad / miss_count,
                        woe=m_woe,
                        iv_contribution=m_iv,
                        is_missing_bin=True,
                        includes_missing=True,
                    )
                )

        for g in groups:
            cats = sorted(g["categories"])
            label = ", ".join(cats[:4]) + (f" (+{len(cats) - 4})" if len(cats) > 4 else "")
            if g["includes_missing"]:
                label += " + Missing"
            cnt = g["count"]
            final_bins.append(
                BinRecord(
                    bin_label=label,
                    categories=cats,
                    includes_missing=g["includes_missing"],
                    count=cnt,
                    good=g["good"],
                    bad=g["bad"],
                    bad_rate=g["bad"] / max(cnt, 1),
                    woe=g["woe"],
                    iv_contribution=g["iv"],
                )
            )
        self.bins = final_bins

    def assign_bin(self, value: Any) -> BinRecord | None:
        """Return the matching BinRecord for a single raw value."""
        if pd.isna(value):
            for b in self.bins:
                if b.is_missing_bin or b.includes_missing:
                    return b
            return None

        if self.feature_type == "numeric":
            val = float(value)
            for b in self.bins:
                if b.is_missing_bin:
                    continue
                lo = float("-inf") if b.lower is None else b.lower
                hi = float("inf") if b.upper is None else b.upper
                if lo < val <= hi or (np.isneginf(lo) and val <= hi):
                    return b
            return None

        val_str = str(value).strip()
        for b in self.bins:
            if val_str in b.categories:
                return b
        for b in self.bins:
            if "OTHER" in b.categories:
                return b
        return None

    def transform(self, series: pd.Series) -> pd.Series:
        """Map raw values in series to WoE values."""
        if self.feature_type == "numeric":
            s_num = pd.to_numeric(series, errors="coerce")
            result = pd.Series(self.missing_woe, index=series.index, dtype="float64")
            non_missing_mask = s_num.notna()
            vals = s_num.loc[non_missing_mask].to_numpy()
            mapped = np.full(len(vals), self.fallback_woe, dtype="float64")
            for b in self.bins:
                if b.is_missing_bin:
                    continue
                lo = -np.inf if b.lower is None else b.lower
                hi = np.inf if b.upper is None else b.upper
                mask = (vals > lo) & (vals <= hi)
                if np.isneginf(lo):
                    mask = vals <= hi
                mapped[mask] = b.woe
            result.loc[non_missing_mask] = mapped
            return result

        # Categorical mapping
        cat_to_woe: dict[str, float] = {}
        for b in self.bins:
            for c in b.categories:
                cat_to_woe[c] = b.woe

        s_str = series.astype("object")
        result = pd.Series(self.fallback_woe, index=series.index, dtype="float64")
        miss_mask = series.isna()
        result.loc[miss_mask] = self.missing_woe
        non_miss = s_str.loc[~miss_mask].astype(str).str.strip()
        result.loc[~miss_mask] = non_miss.map(
            lambda c: cat_to_woe.get(c, self.fallback_woe)
        ).astype("float64")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "feature_type": self.feature_type,
            "total_iv": round(self.total_iv, 6),
            "missing_woe": round(self.missing_woe, 6),
            "fallback_woe": round(self.fallback_woe, 6),
            "bins": [b.to_dict() for b in self.bins],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureWoEBinner:
        obj = cls(feature=data["feature"], feature_type=data["feature_type"])
        obj.total_iv = float(data["total_iv"])
        obj.missing_woe = float(data["missing_woe"])
        obj.fallback_woe = float(data["fallback_woe"])
        obj.bins = [BinRecord.from_dict(b) for b in data["bins"]]
        return obj


class WoEBinner:
    """Collection of per-feature WoE binners with fit/transform and JSON persistence."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or Settings()
        self.feature_binners: dict[str, FeatureWoEBinner] = {}

    def fit(
        self,
        X: pd.DataFrame,
        y_bad: pd.Series,
        non_monotonic_features: set[str] | None = None,
    ) -> WoEBinner:
        non_mono = non_monotonic_features or set()
        self.feature_binners = {}
        for col in X.columns:
            if col == "bad":
                continue
            is_num = pd.api.types.is_numeric_dtype(X[col])
            ftype = "numeric" if is_num else "categorical"
            enforce_mono = self.cfg.binning.enforce_monotonic and (col not in non_mono) and is_num
            fb = FeatureWoEBinner(
                feature=col,
                feature_type=ftype,
                max_prebins=self.cfg.binning.max_prebins,
                min_bin_fraction=self.cfg.binning.min_bin_fraction,
                max_bins=self.cfg.binning.max_bins,
                enforce_monotonic=enforce_mono,
            ).fit(X[col], y_bad)
            self.feature_binners[col] = fb
        return self

    def transform(self, X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        cols = features if features is not None else list(self.feature_binners.keys())
        out = pd.DataFrame(index=X.index)
        for col in cols:
            if col not in self.feature_binners:
                raise KeyError(f"Feature '{col}' not found in fitted WoEBinner")
            raw_series = X[col] if col in X.columns else pd.Series(np.nan, index=X.index)
            out[col] = self.feature_binners[col].transform(raw_series)
        return out

    def iv_summary(self) -> pd.DataFrame:
        rows = [
            {
                "feature": name,
                "feature_type": fb.feature_type,
                "n_bins": len(fb.bins),
                "iv": fb.total_iv,
            }
            for name, fb in self.feature_binners.items()
        ]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def save(self, artifacts_dir: Path) -> Path:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        out_path = artifacts_dir / "binning_tables.json"
        payload = {name: fb.to_dict() for name, fb in self.feature_binners.items()}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, artifacts_dir: Path, cfg: Settings | None = None) -> WoEBinner:
        in_path = artifacts_dir / "binning_tables.json"
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        binner = cls(cfg)
        binner.feature_binners = {
            name: FeatureWoEBinner.from_dict(data) for name, data in payload.items()
        }
        return binner
