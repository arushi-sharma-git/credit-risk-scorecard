# Credit Risk Scorecard — Interview Cheat Sheet

One-page technical study guide for walking a recruiter or credit-scoring analytics interviewer through this project.

---

## 1. Core Credit-Risk Definitions (Memorize These)

| Metric / Concept | Formula / Definition | How We Used It |
|---|---|---|
| **WoE (Weight of Evidence)** | `WoE = ln(%good_bin / %bad_bin)` | Maps numeric & categorical bins onto a linear log-odds scale. Higher WoE = safer borrower (`0.5` smoothing avoids `ln(0)`). |
| **IV (Information Value)** | `IV = Σ (%good_bin − %bad_bin) × WoE_bin` | Ranks univariate predictive power. Rules of thumb: `<0.02` useless (dropped 15 vars), `0.02–0.10` weak/moderate (all 9 kept vars), `>0.50` suspicious leakage check. |
| **Gini Coefficient** | `Gini = 2 × AUC − 1` | Standard bank rank-order metric (`0` = random, `1` = perfect). Scorecard test Gini = `0.2776`; Challenger = `0.3497`. |
| **KS (Kolmogorov-Smirnov)** | `max |CumBad% − CumGood%|` across score | Maximum separation between good and bad CDFs. Scorecard test KS = `20.12%` at score `544.3`; Challenger = `25.13%`. |
| **PSI (Population Stability Index)** | `Σ (actual% − expected%) × ln(actual% / expected%)` | Measures distribution shift vs. train quantiles. `<0.10` stable, `0.10–0.25` warning, `>=0.25` alert. Score PSI = `0.0237` (stable). |
| **Calibration** | Observed default rate vs. predicted PD (`Brier`, `Log Loss`, `Intercept`, `Slope`) | Isotonic regression fit on 2015 valid improved 2016 test Brier (`0.1593 → 0.1562`), while positive test intercept (`0.523`) flagged the 2015→2016 default rate jump. |

---

## 2. Key Design Decisions ("Why Did You Do It That Way?")

- **Why an out-of-time split (`2012–14` train / `2015` valid / `2016` test) instead of random K-fold?**
  Random splits leak macroeconomic conditions and vintage behavior from the future into training. In banking, models are trained on past cohorts and deployed on future cohorts; out-of-time testing exposed a genuine default rate increase (`13.25%` → `19.85%`) that random CV would hide.
- **Why filter to 36-month loans only?**
  Lending Club data ends in 2018 Q4. Recent 60-month loans (2015–2016) have not completed their full 5-year outcome window, creating **maturity bias** (under-counting late defaults). Filtering to 36-month loans through 2016 ensures resolved outcomes.
- **Why exclude Lending Club `grade` / `sub_grade` / `int_rate` and `FICO` by default?**
  `grade` and `int_rate` are *outputs* of Lending Club's own underwriting model—using them means predicting with someone else's score. FICO is an external bureau score. Excluding both forces the scorecard to learn directly from borrower fundamentals (`0.6388` AUC), while ablations honestly quantify their lift (`+0.0202` with FICO; `+0.0459` with LC grade).
- **Why monotonic constraints on the LightGBM challenger?**
  Regulators and risk committees require explainable, consistent directionality (higher `dti` or `revol_util` must never lower predicted risk). Constraints also cut overfitting dramatically: unconstrained LightGBM dropped from `0.7555` train AUC to `0.6916` test AUC, whereas monotonic LightGBM generalized smoothly (`0.6860` train → `0.6748` test).
- **Why positive scorecard coefficients & points scaling (`base=600`, `odds=50:1`, `PDO=20`)?**
  Because we target `good = 1` with `WoE = ln(%good / %bad)`, every regression coefficient `β_i` must be positive (`>0`). Each `+20` points doubles the good-to-bad odds, giving business teams an intuitive linear additive points table.

---

## 3. Top Three Leakage Columns Found & Removed

Out of 42 flagged post-origination/identifier columns across 151 raw fields:
1. **`total_pymnt` / `total_rec_prncp`** — cumulative payments received *after* origination (a Charged Off loan stops paying early).
2. **`recoveries` / `collection_recovery_fee`** — post-charge-off recovery cashflows (strictly zero for Fully Paid loans; near-100% target proxy).
3. **`last_fico_range_high` / `last_pymnt_amnt` / `out_prncp`** — updated bureau pull and payment state recorded months/years *after* loan issue.

---

## 4. Explaining the Results in Plain Language

> "On 2.26M Lending Club loans, I filtered to 821k resolved 36-month loans across 2012–2016 and built a 9-feature WoE scorecard without using Lending Club's own grade or external FICO. On the 2016 out-of-time test set, the interpretable scorecard achieves `0.6388` AUC (`20.1%` KS): at a 70% approval cutoff (score ≥ `538.7`), it lowers the portfolio bad rate from `19.85%` to `15.73%` and avoids `20,538` defaults (`44.5%` of all bads). A monotonic LightGBM challenger improves AUC by `+0.036` (`0.6748`), confirming how much non-linear signal exists while keeping directional sanity and SHAP adverse reason codes. Population stability stays well below alert thresholds (score PSI `0.024`), with only `mort_acc` showing a warning (`0.122`) due to its mid-2012 rollout."
