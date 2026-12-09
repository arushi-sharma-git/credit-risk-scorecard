# Model Development Document: End-to-End Credit Risk Scorecard

**Model Version:** 1.0.0  
**Training Date:** 2026-12-09  
**Dataset:** Lending Club Accepted Loans (2007–2018 Q4)  
**Primary Champion:** WoE Logistic Regression Scorecard  
**Challenger:** Monotonic-Constrained LightGBM  

---

## 1. Objective and Scope

This document details the end-to-end development, validation, calibration, stability monitoring, and governance assessment of a points-based **Credit Risk Scorecard** and a **LightGBM Challenger** built to estimate probability of default (PD) at loan origination.

### Scope
- **Prediction target:** Binary default outcome (`bad = 1` for `Charged Off`, `Default`, or `Does not meet the credit policy. Status:Charged Off`; `bad = 0` for `Fully Paid` or `Does not meet the credit policy. Status:Fully Paid`).
- **Universe:** Resolved 36-month Lending Club loans issued in `2012–2016` (`821,849` total loans across train, validation, and out-of-time test splits).
- **Intended use:** Portfolio analytics, origination underwriting decision support, risk-band segmentation, and adverse action reason code generation.
- **Out of scope:** Production underwriting without regulatory legal review, reject inference on declined applications, and automated credit decisions without human governance.

---

## 2. Data

### 2.1 Source & Scale
- **Raw file:** `data/raw/accepted_2007_to_2018Q4.csv`
- **Raw dimensions:** `2,260,701` rows × `151` columns (`3,134.31 MB` estimated unoptimized pandas memory footprint).
- **Duplicate IDs:** `0` duplicate `id` values across `2,260,701` non-null identifiers.

### 2.2 Target Definition & Resolution Breakdown
Loans whose outcomes are not yet final (`Current`, `Late (16-30 days)`, `Late (31-120 days)`, `In Grace Period`, `Missing`) are excluded to prevent right-censoring bias.

| `loan_status` | Count | Mapping |
|---|---:|---|
| `Fully Paid` | 1,076,751 | Good (`bad = 0`) |
| `Does not meet the credit policy. Status:Fully Paid` | 1,988 | Good (`bad = 0`) |
| `Charged Off` | 268,559 | Bad (`bad = 1`) |
| `Does not meet the credit policy. Status:Charged Off` | 761 | Bad (`bad = 1`) |
| `Default` | 40 | Bad (`bad = 1`) |
| `Current` | 878,317 | Dropped (unresolved) |
| `Late (31-120 days)` | 21,467 | Dropped (unresolved) |
| `In Grace Period` | 8,436 | Dropped (unresolved) |
| `Late (16-30 days)` | 4,349 | Dropped (unresolved) |
| `Missing` | 33 | Dropped (unresolved) |

- **Resolved population:** `1,348,099` loans (`1,078,739` good; `269,360` bad; **19.98% overall bad rate**).

### 2.3 Leakage Exclusions & Audit Findings
The streaming audit (`docs/data_audit.md`) flagged **42 post-origination / identifier columns** (`total_pymnt`, `total_rec_prncp`, `recoveries`, `last_pymnt_amnt`, `last_fico_range_high`, `out_prncp`, `hardship_*`, `settlement_*`, `funded_amnt`, `policy_code`, `url`, `id`, `member_id`, `loan_status`, etc.) and **42 columns exceeding 60% missingness** (`member_id` at 100%, hardship/settlement fields >98%, joint-application fields >94%).

By default, **Lending Club's own underwriting outputs** (`grade`, `sub_grade`, `int_rate`) and **external bureau FICO scores** (`fico_range_low`, `fico_range_high`) are excluded from the primary models so the scorecard learns directly from borrower fundamentals rather than proxying a third-party score. Both are evaluated separately in Section 7 ablations.

### 2.4 Cleaning Log Summary (`artifacts/cleaning_log.json`)
All stateful transformations were fit strictly on the `2012–2014` training split and applied unchanged to validation and test:

| Step | Columns | Rows Affected | Rationale |
|---|---|---:|---|
| `target_resolution_filter` | `loan_status` | 912,602 | Keep only final resolved outcomes |
| `deduplicate_id` | `id` | 0 | Ensure unique loan records |
| `filter_term_and_drop_constant` | `term` | 324,893 | Restrict to 36-month loans to avoid maturity bias |
| `stateless_parsing_and_engineering` | `int_rate`, `revol_util`, `emp_length`, `emp_length_missing`, `credit_history_months`, `loan_to_income`, `installment_to_income` | 1,023,206 | Cast percentages/dates; derive credit age and financial ratios |
| `drop_leakage_text_and_disabled_ablations` | `earliest_cr_line`, `fico_range_*`, `grade`, `sub_grade`, `int_rate`, `id`, `issue_d`, `loan_status` | 0 | Remove leakage, identifiers, raw dates, disabled ablations |
| `drop_high_missing_columns` | *(none dropped among whitelist)* | 0 | Exempt `mths_since_last_delinq` / `mths_since_last_record` as meaningful missingness |
| `fit_winsorization_bounds` | 18 numeric features | 75,147 | Clip outliers at train 1st and 99th percentiles (e.g., `annual_inc` [18k, 244k], `dti` [1.98, 34.63]) |
| `fit_rare_category_merge` | 5 categorical features | 0 | Merge levels below 0.50% (and `ANY`/`NONE`) into `OTHER` based on train shares |

---

## 3. Sampling and Time-Based Split

To simulate real deployment across macroeconomic regimes without temporal leakage, the dataset is partitioned strictly by origination year (`issue_d`):

| Split | Period | Rows | Good | Bad | Bad Rate | Purpose |
|---|---|---:|---:|---:|---:|---|
| **Train** | 2012–2014 (`2012-01` to `2014-12`) | 306,462 | 265,866 | 40,596 | 13.25% | Fit cleaner, WoE bins, scorecard, LightGBM trees |
| **Validation** | 2015 (`2015-01` to `2015-12`) | 283,026 | 240,894 | 42,132 | 14.89% | Early stopping, LightGBM tuning, isotonic calibration |
| **Test (OOT)** | 2016 (`2016-01` to `2016-12`) | 232,361 | 186,241 | 46,120 | 19.85% | Single-touch final out-of-time evaluation |

### Maturity Bias Mitigation
Lending Club data ends in 2018 Q4. Including 60-month loans originated in 2015–2016 would systematically under-represent late defaults because those loans have not completed their 5-year performance window, while 2017–2018 36-month loans are still predominantly `Current`. Restricting the scope to **36-month loans** through **2016** ensures nearly every cohort has reached full maturity by 2018 Q4. Note that the resolved bad rate rises from `13.25%` (2012–2014) to `19.85%` (2016), reflecting credit-cycle loosening and vintage mix shift—a critical finding observed in calibration (Section 8).

---

## 4. Variable Selection

Starting from 25 application-time candidate features (including engineered ratios and missingness flags), WoE binning was fit on the training split using quantile pre-binning (`max_prebins=20`), minimum bin size `5%`, `max_bins=8`, and monotonic WoE enforcement on ordered numeric fields.

### Selection Funnel (`artifacts/reports/feature_selection.json`)
1. **Information Value Filter (`iv_min = 0.02`, `iv_max_suspicious = 0.50`):**
   - **15 features dropped** for `IV < 0.02`: `revol_bal` (`0.0179`), `emp_length` (`0.0173`), `addr_state` (`0.0131`), `total_acc` (`0.0096`), `verification_status` (`0.0092`), `loan_amnt` (`0.0079`), `mths_since_last_record` (`0.0025`), `delinq_2yrs` (`0.0011`), `mths_since_last_delinq` (`0.0011`), `installment` (`0.0005`), `open_acc` (`0.0002`), and zero-IV single-bin variables `application_type`, `emp_length_missing`, `pub_rec`, `pub_rec_bankruptcies`.
   - **0 features flagged** above `iv_max_suspicious = 0.50`.
2. **Pairwise Correlation Filter (`|r| > 0.70`):**
   - `loan_to_income` (IV `0.0439`) was **dropped** due to `|r| = 0.966` with `installment_to_income` (IV `0.0665`).
3. **Iterative VIF Filter (`vif_max = 5.0`):**
   - All remaining **9 variables** passed with VIF ≤ 5.0.

| Rank | Variable | IV | Bins | Points Range | Status |
|---:|---|---:|---:|---|---|
| 1 | `annual_inc` | 0.0871 | 8 | 52 – 68 | Kept |
| 2 | `installment_to_income` | 0.0665 | 8 | 51 – 67 | Kept |
| 3 | `dti` | 0.0474 | 8 | 55 – 66 | Kept |
| 4 | `loan_to_income` | 0.0439 | 8 | — | Dropped (`|r|=0.966` with `installment_to_income`) |
| 5 | `home_ownership` | 0.0390 | 3 | 57 – 63 | Kept |
| 6 | `mort_acc` | 0.0377 | 5 | 59 – 63 | Kept |
| 7 | `revol_util` | 0.0210 | 8 | 54 – 71 | Kept |
| 8 | `credit_history_months` | 0.0205 | 8 | 57 – 62 | Kept |
| 9 | `inq_last_6mths` | 0.0202 | 3 | 48 – 63 | Kept |
| 10 | `purpose` | 0.0202 | 4 | 52 – 66 | Kept |

---

## 5. Scorecard Development

### 5.1 Logistic Regression Fit
An L2-regularized logistic regression (`C = 1.0`) was fit on the 9 selected WoE variables targeting **good (1) vs. bad (0)** under the sign convention `WoE = ln(%good / %bad)`. All 9 coefficients were strictly positive on iteration 1 (`statsmodels.Logit` confirms all p-values `< 1e-12`):

| Variable | Sklearn Coef (`β`) | Statsmodels Coef | Std. Error | z-value | p-value |
|---|---:|---:|---:|---:|---:|
| `const` (`α`) | 1.880164 | 1.880074 | 0.005477 | 343.26 | < 1e-300 |
| `annual_inc` | 0.561555 | 0.574393 | 0.021796 | 26.35 | 4.66e-153 |
| `installment_to_income` | 0.635151 | 0.635477 | 0.022219 | 28.60 | 6.61e-180 |
| `dti` | 0.560054 | 0.557027 | 0.025938 | 21.48 | 2.65e-102 |
| `home_ownership` | 0.516801 | 0.515781 | 0.032091 | 16.07 | 3.99e-58 |
| `mort_acc` | 0.253533 | 0.250329 | 0.034677 | 7.22 | 5.24e-13 |
| `revol_util` | 0.961209 | 0.992567 | 0.039460 | 25.15 | 1.29e-139 |
| `credit_history_months` | 0.372138 | 0.362420 | 0.040577 | 8.93 | 4.20e-19 |
| `inq_last_6mths` | 1.296718 | 1.291597 | 0.037149 | 34.77 | 7.38e-265 |
| `purpose` | 0.988292 | 0.981438 | 0.038420 | 25.54 | 6.26e-144 |

### 5.2 Points Scaling
Using `base_score = 600`, `base_odds = 50:1` (good:bad), and `PDO = 20`:
- `factor = 20 / ln(2) = 28.85390082`
- `offset = 600 − factor × ln(50) = 487.1228762`
- Per-bin points: `points_ij = factor × β_i × WoE_ij + (offset + factor × α) / 9`

The full points lookup table across all 55 bins is persisted in `artifacts/scorecard.json` and exposed in the dashboard.

---

## 6. Challenger Model Development

A LightGBM binary classifier (`bad = 1`) was trained on all **25 cleaned raw features** (20 numeric with native `NaN` handling, 5 native categoricals).

### Monotonic Constraints (`config.yaml`)
- **Risk-increasing (`+1`):** `loan_amnt`, `installment`, `dti`, `delinq_2yrs`, `inq_last_6mths`, `pub_rec`, `revol_util`, `pub_rec_bankruptcies`, `loan_to_income`, `installment_to_income`.
- **Risk-decreasing (`-1`):** `emp_length`, `annual_inc`, `mths_since_last_delinq`, `mths_since_last_record`, `total_acc`, `mort_acc`, `credit_history_months`.
- **Left unconstrained (`0`) with rationale:**
  - `open_acc`: Higher open accounts can indicate established credit access or over-extension depending on balance/income context.
  - `revol_bal`: Large revolving balances correlate with both high-income transactors and distressed revolvers.
  - `emp_length_missing`: Binary missingness indicator where directional risk varies with borrower segment.
  - Categoricals (`home_ownership`, `verification_status`, `purpose`, `addr_state`, `application_type`): LightGBM monotonic constraints apply to ordered numeric features only.

### Hyperparameter Search (Validation AUC Selection)
Four regularized configurations were evaluated using validation early stopping (`learning_rate=0.03`, `early_stopping_rounds=100`):
- **Selected (Trial 3):** `num_leaves=31`, `min_child_samples=500`, `colsample_bytree=0.7`, `subsample=0.8`, `reg_alpha=5.0`, `reg_lambda=10.0`, `best_iteration=518`, `valid_auc=0.665695`.

---

## 7. Performance & Ablations

### 7.1 Champion vs. Challenger Comparison (`artifacts/reports/metrics.json`)

| Model | Split | AUC | Gini | KS | Brier | Log Loss |
|---|---|---:|---:|---:|---:|---:|
| **WoE Scorecard** | Train (2012–14) | 0.6326 | 0.2653 | 0.1925 | 0.1120 | 0.3784 |
| **WoE Scorecard** | Valid (2015) | 0.6284 | 0.2567 | 0.1850 | 0.1240 | 0.4099 |
| **WoE Scorecard** | **Test (2016)** | **0.6388** | **0.2776** | **0.2012** | **0.1593** | **0.5018** |
| **LightGBM (Monotonic)** | Train (2012–14) | 0.6860 | 0.3720 | 0.2689 | 0.1089 | 0.3656 |
| **LightGBM (Monotonic)** | Valid (2015) | 0.6657 | 0.3314 | 0.2379 | 0.1215 | 0.4001 |
| **LightGBM (Monotonic)** | **Test (2016)** | **0.6748** | **0.3497** | **0.2513** | **0.1550** | **0.4866** |
| LightGBM (Unconstrained) | Train (2012–14) | 0.7555 | 0.5110 | 0.3718 | 0.1033 | 0.3453 |
| LightGBM (Unconstrained) | Valid (2015) | 0.6854 | 0.3709 | 0.2689 | 0.1204 | 0.3959 |
| LightGBM (Unconstrained) | Test (2016) | 0.6916 | 0.3832 | 0.2782 | 0.1535 | 0.4818 |

**Key takeaway:** Monotonic LightGBM improves test AUC by `+0.0360` (`0.6748` vs. `0.6388`) by capturing non-linear interactions across all 25 features while cutting train-to-test overfitting gap dramatically compared to unconstrained LightGBM (which drops from `0.7555` train to `0.6916` test, vs. `0.6860` to `0.6748` for the monotonic model).

### 7.2 Feature Ablations (Test Set, 2016)

| Variant | Scorecard Test AUC | Scorecard Test KS | Challenger Test AUC | Challenger Test KS |
|---|---:|---:|---:|---:|
| **Baseline (No FICO, No LC Grade)** | **0.6388** | **0.2012** | **0.6748** | **0.2513** |
| **+ FICO (`fico_avg`)** | 0.6590 | 0.2266 | 0.6824 | 0.2641 |
| **+ Lending Club Grade (`sub_grade`, `int_rate`)** | 0.6847 | 0.2687 | 0.6966 | 0.2862 |

Adding bureau FICO lifts scorecard test AUC by `+0.0202`, and adding Lending Club's proprietary grade/rate lifts it by `+0.0459`, confirming why those fields are isolated in ablations rather than masquerading as borrower-derived scorecard features.

---

## 8. Calibration (`artifacts/reports/calibration.json`)

Isotonic regression was fit on the **2015 validation set** (bad rate `14.89%`) and evaluated on the **2016 test set** (bad rate `19.85%`):

| Model | Stage (Test Set) | Brier | Log Loss | Cal. Intercept | Cal. Slope |
|---|---|---:|---:|---:|---:|
| Scorecard | Before Calibration | 0.15925 | 0.50178 | 0.7100 | 1.0711 |
| Scorecard | After Isotonic (fit on Valid) | 0.15622 | 0.48956 | 0.5230 | 1.0820 |
| Challenger | Before Calibration | 0.15502 | 0.48655 | 0.6006 | 1.0365 |
| Challenger | After Isotonic (fit on Valid) | 0.15249 | 0.47686 | 0.4563 | 1.0514 |

**Diagnostic insight:** On validation (`2015`), isotonic calibration brings intercept/slope to `0.0007 / 1.0004` (scorecard) and `0.0013 / 1.0009` (challenger). On test (`2016`), Brier and log loss still improve (`0.1593 -> 0.1562` and `0.1550 -> 0.1525`), but the positive test calibration intercept (`0.523` / `0.456`) reflects the genuine **+4.96pp regime shift in default rates** from 2015 (`14.89%`) to 2016 (`19.85%`). Rank ordering remains solid (test decile observed bad rate rises monotonically from `8.08%` in decile 10 to `34.84%` in decile 1 for the scorecard).

---

## 9. Reason Codes (`src/scorecard/explain/reason_codes.py`)

- **Scorecard:** Computes `points_lost_i = max_points_in_variable_i − applicant_points_i` and returns up to 4 positive drivers sorted descending.
- **Challenger:** Uses `shap.TreeExplainer` log-odds contributions toward default (`bad = 1`), scaled to score points (`shap_val × factor`) and returns the top 4 positive adverse drivers.
- Both map internal column names to plain-English adverse action descriptions (e.g., `revol_util` → *"High utilization of revolving credit"*).

---

## 10. Stability Monitoring (PSI, `artifacts/reports/psi.json`)

Reference bin edges (10 quantiles for numeric/score, train shares for categoricals) were saved from `2012–2014` (`artifacts/psi_reference.json`) and evaluated against `2015` (valid) and `2016` (test) using thresholds `warn = 0.10`, `alert = 0.25`.

| Variable | Type | PSI (Valid 2015) | Status (Valid) | PSI (Test 2016) | Status (Test) |
|---|---|---:|---|---:|---|
| **`score`** | score | **0.0108** | `stable` | **0.0237** | `stable` |
| `mort_acc` | numeric | 0.1096 | `warning` | 0.1221 | `warning` |
| `revol_util` | numeric | 0.0243 | `stable` | 0.0862 | `stable` |
| `inq_last_6mths` | numeric | 0.0391 | `stable` | 0.0346 | `stable` |
| `dti` | numeric | 0.0279 | `stable` | 0.0286 | `stable` |
| `purpose` | categorical | 0.0062 | `stable` | 0.0243 | `stable` |
| `installment_to_income` | numeric | 0.0062 | `stable` | 0.0211 | `stable` |
| `annual_inc` | numeric | 0.0043 | `stable` | 0.0137 | `stable` |
| `home_ownership` | categorical | 0.0040 | `stable` | 0.0104 | `stable` |
| `credit_history_months` | numeric | 0.0121 | `stable` | 0.0083 | `stable` |

- **Findings:** Overall score PSI is very low (`0.0108` valid, `0.0237` test). Only `mort_acc` enters the `warning` band (`0.1096` / `0.1221`), consistent with the audit's finding that `mort_acc` was introduced mid-2012 (`86%` populated in 2012 vs. `100%` in 2013–2016). No variable exceeds the `0.25` alert threshold.

---

## 11. Fairness Analysis & Limitations (`artifacts/reports/fairness.json`)

> **Explicit Limitation:** Lending Club's public dataset contains **no protected demographic attributes** (no race, gender, age, or national origin). The checks below use application proxies (`addr_state`, income bands, credit-history bands) at an illustrative **70% overall approval cutoff** (score ≥ `538.7`). Proxies are imperfect and cannot establish or rule out fair-lending compliance.

- **`addr_state` (top 10 states + others):** Approval rates range from `67.30%` (FL, AIR `0.9149`) to `73.55%` (NJ, AIR `1.0000`). **Zero states fall below the 0.80 adverse impact threshold.**
- **Income bands:** `<$40k` (`32.10%` approval, AIR `0.3336`, observed bad rate `26.18%`) and `$40k–$65k` (`64.50%` approval, AIR `0.6703`, observed bad rate `20.86%`) fall below `0.80` relative to `>$100k` (`96.23%` approval, observed bad rate `14.76%`).
- **Credit history bands:** `<7 yrs` (`44.22%` approval, AIR `0.5504`, bad rate `24.44%`) and `7–12 yrs` (`60.73%` approval, AIR `0.7560`, bad rate `22.01%`) fall below `0.80` relative to `20+ yrs` (`80.34%` approval, bad rate `17.78%`).

Because income and credit-history length are direct creditworthiness inputs correlated with observed default risk, lower approval rates reflect risk separation rather than demographic disparate treatment, though disparate impact on correlated protected groups remains a key consideration in real underwriting.

---

## 12. Strategy and Cutoff Analysis (`artifacts/reports/strategy.json`)

Evaluated on the 2016 test set (`232,361` loans; baseline bad rate `19.85%`):

| Target Approval | Score Cutoff | Approved Loans | Approved Bad Rate | Rejected Bad Rate | Bads Avoided (% of Total Bads) |
|---:|---:|---:|---:|---:|---|
| 50% | 546.1 | 116,181 | 13.52% | 26.17% | 30,407 (65.9%) |
| 60% | 542.6 | 139,417 | 14.63% | 27.68% | 25,723 (55.8%) |
| **70%** | **538.7** | **162,654** | **15.73%** | **29.46%** | **20,538 (44.5%)** |
| 80% | 534.2 | 185,889 | 16.92% | 31.57% | 14,669 (31.8%) |
| 90% | 528.0 | 209,130 | 18.18% | 34.84% | 8,093 (17.6%) |

Across the 10 score decile bands (`Band 1`: `487.8–528.0` to `Band 10`: `563.2–586.7`), observed test bad rate drops smoothly from **34.84%** in Band 1 to **8.08%** in Band 10 (a **4.3×** risk separation between lowest and highest deciles).

---

## 13. Limitations and Risks

1. **No reject inference:** Models are trained only on *accepted* Lending Club loans; rejected applicants' counterfactual outcomes are unobserved (selection bias).
2. **Historical data era:** Trained on 2012–2016 US peer-to-peer consumer loans; macroeconomic conditions, inflation, and underwriting practices have shifted materially since 2016.
3. **Single-lender population:** Generalization to other lenders, prime bank cards, or secured products is unverified.
4. **Proxy-only fairness:** Without protected demographic data (or BISG geolocation/surname inference), fair-lending testing is strictly illustrative.
5. **Calibration shift under base-rate drift:** Although rank ordering holds out of time, the 2016 default rate increase (`13.25%` → `19.85%`) creates a positive calibration intercept unless recalibrated on recent vintages.

---

## 14. Monitoring Plan

| Signal | Metric | Warning Trigger | Action / Alert Trigger | Response |
|---|---|---|---|---|
| **Population Stability** | Score & feature PSI vs. train reference | `0.10 <= PSI < 0.25` | `PSI >= 0.25` | Investigate mix shift (e.g., `mort_acc` coverage); evaluate refit if persistent across 2+ quarters |
| **Rank-Order Decay** | Out-of-time AUC / KS | Test AUC drop > 0.02 vs. valid | Test AUC < 0.60 or KS < 0.15 | Audit variable WoE stability and feature drift |
| **PD Calibration Drift** | Calibration intercept & Brier score | `|intercept| > 0.25` | `|intercept| > 0.50` | Refit isotonic/Platt recalibration layer on recent resolved cohort while preserving scorecard points |
| **Overrides & Mix** | Approval rate at fixed cutoff | ±5pp shift from target | ±10pp shift | Review cutoff strategy table against target risk appetite |
