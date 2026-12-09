# Lending Club Data Audit Report

## 1. Dataset Overview
- **Rows:** 2,260,701
- **Columns:** 151
- **Estimated in-memory footprint (unoptimized pandas):** 3,134.31 MB
- **Non-null `id` values:** 2,260,701
- **Duplicate `id` count:** 0

## 2. Target Definition & `loan_status` Breakdown
- **Resolved loans:** 1,348,099
- **Bad (Default / Charged Off):** 269,360
- **Good (Fully Paid):** 1,078,739
- **Overall resolved bad rate:** 19.98%

| `loan_status` | Count | Share |
|---|---:|---:|
| Fully Paid | 1,076,751 | 47.63% |
| Current | 878,317 | 38.85% |
| Charged Off | 268,559 | 11.88% |
| Late (31-120 days) | 21,467 | 0.95% |
| In Grace Period | 8,436 | 0.37% |
| Late (16-30 days) | 4,349 | 0.19% |
| Does not meet the credit policy. Status:Fully Paid | 1,988 | 0.09% |
| Does not meet the credit policy. Status:Charged Off | 761 | 0.03% |
| Default | 40 | 0.00% |
| Missing | 33 | 0.00% |

## 3. High-Missing Columns (> 60%)
Total columns exceeding threshold: **42**

| Column | Missing Rate |
|---|---:|
| `member_id` | 100.00% |
| `orig_projected_additional_accrued_interest` | 99.62% |
| `hardship_reason` | 99.52% |
| `hardship_payoff_balance_amount` | 99.52% |
| `hardship_last_payment_amount` | 99.52% |
| `payment_plan_start_date` | 99.52% |
| `hardship_type` | 99.52% |
| `hardship_status` | 99.52% |
| `hardship_start_date` | 99.52% |
| `deferral_term` | 99.52% |
| `hardship_amount` | 99.52% |
| `hardship_dpd` | 99.52% |
| `hardship_loan_status` | 99.52% |
| `hardship_length` | 99.52% |
| `hardship_end_date` | 99.52% |
| `settlement_status` | 98.49% |
| `debt_settlement_flag_date` | 98.49% |
| `settlement_term` | 98.49% |
| `settlement_percentage` | 98.49% |
| `settlement_date` | 98.49% |
| `settlement_amount` | 98.49% |
| `sec_app_mths_since_last_major_derog` | 98.41% |
| `sec_app_revol_util` | 95.30% |
| `revol_bal_joint` | 95.22% |
| `sec_app_inq_last_6mths` | 95.22% |
| `sec_app_num_rev_accts` | 95.22% |
| `sec_app_open_acc` | 95.22% |
| `sec_app_earliest_cr_line` | 95.22% |
| `sec_app_fico_range_high` | 95.22% |
| `sec_app_mort_acc` | 95.22% |
| `sec_app_open_act_il` | 95.22% |
| `sec_app_fico_range_low` | 95.22% |
| `sec_app_collections_12_mths_ex_med` | 95.22% |
| `sec_app_chargeoff_within_12_mths` | 95.22% |
| `verification_status_joint` | 94.88% |
| `dti_joint` | 94.66% |
| `annual_inc_joint` | 94.66% |
| `desc` | 94.42% |
| `mths_since_last_record` | 84.11% |
| `mths_since_recent_bc_dlq` | 77.01% |
| *(+2 more in JSON)* | |

## 4. Object Columns Looking Numeric (Cast Candidates)
| Column | Sample Values |
|---|---|
| `term` | ' 36 months', ' 36 months', ' 60 months' |

## 5. Leakage Blacklist & Post-Origination Candidates
Identified **42** leakage/identifier columns:

`collection_recovery_fee`, `debt_settlement_flag`, `debt_settlement_flag_date`, `funded_amnt`, `funded_amnt_inv`, `hardship_amount`, `hardship_dpd`, `hardship_end_date`, `hardship_flag`, `hardship_last_payment_amount`, `hardship_length`, `hardship_loan_status`, `hardship_payoff_balance_amount`, `hardship_reason`, `hardship_start_date`, `hardship_status`, `hardship_type`, `id`, `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low`, `last_pymnt_amnt`, `last_pymnt_d`, `loan_status`, `member_id`, `next_pymnt_d`, `out_prncp`, `out_prncp_inv`, `policy_code`, `pymnt_plan`, `recoveries`, `settlement_amount`, `settlement_date`, `settlement_percentage`, `settlement_status`, `settlement_term`, `total_pymnt`, `total_pymnt_inv`, `total_rec_int`, `total_rec_late_fee`, `total_rec_prncp`, `url`

## 6. Whitelist Feature Availability by Issue Year
| Feature | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `loan_amnt` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `installment` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `emp_length` | 100% | 100% | 100% | 97% | 97% | 96% | 96% | 95% | 94% | 94% | 93% | 92% |
| `home_ownership` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `annual_inc` | 99% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `verification_status` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `purpose` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `addr_state` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `dti` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `delinq_2yrs` | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `earliest_cr_line` | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `inq_last_6mths` | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `mths_since_last_delinq` | 94% | 62% | 33% | 36% | 34% | 41% | 44% | 51% | 52% | 53% | 50% | 44% |
| `mths_since_last_record` | 93% | 39% | 5% | 6% | 5% | 3% | 12% | 18% | 18% | 19% | 17% | 13% |
| `open_acc` | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `pub_rec` | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `revol_bal` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `revol_util` | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `total_acc` | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `mort_acc` | 0% | 0% | 0% | 0% | 0% | 86% | 100% | 100% | 100% | 100% | 100% | 100% |
| `pub_rec_bankruptcies` | 3% | 67% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `application_type` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## 7. Structural Break Columns (>= 50pp Availability Shift Across Split Years)
| Column | Min Rate (2012-2016) | Max Rate (2012-2016) |
|---|---:|---:|
| `desc` | 0.0% | 61.4% |
| `tot_coll_amt` | 48.0% | 100.0% |
| `tot_cur_bal` | 48.0% | 100.0% |
| `open_acc_6m` | 0.0% | 100.0% |
| `open_act_il` | 0.0% | 100.0% |
| `open_il_12m` | 0.0% | 100.0% |
| `open_il_24m` | 0.0% | 100.0% |
| `mths_since_rcnt_il` | 0.0% | 97.3% |
| `total_bal_il` | 0.0% | 100.0% |
| `il_util` | 0.0% | 86.8% |
| `open_rv_12m` | 0.0% | 100.0% |
| `open_rv_24m` | 0.0% | 100.0% |
| `max_bal_bc` | 0.0% | 100.0% |
| `all_util` | 0.0% | 100.0% |
| `total_rev_hi_lim` | 48.0% | 100.0% |
| `inq_fi` | 0.0% | 100.0% |
| `total_cu_tl` | 0.0% | 100.0% |
| `inq_last_12m` | 0.0% | 100.0% |
| `avg_cur_bal` | 48.0% | 100.0% |
| `mo_sin_old_il_acct` | 45.8% | 97.3% |
| `mo_sin_old_rev_tl_op` | 48.0% | 100.0% |
| `mo_sin_rcnt_rev_tl_op` | 48.0% | 100.0% |
| `mo_sin_rcnt_tl` | 48.0% | 100.0% |
| `num_accts_ever_120_pd` | 48.0% | 100.0% |
| `num_actv_bc_tl` | 48.0% | 100.0% |
| `num_actv_rev_tl` | 48.0% | 100.0% |
| `num_bc_tl` | 48.0% | 100.0% |
| `num_il_tl` | 48.0% | 100.0% |
| `num_op_rev_tl` | 48.0% | 100.0% |
| `num_rev_accts` | 48.0% | 100.0% |

## 8. Additional Candidate Fields Available Across All Split Years
Fields outside the core whitelist/ablation lists with >= 40% non-null in every train/valid/test year (not added automatically):

| Column | Min Non-Null Rate | Dtype |
|---|---:|---|
| `initial_list_status` | 100.0% | `str` |
| `collections_12_mths_ex_med` | 100.0% | `float64` |
| `acc_now_delinq` | 100.0% | `float64` |
| `tot_coll_amt` | 48.0% | `float64` |
| `tot_cur_bal` | 48.0% | `float64` |
| `total_rev_hi_lim` | 48.0% | `float64` |
| `acc_open_past_24mths` | 86.0% | `float64` |
| `avg_cur_bal` | 48.0% | `float64` |
| `bc_open_to_buy` | 85.0% | `float64` |
| `bc_util` | 84.9% | `float64` |
| `chargeoff_within_12_mths` | 100.0% | `float64` |
| `delinq_amnt` | 100.0% | `float64` |
| `mo_sin_old_il_acct` | 45.8% | `float64` |
| `mo_sin_old_rev_tl_op` | 48.0% | `float64` |
| `mo_sin_rcnt_rev_tl_op` | 48.0% | `float64` |
| `mo_sin_rcnt_tl` | 48.0% | `float64` |
| `mths_since_recent_bc` | 85.1% | `float64` |
| `mths_since_recent_inq` | 75.1% | `float64` |
| `num_accts_ever_120_pd` | 48.0% | `float64` |
| `num_actv_bc_tl` | 48.0% | `float64` |
| `num_actv_rev_tl` | 48.0% | `float64` |
| `num_bc_sats` | 69.9% | `float64` |
| `num_bc_tl` | 48.0% | `float64` |
| `num_il_tl` | 48.0% | `float64` |
| `num_op_rev_tl` | 48.0% | `float64` |
| `num_rev_accts` | 48.0% | `float64` |
| `num_rev_tl_bal_gt_0` | 48.0% | `float64` |
| `num_sats` | 69.9% | `float64` |
| `num_tl_120dpd_2m` | 48.0% | `float64` |
| `num_tl_30dpd` | 48.0% | `float64` |
| `num_tl_90g_dpd_24m` | 48.0% | `float64` |
| `num_tl_op_past_12m` | 48.0% | `float64` |
| `pct_tl_nvr_dlq` | 48.0% | `float64` |
| `percent_bc_gt_75` | 85.0% | `float64` |
| `tax_liens` | 100.0% | `float64` |
| `tot_hi_cred_lim` | 48.0% | `float64` |
| `total_bal_ex_mort` | 86.0% | `float64` |
| `total_bc_limit` | 86.0% | `float64` |
| `total_il_high_credit_limit` | 48.0% | `float64` |
| `disbursement_method` | 100.0% | `str` |

## 9. Outlier Summary (Key Numeric Fields)
| Column | Count | Min | 1st Pct | Median | 99th Pct | Max |
|---|---:|---:|---:|---:|---:|---:|
| `loan_amnt` | 2,260,668 | 500.00 | 1,525.00 | 12,900.00 | 40,000.00 | 40,000.00 |
| `installment` | 2,260,668 | 4.93 | 53.46 | 377.99 | 1,238.46 | 1,719.83 |
| `annual_inc` | 2,260,664 | 0.00 | 16,800.00 | 65,000.00 | 270,000.00 | 110,000,000.00 |
| `dti` | 2,258,957 | -1.00 | 1.72 | 17.84 | 42.71 | 999.00 |
| `delinq_2yrs` | 2,260,639 | 0.00 | 0.00 | 0.00 | 4.00 | 58.00 |
| `inq_last_6mths` | 2,260,638 | 0.00 | 0.00 | 0.00 | 4.00 | 33.00 |
| `open_acc` | 2,260,639 | 0.00 | 3.00 | 11.00 | 30.00 | 101.00 |
| `pub_rec` | 2,260,639 | 0.00 | 0.00 | 0.00 | 2.00 | 86.00 |
| `revol_bal` | 2,260,668 | 0.00 | 126.00 | 11,324.00 | 97,929.98 | 2,904,836.00 |
| `total_acc` | 2,260,639 | 1.00 | 5.00 | 22.00 | 60.00 | 176.00 |
| `mort_acc` | 2,210,638 | 0.00 | 0.00 | 1.00 | 8.00 | 94.00 |
| `pub_rec_bankruptcies` | 2,259,303 | 0.00 | 0.00 | 0.00 | 1.00 | 12.00 |
