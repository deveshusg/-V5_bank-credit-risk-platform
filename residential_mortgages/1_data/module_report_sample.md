# Module 1 report: what 26 years of mortgage data tell us

**US residential mortgages (Fannie Mae), 2000-2025 · sample database · data cut 2025-12 · written 2026-12-03 03:47 IST**

> Module 1 turns raw loan files into one checked, leakage-free history that every later model stands on: who borrowed, how they behaved, when they defaulted, what was lost, and how all of it moved with the economy. This report sets out what we learned and why it matters for the bank.

---

## Executive summary

1. **The book is safer today than before the crisis.** 17,275 loans and 994,063 loan-months ($3.78 billion lent). The average credit score of today's book is 761 against 728 in December 2006; cash-out refinancing has fallen from 36% to 19% of the balance.
2. **Defaults are rare in normal years and several times higher in a crisis.** The long-run one-year default rate is **0.90%** (0.65% without 2007-2010), peaking at **3.38%** for the December 2008 book. Downturn years: 2007, 2008, 2009, 2010. Loans default within 24 months of their first payment in 1.00% of cases. This anchors the through-the-cycle PD in Module 2.
3. **When a loan ends in a forced sale, the bank loses 36% of the balance.** That is the observed loss ratio over credit exits (sales in the last 6 months left out), not an LGD estimate; the sale comes a median 18 months later. Losses grow with the loan-to-value at default: 23% at LTV <=60 up to 47% at >120.
4. **What tells us most.** The strongest warning signs in the monthly history are months since last arrears, worst arrears 6m, worst arrears 12m; at application, credit score separates good from bad loans 18 times over, against 4 times for loan-to-value.
5. **House prices move against defaults.** The national house price change is most strongly linked to the default rate 12 months earlier (correlation -0.71; an association, not a forecast), a candidate stress lever for Module 6. Loans prepay at a CPR of 15% in the largest origination era (recovery). COVID forbearance would have added 163 defaults that were payment relief, not credit failure; we keep both views.

---

## What Module 1 delivers

| Stage | What it does | Why it matters to the bank | Evidence |
| --- | --- | --- | --- |
| a. Load and reconcile | Loads every quarter, ties it to the source files, builds the economy series as known at the time | Every later number traces back to the source, loan by loan | 17,275 loans and 994,063 loan-months in all 104 quarters reconciled |
| b. Data review | Checks quality, history and leakage field by field; builds the feature catalogue | Models cannot use information they would not have had, and weak or broken fields are kept out | 106 fields classified; 20 quarantined for leakage |
| c. Clean data and defaults | Applies the default definition (Basel CRE36, IFRS 9), cures, current LTV and the yearly book with its one-year outcome | One agreed answer to "did this loan default, and when" for PD, LGD, IFRS 9 and capital | 735 default episodes; long-run default rate 0.90%; 24-month bad rate 1.00% |
| d. Portfolio analytics | Measures behaviour, losses, the economy links, the book mix and how representative today is | Shows where risk sits and where history is thin, before any model is built | credit-exit loss ratio 36%; cure from 3 behind 52%; CPR 15% (recovery era); house prices against defaults (-0.71) |
| e. Model inputs | Fixes the feature set, splits the samples, writes the hand-off | Modules 2-7 start from the same tested inputs | 55 final features; 131,599 PD sample rows |

---

## Key insights

### 1. The default rate through the cycle

![One-year default rate by December book](c_clean_data_and_defaults/outputs/sample/default_rate_history.png)

The one-year default rate stayed near 0.65% in normal years and jumped to 3.38% for the 2008 book. The 12-month default rate was above its long-run average for 79 months in the 2008 episode and, once COVID relief is allowed for, 11 months in the 2020 episode. **So what:** the PD models need a long-run anchor and a downturn view, not just recent years.

### 2. Loans written before the crisis carried the losses

![Cumulative default by origination year](c_clean_data_and_defaults/outputs/sample/cumulative_default_by_vintage.png)

The worst vintage, 2007, reached 19% cumulative default within ten years, against 1.5% for loans written in 2010-2015. **So what:** when and how a loan was written matters as much as the borrower; vintage and era stay in the models.

### 3. What drives default

![Default rate by credit score and LTV](d_portfolio_analytics/outputs/sample/credit_score_ltv_grid.png)

Default rates run from 4.4% for the weakest credit scores to 0.24% for the strongest. The strongest single signals in the monthly history are months since last arrears, worst arrears 6m, worst arrears 12m. **So what:** application PD leans on credit score; behavioural PD leans on recent payment history.

### 4. What happens after default

![Loss rate by current LTV at default](d_portfolio_analytics/outputs/sample/loss_rate_by_ltv_at_default.png)

52% of loans that reach three months behind are current again within a year. When a loan does go to sale, the property fetches 42% less than its indexed value. **So what:** LGD must model cures and the forced-sale discount, and lean on current LTV.

### 5. How the book moves with the economy

![Default rate, unemployment and house prices](d_portfolio_analytics/outputs/sample/default_rate_vs_unemployment_and_house_prices.png)

The default rate is most strongly linked to house prices 12 months earlier; the 2006-2012 fall took national prices down 21%, and up to 8% of the balance ended in negative equity. **So what:** the stress scenarios in Module 6 should start from house prices.

### 6. How today's book differs from history

![Population stability by driver](d_portfolio_analytics/outputs/sample/today_vs_history_psi.png)

Today's book differs most from history in months on book (PSI 0.84); 25 bands of today's book have little history behind them. **So what:** these gaps feed the margin of conservatism and the monitoring baselines in Module 7.

---

## What this means for the next modules

| Module | Takes from Module 1 | Key numbers |
| --- | --- | --- |
| 2. Probability of default | Model samples, yearly books, monthly features, feature catalogue | Long-run default rate 0.90%; train / test default rate 1.02% / 0.95% |
| 3. Loss and exposure | Credit-exit losses, cures, LTV at default, balance drift | Credit-exit loss ratio 36%; balance at default 98% of the balance a year earlier |
| 4. IFRS 9 provisions | Monthly hazards, roll rates, 30-day evidence, cure rates | Loans first 1 month behind default within a year in 16% of cases (never behind: 0.0%) |
| 5. Capital | LTV bands, implied correlation, long-run default rate | Implied asset correlation 0.054 against 0.15 used for capital |
| 6. Stress testing | Quarterly rates joined to the economy, downturn severity | House prices against defaults (correlation -0.71); CPR 15% |
| 7. Model risk | Monitoring baselines, data limits, lending changes, waterfalls | 7 data limits sized for the margin of conservatism |

---

## How far to trust these numbers

Every script checks its own results each time it runs and saves nothing unless all checks pass. On the latest runs **35 of 35 steps passed** (231 checks in total); step 1.04 runs on the full run only. Key results are recomputed a second way inside each script, and the default definition and the curves are tested on hand-made loans with known answers.

Warnings raised on the latest run of each step (none stops the run):

- Step 1.02: published_totals: published totals file not provided.
- Step 1.04b: good_late_start_loans: count=689 (4.20% of good); good loans with fewer than 25 observed months and no exit code (first seen up to 6 months after the first payment, the usual delay before Fannie Mae buys a performing loan).
- Step 1.06: missing_by_vintage:orig_cltv: peak=24.4% in 2000 (89/365), years>5%=1/26; missing_by_vintage:dti: peak=6.6% in 2004 (36/545), years>5%=1/26; missing_by_vintage:co_borrower_credit_score: peak=59.2% in 2007 (221/373), years>5%=26/26; missing_by_vintage:mi_pct: peak=94.9% in 2010 (520/548), years>5%=26/26; missing_by_vintage:interest_only: peak=97.0% in 2000 (354/365), years>5%=9/26; missing_by_vintage:io_first_pi_date: peak=100.0% in 2000 (365/365), years>5%=26/26; missing_by_vintage:mi_type: peak=94.9% in 2010 (520/548), years>5%=26/26; missing_by_vintage:property_valuation_method: peak=100.0% in 2000 (365/365), years>5%=17/26; missing_by_vintage:orig_classic_fico: peak=100.0% in 2000 (365/365), years>5%=25/26.
- Step 1.08: impossible_cltv_below_ltv: table=loans, field=orig_cltv, count=2 (0.0116% of 17,186).
- Step 1.09: high_iv_leakage_look: 3 fields with IV > 0.5: credit_score (0.891), first_payment_date (0.625), orig_date (0.616); weak_iv_fields: 9 fields with IV < 0.02: first_time_buyer (0.016), occupancy (0.012), special_eligibility_program (0.011), relocation_mortgage (0.004), num_units (0.001), amortization_type (0.000), hltv_refi_option (0.000), io_first_pi_date (0.000), prepay_penalty (0.000); high_correlation_pairs: 6 pairs with |r| > 0.7: orig_ltv-orig_cltv (r=+0.982, rho=+0.978), credit_score-orig_classic_fico (r=+0.935, rho=+0.926), co_borrower_credit_score-orig_classic_fico (r=+0.861, rho=+0.860), orig_ltv-mi_pct (r=+0.754, rho=+0.738), credit_score-co_borrower_credit_score (r=+0.736, rho=+0.724), orig_cltv-mi_pct (r=+0.700, rho=+0.708); high_vif_fields: 5 fields with VIF > 10: orig_classic_fico (97.15), credit_score (49.58), orig_ltv (48.38), orig_cltv (37.03), co_borrower_credit_score (20.47).
- Step 1.11a: area_pooling_min_group_size_sample: sample mode report only: under_1000_excl_nat=0; msa_small_raw=410/411 (90.3% loans), zip3_small_raw=824/824 (100.0% loans).
- Step 1.12a: restated_origination_fields: 28 origination fields were corrected after delivery for some loans; loans holds the latest value. Largest: seller_name (5,637,956 of 57,597,528 loans, 9.8%).
- Step 1.24: loss_rate_range: 1 of 230 losses outside -50% to 150%.

The last run of every script is in the appendix.

---

## Open items

- Independent reviews due at the Module 1 audit: default definition (1.15), yearly outcomes (1.20), losses (1.24), model samples (1.31), and one review of the data checks (1.05-1.11b).
- Regulatory wording marked `verified = false` in `regulatory_parameters.toml` is to be checked against the source.
- Full-data run by the analyst: `python residential_mortgages/1_data/00_run_module_1.py` writes `module_report_full.md`.

---

## Appendix: run of each script

Latest run of each script on this database and data cut (from `run_log`). WARN = all checks passed with warnings.

| Step | Script | Last run (IST) | Checks passed / total | Warnings | Status |
|---|---|---|---|---|---|
| 1.01 | `01_set_up_database.py` | 2026-12-03 03:42 | 7 / 7 | 0 | PASS |
| 1.02 | `02_reconcile_to_load_log.py` | 2026-12-03 03:42 | 5 / 5 | 1 | WARN |
| 1.03 | `03_build_economic_data.py` | 2026-12-03 03:42 | 7 / 7 | 0 | PASS |
| 1.04b | `05_build_provisional_outcome.py` | 2026-12-03 03:42 | 5 / 5 | 1 | WARN |
| 1.05 | `06_build_data_dictionary.py` | 2026-12-03 03:43 | 8 / 8 | 0 | PASS |
| 1.06 | `07_check_data_quality.py` | 2026-12-03 03:43 | 21 / 21 | 9 | WARN |
| 1.07 | `08_check_monthly_history.py` | 2026-12-03 03:43 | 7 / 7 | 0 | PASS |
| 1.08 | `09_profile_fields.py` | 2026-12-03 03:43 | 7 / 7 | 1 | WARN |
| 1.09 | `10_screen_field_pairs.py` | 2026-12-03 03:43 | 10 / 10 | 4 | WARN |
| 1.10 | `11_profile_by_vintage_and_state.py` | 2026-12-03 03:43 | 9 / 9 | 0 | PASS |
| 1.11a | `12_concentration_sellers_and_areas.py` | 2026-12-03 03:43 | 7 / 7 | 1 | WARN |
| 1.11b | `13_check_risk_story.py` | 2026-12-03 03:43 | 8 / 8 | 0 | PASS |
| 1.12a | `14_audit_leakage.py` | 2026-12-03 03:43 | 3 / 3 | 1 | WARN |
| 1.12b | `15_build_feature_catalogue.py` | 2026-12-03 03:43 | 4 / 4 | 0 | PASS |
| 1.13 | `16_build_clean_tables.py` | 2026-12-03 03:43 | 6 / 6 | 0 | PASS |
| 1.14 | `17_build_roll_forward.py` | 2026-12-03 03:43 | 3 / 3 | 0 | PASS |
| 1.15 | `18_build_default_episodes.py` | 2026-12-03 03:44 | 18 / 18 | 0 | PASS |
| 1.16 | `19_build_roll_rates.py` | 2026-12-03 03:44 | 4 / 4 | 0 | PASS |
| 1.17 | `20_build_emergence_and_thresholds.py` | 2026-12-03 03:44 | 7 / 7 | 0 | PASS |
| 1.18 | `21_build_vintage_curves.py` | 2026-12-03 03:44 | 6 / 6 | 0 | PASS |
| 1.19 | `22_build_current_ltv.py` | 2026-12-03 03:46 | 8 / 8 | 0 | PASS |
| 1.20 | `23_build_book_snapshots.py` | 2026-12-03 03:46 | 5 / 5 | 0 | PASS |
| 1.21 | `24_build_population_waterfall.py` | 2026-12-03 03:46 | 5 / 5 | 0 | PASS |
| 1.22 | `25_build_loan_month_features.py` | 2026-12-03 03:46 | 4 / 4 | 0 | PASS |
| 1.23 | `26_build_segmentation_tests.py` | 2026-12-03 03:46 | 6 / 6 | 0 | PASS |
| 1.24 | `27_build_default_outcomes.py` | 2026-12-03 03:46 | 7 / 7 | 1 | WARN |
| 1.25 | `28_build_forbearance.py` | 2026-12-03 03:46 | 5 / 5 | 0 | PASS |
| 1.26 | `29_build_economy_links.py` | 2026-12-03 03:46 | 5 / 5 | 0 | PASS |
| 1.27 | `30_build_cycle_analysis.py` | 2026-12-03 03:46 | 6 / 6 | 0 | PASS |
| 1.28 | `31_build_portfolio_mix.py` | 2026-12-03 03:46 | 7 / 7 | 0 | PASS |
| 1.29 | `32_build_representativeness.py` | 2026-12-03 03:46 | 5 / 5 | 0 | PASS |
| 1.30 | `33_build_survivorship.py` | 2026-12-03 03:46 | 3 / 3 | 0 | PASS |
| 1.22b | `34_build_feature_waterfall.py` | 2026-12-03 03:46 | 5 / 5 | 0 | PASS |
| 1.31 | `35_build_model_samples.py` | 2026-12-03 03:46 | 4 / 4 | 0 | PASS |
| 1.32 | `36_write_findings.py` | 2026-12-03 03:46 | 4 / 4 | 0 | PASS |
| 1.04 | `04_check_samples.py` | - | - | - | Full run only |
