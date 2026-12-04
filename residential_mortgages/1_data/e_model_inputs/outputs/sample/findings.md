# Module 1 findings and hand-off

Written by `scripts/36_write_findings.py` from the sample database. Every number below is read from a table; nothing is typed by hand.

## What the book is

- 17,275 loans, 994,063 loan-months, original balance $3,783,343,000.
- The book today is stronger than before the crisis: balance-weighted credit score 761 against 728 in December 2006 (`book_today_vs_precrisis`).

## How it behaves

- Long-run 12-month default rate 0.90% (0.65% without 2007-2010); peak 3.38% for the December 2008 book. Downturn years: 2007, 2008, 2009, 2010 (`default_rate_summary`).
- Loans reaching 3 months behind are current again within 12 months in 52.4% of cases (`cure_rates_by_arrears`).
- Prepayment: CPR 15.3% for the largest origination era (recovery) (`prepayment_speeds`).
- Real 24-month bad rate 1.00% against the provisional 1.31% used for early screening (`loan_outcome_24m`).
- On the real outcome we recomputed only the IV and blank-vs-filled ratio of 30 origination fields (`provisional_vs_real`); 2 of them cross the weak-IV line (0.02) between the two outcomes. The step 1.06, 1.09 and 1.11b screens and the feature waterfall were not rerun on the real outcome, so their verdicts rest on the provisional outcome.

## Which features drive risk

- Highest information value against the 12-month default outcome on the December books: months_since_last_arrears, worst_arrears_6m, worst_arrears_12m, months_behind_last_month, credit_score; among origination fields: credit_score, note_rate, dti (`risk_driver_strength`).
- 55 features in the final set (`feature_waterfall_steps`).

## What happens after default

- Observed credit-exit loss ratio (net loss over balance at default, not an LGD estimate): 36.0%, leaving out 1 sales in the last 6 months whose proceeds may still arrive; the sale comes a median 18 months after default (`credit_exit_losses`).

## How it moves with the economy

- National house price change moves against the default rate (most negative correlation across the lags tested -0.71; an association, not a forecast) (`economy_correlations`).
- 163 reported defaults in the COVID relief window come only from forbearance arrears and are not defaults in the adjusted version; 68 of those defaulted later anyway (`covid_adjustment_effect`).

## Data limits

- 7 data limits are sized as inputs to a later margin of conservatism (`data_limits`); today's book differs most from history in months_on_book (`today_vs_history`).

## Hand-off to Modules 2-7

- **Module 2: Probability of default**: `model_sample_pd`, `book_snapshots`, `loan_month_features`, `feature_catalogue`, `risk_driver_strength`, `segmentation_tests`, `default_rate_summary`, `data_sufficiency`
- **Module 3: Loss and exposure**: `model_sample_lgd`, `model_sample_ead`, `credit_exit_losses`, `loss_rate_summary`, `loss_development`, `default_resolutions`, `ltv_at_default`, `ead_drift`, `prepayment_speeds`
- **Module 4: IFRS 9 provisions**: `monthly_hazards`, `competing_risk_curves`, `vintage_default_curves`, `roll_rates`, `thirty_day_evidence`, `cure_rates_by_arrears`, `default_episodes`
- **Module 5: Capital**: `capital_ltv_bands`, `implied_correlation`, `default_rate_summary`, `loss_rate_summary`
- **Module 6: Stress testing**: `portfolio_rates_quarterly`, `economy_correlations`, `downturn_severity`, `economy_monthly`, `state_house_prices_monthly`
- **Module 7: Model risk**: `monitoring_baselines`, `today_vs_history`, `data_limits`, `lending_changes`, `population_waterfall`, `feature_waterfall`

Key numbers for every module: long-run default rate 0.90%, downturn years 2007, 2008, 2009, 2010, credit-exit loss ratio 36.0%, cure within 12 months from 3 behind 52.4%, CPR 15.3%.
