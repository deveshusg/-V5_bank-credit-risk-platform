# Module 1: Data

Module 1 loads the raw Fannie Mae residential mortgage performance data and macroeconomic series into DuckDB, reconciles row counts against source files, checks data quality and leakage rules, defines defaults, analyses portfolio behaviour, and prepares clean modelling inputs for downstream PD, LGD, EAD, IFRS 9, and Basel modules.

## Stage folders

- `a_load_and_reconcile`: Set up the database schema, link quarterly parquet files, and reconcile loaded counts against source logs.
- `b_data_review`: Inspect distributions, missingness, origination restatements, and field leakage rules.
- `c_clean_data_and_defaults`: Apply data cleaning rules and identify defaults using the regulatory days-past-due definition.
- `d_portfolio_analytics`: Produce portfolio summaries, vintage curves, and delinquency transitions.
- `e_model_inputs`: Build curated modelling datasets and development subsets for downstream modules.

## Tables

| Name | What it holds | Built by |
| --- | --- | --- |
| `loans` | One row per mortgage loan with origination attributes and identifiers | Step 1.01 |
| `loan_months` | Monthly loan performance records from 2000Q1 to 2025Q4 (view over parquet in full DB, table in sample DB) | Step 1.01 |
| `load_log` | Quarterly ingest log with raw bytes, parquet rows, loan counts, and original UPB totals | Step 1.01 |
| `origination_restatements` | Quarterly full-population counts of loans with restated origination fields | Step 1.01 |
| `economy_monthly` | Monthly national macroeconomic series from 1991-01 (fed funds, unemployment, national HPI, mortgage rates, known-at lags) | Step 1.03 |
| `state_house_prices` | Quarterly purchase-only house price indices from 1991Q1 for 51 states plus `US` fallback | Step 1.03 |
| `state_house_prices_monthly` | Monthly log-linearly interpolated state SA HPI (with `US` fallback) and publication-lagged known-at index | Step 1.03 |
| `economy_sources` | Source metadata, file dates, observation coverage, row counts, publication delays, and `recorded_at_ist` | Step 1.03 |
| `development_subset_loans` | Sampled loan IDs for model development (full database only) | Step 1.01 |
| `run_log` | Execution audit log with step, script, database mode, cutoff month, IST timestamps (`started_at_ist`, `finished_at_ist`), and check/warning counts | Step 1.01+ |
| `reconciliation_by_quarter` | Quarterly comparison of loaded loans, loan-months, and original UPB against `load_log` with exact differences | Step 1.02 |
| `sample_checks` | Sample and 10% subset checks comparing counts, origination fields, monthly history, stratification, and representativeness against the full database (sample database only) | Step 1.04 |
| `provisional_outcome` | One row per loan with provisional 24-month early screening outcome (`bad`, `good`, `excluded`, `not_yet_observed`); used only for early data screening in steps 1.06–1.11 and replaced by the real default definition in step 1.15. Any non-bad loan whose 24-month window ends after `data_cut_month` is classified as `not_yet_observed` even if it paid off inside the window | Step 1.04b |
| `data_dictionary` | One row per column of `loans` and `loan_months` (including derived columns) with data types, layout positions, analyst groups, fill rates (plus 2000s/2010s/2020s decade fill rates for `loan_months`), distinct counts, min/max bounds, and `loans_restated_full_population` (full-population counts from `origination_restatements`, not sample-only counts) | Step 1.05 |
| `missing_by_vintage` | Missing loan counts and shares by acquisition year (2000–2025) for every origination field in `loans` | Step 1.06 |
| `data_quality_checks` | Structured results (`PASS`, `WARN`, `FAIL`) for vintage missingness, blank-vs-filled provisional bad rates, key duplicates, key integrity, allowed monthly values, and documented categorical values | Step 1.06 |
| `loan_history_flags` | One row per loan with monthly reporting counts, first/last reporting months, internal gap counts, post-exit row counts, exit code/reason/month, active-at-cut vs silent-stop flags, entry seasoning months, and servicer change counts | Step 1.07 |
| `monthly_history_summary` | Annual summary by acquisition year of loan counts, active/exited/stopped-without-exit counts, internal gap shares, post-exit row counts, entry seasoning percentiles, and servicer-change shares | Step 1.07 |
| `field_profile` | Numeric field distributions (11 origination exact, 3 discrete monthly exact-counts-merged, 2 continuous monthly exact on sample / merged fine-bin histograms on full) with percentiles, mean, skew, blank rates, 1% tail shares, and top-5 round-value spikes | Step 1.08 |
| `category_mix` | Categorical origination field breakdowns across 12 fields with missing buckets, loan counts, loan shares, original UPB, and balance shares | Step 1.08 |
| `impossible_values` | Audit counts and bounds for 8 impossible-value rules across `loans` and `loan_months` (reported as warnings, never removed) | Step 1.08 |
| `field_information_value` | Information value, band count, ordered-band monotonicity (`yes`/`no`), and threshold flag (`leakage_check` for IV > 0.5, `weak` for IV < 0.02, else `predictive`) for all 33 non-quarantined origination fields on mature `provisional_outcome` loans (rerun on real defaults in step 1.32) | Step 1.09 |
| `field_woe_bands` | Weight of evidence, bad rate, loan/bad/good counts, and band IV contribution per origination field band (decile bands plus `<BLANK>` for numeric/date fields; 0.5%-pooled categories plus `other`/`<BLANK>` for categoricals; +0.5 smoothing on zero cells) | Step 1.09 |
| `field_correlations` | Pairwise Pearson and Spearman correlations across numeric origination fields on the 10% `development_subset_loans` (full) or all sample loans (sample), flagging pairs with `|r| > 0.7` | Step 1.09 |
| `field_association` | Contingency chi-square and Cramer's V association across all categorical origination field pairs on the 10% `development_subset_loans` (full) or all sample loans (sample) | Step 1.09 |
| `field_vif` | Variance inflation factor (`VIF`) and implied `R^2` per numeric origination field from the inverse of the correlation matrix, flagging `VIF > 10`. `vif` uses pairwise correlations (each pair on the loans where both fields are filled); `vif_complete_cases` uses only loans where every numeric field is filled (`complete_case_loans`). Read the two together: on the sample only 475 loans have every field, and pairwise VIF is much higher (for example orig_classic_fico 97 pairwise against 10 on complete cases) | Step 1.09 |
| `vintage_profile` | Annual profile by `acquisition_year` (2000–2025) with loan counts, original UPB, P10/P50/P90 of `credit_score`, `orig_ltv`, `dti`, `note_rate`, and `orig_upb`, mature provisional 24-month bad rates, origination-month federal funds and unemployment rates (`economy_monthly`), and state balance concentration HHI | Step 1.10 |
| `era_stability` | Population stability index (PSI) for each acquisition era against the `recovery` reference era across `credit_score`, `orig_ltv`, `dti`, `note_rate`, `orig_upb` (10 recovery-era decile bands plus a blank band, so a change in the blank share shows) plus `occupancy` and `loan_purpose` (keeping empty bands with a `0.0001` floor) | Step 1.10 |
| `state_profile` | Portfolio exposure and provisional 24-month bad rates with 95% Wilson confidence intervals by `property_state` | Step 1.10 |
| `active_loans_by_month` | Monthly active loan counts and total `current_upb` from 2000-01 up to `data_cut_month` | Step 1.10 |
| `seller_servicer_concentration` | Annual seller and latest non-blank servicer concentration metrics (top 5, 10, and 20 loan and original UPB shares, named-entity HHI on 0–1 scale, and `Other`/blank shares) by acquisition year | Step 1.11a |
| `area_pooling` | Geographic pooling map for `msa` and `zip3` keyed by `(field, property_state, original_value)` assigning values under 1,000 loans (and blank/`00000` MSAs) to state residual pools and sub-1,000 state pools to `national rest` | Step 1.11a |
| `story_purpose_by_score` | Provisional 24-month bad rates and 95% Wilson intervals by `loan_purpose` within origination `credit_score` bands (`<620`, `620-679`, `680-719`, `720-759`, `760+`, `blank`) across mature loans (screening only; rerun in step 1.32) | Step 1.11b |
| `story_occupancy_by_ltv` | Provisional 24-month bad rates and 95% Wilson intervals by `occupancy` within `orig_ltv` bands (`<=60`, `60-80`, `80-90`, `90-95`, `>95`, plus `blank` if present) across mature loans (screening only; rerun in step 1.32) | Step 1.11b |
| `story_comparisons` | Pairwise within-band comparisons across `loan_purpose` and `occupancy` with overall gaps, band-level positive/negative/zero counts, and `real effect` vs `mix effect` verdicts | Step 1.11b |
| `field_leakage` | One row per field (78 loan fields + 28 economy columns): class (key, origination, monthly, quarantined, economy), lag in months, usable as input, permitted use (PD, LGD, EAD / LGD only / none), full-population restatement count and plain reason. The moved V4 version is kept as `field_leakage_v4`. | Step 1.12a |
| `feature_catalogue` | One row per field (106): group, class, lag, permitted use (PD application, PD behavioural, LGD, EAD / segmentation only / not usable), fill rate, IV, monotonic, max era PSI, VIF, impossible values, blank-vs-filled bad-rate ratio, treatment note and status (approved / approved with treatment / not usable). The moved V4 version is kept as `feature_catalogue_v4`. | Step 1.12b |
| `loans_clean` | One row per mortgage loan with plain-word labels beside coded fields (`channel`, `loan_purpose`, `property_type`, `occupancy`), `origination_month`, `origination_year`, `era`, and `first_payment_month` | Step 1.13 |
| `loan_months_clean` | Narrow typed monthly loan table up to `data_cut_month` with estimated masked early balances (`upb_estimated`), carried-forward `modified` flag, `forbearance_plan`, `payment_deferral`, `months_behind`, and `is_exit_month` (view over quarterly Parquet files in `data/clean/loan_months_clean/` in full DB, table in sample DB) | Step 1.13 |
| `workout_cash_flows` | One row per loan with an exit code holding `exit_code`, `exit_reason`, `exit_month`, workout dates, and the last non-blank value across all months for each cost, proceeds, modification, and write-off field | Step 1.13 |
| `portfolio_roll_forward` | One row per month: count bridge (opening + new + returning - exits by group - stopped - gaps = open) and balance bridge (opening + new + returning - exits at the prior month's balance - stopped/gap - repayments + capitalisation = closing), estimated (masked) balances on their own columns for the closing balance and for every move (new, returning, exits, stopped/gap, repayments, capitalisation), unexplained amount shown | Step 1.14 |
| `re_aging_events` | Months where a loan 2+ months behind shows 0 behind the next month with no new modification and no payment deferral (candidate re-aging; may also be a lump-sum catch-up) | Step 1.14 |
| `default_episodes` | One row per default episode and version (`reported`, `adjusted` = main): default month, trigger (arrears 3+ months behind, restructuring = modification turning on, credit exit 02/03/09/15), months behind and balance at default, restructured in episode, cure month, end month and reason (cured, credit_exit, other_exit, still_in_default, stopped_reporting), months in default | Step 1.15 |
| `cure_rates_by_arrears` | Of loans first reaching 1-6 months behind, share that within 12 months were current (point-in-time: first month back at 0 behind; later re-delinquency not tested) on their own, current after a modification or deferral, paid off, credit exit, other exit, still behind, or whose 12 months are not yet over | Step 1.15 |
| `roll_rates` | Monthly moves between states (current, 1 behind, 2 behind, 3+ behind under COVID relief, in default, paid off, credit exit, other exit) by count and by balance, by era and overall (adjusted default version) | Step 1.16 |
| `roll_projection` | Share in each state after 6, 12, 24, 36 months from the book at the cut month (or the last month before it with open loans; stored in start_month), if monthly rates stay the same | Step 1.16 |
| `roll_absorption` | From current, 1, 2 behind: expected months until default or exit and the probability of each end point, N = (I - Q)^-1 | Step 1.16 |
| `thirty_day_evidence` | IFRS 9 30-day backstop evidence: default within 12 months and over life for loans first 1 or 2 months behind against loans never behind; descriptive evidence only, it does not apply or rebut the IFRS 9 SICR presumption | Step 1.16 |
| `emergence_months` | Per arrears default (adjusted version): first missed payment of the run that led to default, default month, months between, era, left_censored (history starts in arrears, so emergence is understated; left out of the by-era summary) | Step 1.17 |
| `threshold_sensitivity` | For triggers of 2, 3, 4 months behind, per year: loans first reaching it, 12-month real default rate (adjusted default episodes) on the December performing book still below it, share of the triggered loans really defaulting within 12 months, share later cured (3 months current in a row), share later lost (credit exit). A loan can cure and later be lost, so the two shares can add to more than 100% | Step 1.17 |
| `vintage_default_curves` | Cumulative default rate (first adjusted default) by months on book for each origination quarter, by count, by original balance of the defaulted loans (cumulative_default_rate_orig_balance, balance-weighted incidence) and by balance at default over original balance (cumulative_default_rate_balance, exposure at default, lowered by amortisation) | Step 1.18 |
| `monthly_hazards` | Monthly default and prepayment rates of loans still performing, by months on book, overall, by origination era and by occupancy, loan purpose, first-time buyer (base of the IFRS 9 lifetime PD). Descriptive: pooled over outcomes up to the data cut, so not to be joined as features to earlier loan-months | Step 1.18 |
| `competing_risk_curves` | Aalen-Johansen cumulative incidence of default and of prepayment as competing first exits, by months on book, overall and by origination era; other exits, stopped reporting and end of data are censored | Step 1.18 |
| `prepayment_speeds` | SMM and CPR (full payoff and partial prepayment beyond the scheduled annuity principal) by calendar month, origination era, segment and rate-incentive band (each pooled over all months), plus era and segment by calendar month (dimension `<name>_by_month`, column calendar_month); partial prepayment capped at the balance left after scheduled principal; with expected life at that speed | Step 1.18 |
| `loan_months_with_ltv` (view) | Current LTV on read: origination value (orig_upb / orig LTV) moved with the state house price index ('US' for territories); indexed, downward-only (value lowered when the index falls, never raised above origination: an analytical index-based approximation of Basel CRE20.74, not the regulatory value, since supervisory revisions and property-specific events are not in the data) and known-at versions | Step 1.19 |
| `ltv_at_default` | Indexed, downward-only and known-at current LTV at each adjusted default (balance at default) | Step 1.19 |
| `ltv_at_exit` | Indexed property value at credit exit and at disposition (with `disposition_value_status`: valued / no disposition date / index missing), LTV at exit on the balance removed | Step 1.19 |
| `current_ltv_book` | Quarter-end book by current LTV band (indexed and downward-only) with the share of balance in negative equity | Step 1.19 |
| `house_price_peak_to_trough` | By state and US: the 2006-2012 fall (peak, trough, fall, months to recover) and any other fall over 10% | Step 1.19 |
| `book_snapshots` | Every open loan (including in default) at every December and each month of the last 24 months: balance, rate, term, months on book, segments, current LTVs, arrears, default status (adjusted and reported), forbearance, 12-month outcome (default / no_default / censored / already_in_default) with the reason, out-of-time flag. Full run: one Parquet file per snapshot in `data/clean/book_snapshots/` with a view | Step 1.20 |
| `default_rate_history` | 12-month default rate per snapshot by count and balance, for the book and by era, occupancy, loan purpose and state (censored loans left out of the rate) | Step 1.20 |
| `default_rate_summary` | Long-run average default rate (all Decembers with a full outcome, and without 2007-2010), downturn years with the reason, implied asset correlation | Step 1.20 |
| `data_sufficiency` | Years of usable default history per segment (a year counts only with loans whose 12-month outcome was observed) against the 5-year minimum for retail PD (Basel CRE36.82) | Step 1.20 |
| `implied_correlation` | Asset correlation implied by yearly default rates (one-factor model, method of moments on probit rates), raw and net of binomial sampling noise, beside the 0.15 used for capital - descriptive only, since book-mix change is not removed | Step 1.20 |
| `censoring_heatmap` | Share of performing loans censored by December snapshot and reason | Step 1.20 |
| `population_waterfall` | All loans -> with a first payment date -> performing at a December -> known 12-month outcome -> PD development population: loans, December rows, balance and reason per drop | Step 1.21 |
| `excluded_population_profile` | Kept loans against each left-out group: median credit score, LTV, DTI, rate, share ever defaulted, and the 12-month default rate where known (performing December rows with a known outcome; blank when none) | Step 1.21 |
| `population_sample_checks` | 12-month default rate with a 95% interval clustered by loan (a loan recurs across Decembers): sample run = its own; full run = full book, 10% subset and sample database, with the gap and whether each rate falls inside the full-book interval | Step 1.21 |
| `loan_month_features` | One row per loan-month: behaviour lagged one month (arrears last month, worst arrears 6 and 12 months, months since last arrears, ever modified, forbearance and deferral in 12 months, current LTV on the known-at index and balance paid down, both from the latest earlier month with a reported balance so an estimated balance (which depends on a later report) is never used), months on book, rate incentive (rate on new loans the month before), known-at economy as it stood one month earlier, now and at origination (a release dated in a month may come out late in that month). Full run: Parquet per acquisition quarter in `data/clean/loan_month_features/` with a view | Step 1.22 |
| `risk_driver_bands` | Per field and band on the December books (performing, known outcome): rows, defaults, default rate | Step 1.22 |
| `risk_driver_strength` | Information value overall and per era (of the snapshot year), rank order holds, Spearman of band rank against default rate | Step 1.22 |
| `risk_driver_pairs` | Pairs of numeric drivers with abs(r) > 0.7 | Step 1.22 |
| `feature_waterfall` | One row per glossary field and per added feature: group, stage where it leaves (or final), reason (fields with max era PSI > 0.25 say they are kept with treatment), final fields, permitted use (from the catalogue; derived features: PD behavioural, LGD, EAD) | Step 1.22b |
| `feature_waterfall_steps` | Per stage: fields in, removed, added, fields out, grouped reasons | Step 1.22b |
| `segmentation_tests` | Per candidate split (occupancy, loan purpose, first-time buyer, LTV > 90) and segment: default rate, its 95% Wilson interval and the chi-square p-value all on one row per loan (its first December, since the same loan recurs across Decembers), the loan-year rate over every December as a plain column, KS of credit score and LTV and credit-score divergence against the rest, Spearman of the top drivers' IV ranks against the book (these three on a fixed-seed sample of at most 2 million rows), verdict | Step 1.23 |
| `risk_pockets` | Credit score band x LTV band x occupancy or state group pockets with at least 1,000 rows and 3x the book default rate (descriptive) | Step 1.23 |
| `informative_missingness` | Default rate when DTI or credit score is blank against filled | Step 1.23 |
| `segment_sufficiency` | Segment x year rows and defaults; years observed against the 5-year minimum observation period (Basel CRE36.82), plus years with at least 20 defaults as a separate internal stability indicator (not a Basel rule) | Step 1.23 |
| `default_resolutions` | Per adjusted default episode: how it ended (cured, cured after modification or deferral, paid off, credit exit, other exit, unresolved), months to resolution, era | Step 1.24 |
| `credit_exit_losses` | Per credit exit: balance at default, unpaid interest (estimate: balance x rate / 12 x months since last paid), each cost, each proceed, write-off, net loss = balance removed + unpaid interest + costs - proceeds, loss rate on balance at default, months to foreclosure and sale, forced-sale discount against the indexed value, house price change to sale; sales in the last 6 months flagged and left out of summaries | Step 1.24 |
| `loss_rate_summary` | Balance-weighted and median loss rate by era of default, state, current LTV at default, exit type and house price change to sale | Step 1.24 |
| `modification_losses` | Principal forgiven and interest-free balance on cures through modification | Step 1.24 |
| `ead_drift` | Balance at default against 6 and 12 months earlier (EAD evidence) | Step 1.24 |
| `loss_development` | Triangle by default year and months since default: cumulative losses, gains (kept apart), recoveries, write-offs, open balance; year closed when no episode is unresolved | Step 1.24 |
| `forbearance_monthly` | Per month: loans and balance newly modified (with the part of that balance that is estimated, since early balances are masked), with each payment deferral (COVID, payment, disaster) and in each plan (forbearance, trial, repayment), and loans in forbearance or COVID deferral counted once (a loan can be in both) | Step 1.25 |
| `relief_outcomes` | Per loan's first modification, deferral and forbearance plan: worst arrears 6 months before, arrears 6 and 12 months after, default within 12 and 24 months (counted from the cure when relief was granted in default; blank when the episode never cured, and blank = censored when the window runs past the cut or the loan stopped reporting or left for another reason before it ended; a payoff inside the window is no re-default), performing or in default at the start | Step 1.25 |
| `covid_adjustment_effect` | Every month: defaults under the reported and adjusted versions, defaults avoided in the relief window (and balance), and how many of those defaulted later anyway | Step 1.25 |
| `covid_adjustment_effect_yearly` | The same by year | Step 1.25 |
| `portfolio_rates_quarterly` | Per calendar quarter, for the book and by occupancy and loan purpose: default rate (performing at the quarter start), cure rate (in default at the start), full-payoff SMM, loss rate (credit-exit net loss / opening balance), average rate incentive, and the economy known at the quarter end | Step 1.26 |
| `economy_correlations` | Correlation of each quarterly rate with unemployment, its 12-month change, national house price change and fed funds, with the economy leading by 0-24 months; state default rate against state house price change over the same outcome year (coincident, not known at the snapshot: descriptive only, never a model input); full-payoff SMM against the average rate incentive by quarter, incentive leading 0-24 months | Step 1.26 |
| `downturn_severity` | National unemployment rises (from the running low, a rise of 1.5 points or more starts an episode, which ends at the peak: the last month before unemployment first goes down) and house price falls by state (from step 1.19) | Step 1.26 |
| `downturn_duration` | 2008 and 2020 episodes: months the 12-month default rate stayed above the long-run average (in all, longest continuous run, number of runs), peak and date, months from the peak until it first falls back to average | Step 1.27 |
| `seasonality` | Month-of-year factor for default, prepayment and cure rates (ratio to the centred 12-month average, scaled to average 1 within each year) | Step 1.27 |
| `age_period_cohort` | Age, calendar-year and vintage effects on the 12-month default rate (weighted least squares on cell rates; vintages 2004 and 2005 share one effect; descriptive only) | Step 1.27 |
| `historical_comparison` | By vintage: default and payoff within 60 months (only loans whose 60 months ended by the data cut; blank for younger vintages) beside unemployment and house price change at origination | Step 1.27 |
| `book_over_time`, `book_mix` | Each December: loans, balance and balance-weighted score, LTVs, DTI, rate; mix by occupancy, purpose, LTV band, state, seller | Step 1.28 |
| `risk_grids` | 12-month default rate with 95% intervals: credit score x LTV, DTI x occupancy, vintage x state group | Step 1.28 |
| `capital_ltv_bands` | Balance by Basel residential LTV band (CRE20.82-20.85) on the downward-only current LTV, owner-occupied (incl. second home) vs income-producing proxy (investor occupancy, since the data has no rental income; Basel CRE20.79-20.80 asks whether repayment depends on the property's cash flows), 1 vs 2-4 units. Adds `income_producing` to `loans_clean` | Step 1.28 |
| `concentration_index` | HHI of balance by state, MSA and seller, per December | Step 1.28 |
| `early_payment_default` | Share 1+ months behind in the first 3 months on book, by vintage and seller (loans first seen after month 3 left out) | Step 1.28 |
| `arrears_bounce` | Loans going current -> 1 behind -> current twice or more within 12 months, by year | Step 1.28 |
| `book_today_vs_precrisis` | The cut-month book against December 2006 and 2007 | Step 1.28 |
| `today_vs_history` | Per driver and band: development share (December books with full outcomes), today's share (performing at the cut), PSI contribution (0.0001 floor, every band kept), little-history flag (band under 1% of development rows) and driver PSI | Step 1.29 |
| `data_limits` | Inputs to a later margin of conservatism (category A; none derived here), each sized in loans, rows and balance (the note says what rows and balance mean; restated fields have no balance because only counts per quarter are kept): unknown arrears months, estimated early balances, blank DTI and score, restated origination fields, late-starting fields, estimated unpaid interest | Step 1.29 |
| `lending_changes` | Inputs to a later margin of conservatism (category B), dated and sized in loans and balance: 2008-2009 tightening (credit score and LTV shift), high-balance loans, high-LTV refinance programme, servicer transfers (dates = span of the affected loans' history), COVID relief (balance at the first relief month) | Step 1.29 |
| `monitoring_baselines` | Development distributions of each driver (bands and shares) for monitoring in Module 7 | Step 1.29 |
| `left_truncation` | By acquisition year: loans, late-acquired loans (over 6 months after origination), months of early life unseen, loans originated before the 2000 panel start | Step 1.30 |
| `survivorship_effect` | Cumulative default by vintage and months on book, naive (from month 0; a biased benchmark) against adjusted for late entry (from the first month seen); `observed` is false where the adjusted risk set is empty | Step 1.30 |
| `late_acquired_profile` | Late-acquired against normal loans: credit score, LTV, share defaulted | Step 1.30 |
| `model_sample_pd` | Performing snapshot rows with a known 12-month outcome, split train / test by the last digit of loan_id (0-6 / 7-9) and out_of_time from 2021-12. A loan in train or test for its early snapshots can be in out_of_time for later ones: kept on purpose, since out-of-time tests the model over time; the count is printed | Step 1.31 |
| `model_sample_lgd` | Closed adjusted default episodes (cured, cured after modification, paid off, credit exit; unresolved, other exits and recent sales left out) with loss rate and split. Modified cures: loss rate = principal forgiven / balance at default, with the interest-free (deferred) balance and its share given alongside, not added, since it is repaid later without interest | Step 1.31 |
| `model_sample_ead` | Default episodes with the balance 12 months before, EAD ratio and split | Step 1.31 |
| `model_sample_summary` | Rows, events (defaults for PD, losses above zero for LGD, blank for EAD) and default rate or mean by sample and split | Step 1.31 |
| `loan_outcome_24m` | Real 24-month outcome per loan, same layout as `provisional_outcome`; bad = an adjusted default episode starting within 24 months of first payment | Step 1.32 |
| `provisional_vs_real` | Per origination field: information value (deciles of loans with a known outcome; 0.5 in empty cells as in step 1.09) and blank-vs-filled bad-rate ratio under the provisional and the real outcome. Only these two measures are rerun on the real outcome | Step 1.32 |
| `field_leakage_v4`, `feature_catalogue_v4` | The moved V4 versions, kept unchanged for reference (step 1.05 reads layout positions from the catalogue copy) | Steps 1.12a, 1.12b |

## Run order

Module runner: `residential_mortgages/1_data/00_run_module_1.py`. All timestamps are recorded in Indian Standard Time (`Asia/Kolkata`, columns ending `_ist`).

| Number | Script | Step | Stage folder | What it does |
| --- | --- | --- | --- | --- |
| 01 | `01_set_up_database.py` | 1.01 | `a_load_and_reconcile` | Renames legacy tables, rebuilds `loan_months` view, validates schema and control counts |
| 02 | `02_reconcile_to_load_log.py` | 1.02 | `a_load_and_reconcile` | Reconciles loans, monthly rows, and original UPB against `load_log` and published totals |
| 03 | `03_build_economic_data.py` | 1.03 | `a_load_and_reconcile` | Rebuilds national and state macroeconomic series from 1991 with publication-lagged known-at values |
| 04 | `04_check_samples.py` | 1.04 | `a_load_and_reconcile` | Verifies the sample database and 10% development subset against the full database |
| 05 | `05_build_provisional_outcome.py` | 1.04b | `a_load_and_reconcile` | Builds provisional 24-month early screening outcomes (`bad`, `good`, `excluded`, `not_yet_observed`) |
| 06 | `06_build_data_dictionary.py` | 1.05 | `b_data_review` | Builds field layout, data dictionary, grain checks, and decade fill-rate heatmap |
| 07 | `07_check_data_quality.py` | 1.06 | `b_data_review` | Checks missingness by vintage, blank-vs-filled bad rates, duplicates, and key integrity |
| 08 | `08_check_monthly_history.py` | 1.07 | `b_data_review` | Checks monthly history gaps, post-exit rows, silent stops, seasoned loans, and servicer changes |
| 09 | `09_profile_fields.py` | 1.08 | `b_data_review` | Profiles distributions, percentiles and 1% tails, round-value spikes, and impossible values |
| 10 | `10_screen_field_pairs.py` | 1.09 | `b_data_review` | Screens origination fields via information value, correlations, Cramer's V, and VIF |
| 11 | `11_profile_by_vintage_and_state.py` | 1.10 | `b_data_review` | Profiles portfolio stability across eras, states, and active loan-months |
| 12 | `12_concentration_sellers_and_areas.py` | 1.11a | `b_data_review` | Analyses seller and servicer concentration and MSA/ZIP3 pooling thresholds |
| 13 | `13_check_risk_story.py` | 1.11b | `b_data_review` | Checks risk monotonicity by purpose within score bands and occupancy within LTV bands |
| 14 | `14_audit_leakage.py` | 1.12a | `b_data_review` | Audits field timing classes (`origination`, `lag_1m`, `quarantined`) and prior screens |
| 15 | `15_build_feature_catalogue.py` | 1.12b | `b_data_review` | Builds the approved feature register joining dictionary, leakage, and screening outputs |
| 16 | `16_build_clean_tables.py` | 1.13 | `c_clean_data_and_defaults` | Builds narrow typed clean loan and monthly tables, workout cash flows, and estimated early balances |
| 17 | `17_build_roll_forward.py` | 1.14 | `c_clean_data_and_defaults` | Builds monthly loan-count and balance roll-forward bridges and re-aging flags |
| 18 | `18_build_default_episodes.py` | 1.15 | `c_clean_data_and_defaults` | Identifies default episodes, cures, probation, re-defaults, and COVID deferral sensitivity |
| 19 | `19_build_roll_rates.py` | 1.16 | `c_clean_data_and_defaults` | Computes monthly delinquency transition matrices, 6–36 month projections, and 30-day evidence |
| 20 | `20_build_emergence_and_thresholds.py` | 1.17 | `c_clean_data_and_defaults` | Measures months from first missed payment to default and 60/90/120-day threshold sensitivity |
| 21 | `21_build_vintage_curves.py` | 1.18 | `c_clean_data_and_defaults` | Builds cumulative default, prepayment (SMM/CPR), and competing-risk curves by vintage |
| 22 | `22_build_current_ltv.py` | 1.19 | `c_clean_data_and_defaults` | Calculates indexed and downward-only current LTV, negative equity, and peak-to-trough HPI |
| 23 | `23_build_book_snapshots.py` | 1.20 | `c_clean_data_and_defaults` | Builds December and trailing 24-month book snapshots, 12-month outcomes, and downturn checks |
| 24 | `24_build_population_waterfall.py` | 1.21 | `d_portfolio_analytics` | Builds the population waterfall and compares excluded loans and sample vs full |
| 25 | `25_build_loan_month_features.py` | 1.22 | `d_portfolio_analytics` | Builds monthly origination, lagged behavioural, and macroeconomic features with IV and stability |
| 26 | `26_build_segmentation_tests.py` | 1.23 | `d_portfolio_analytics` | Tests segmentation splits, risk pockets, informative missingness, and segment sufficiency |
| 27 | `27_build_default_outcomes.py` | 1.24 | `d_portfolio_analytics` | Analyses default resolutions, loss components, unpaid interest, forced-sale discounts, and loss triangles |
| 28 | `28_build_forbearance.py` | 1.25 | `d_portfolio_analytics` | Analyses modifications, deferrals, COVID relief, and post-relief re-default behaviour |
| 29 | `29_build_economy_links.py` | 1.26 | `d_portfolio_analytics` | Links quarterly default, cure, prepayment, and loss rates to lagged macroeconomic series |
| 30 | `30_build_cycle_analysis.py` | 1.27 | `d_portfolio_analytics` | Measures downturn duration and recovery, seasonality, and age-period-cohort effects |
| 31 | `31_build_portfolio_mix.py` | 1.28 | `d_portfolio_analytics` | Summarises book composition, risk grids, concentration, early payment default, and occupancy flags |
| 32 | `32_build_representativeness.py` | 1.29 | `d_portfolio_analytics` | Compares the current book against history, dates lending shifts, and sets monitoring baselines |
| 33 | `33_build_survivorship.py` | 1.30 | `d_portfolio_analytics` | Assesses survivorship bias from seasoned late-acquired loans and the 2000 panel start |
| 34 | `34_build_feature_waterfall.py` (`+ 34_feature_waterfall.ipynb`) | 1.22b | `e_model_inputs` | Traces the waterfall from 118 glossary fields to the final feature sets and walkthrough notebook |
| 35 | `35_build_model_samples.py` | 1.31 | `e_model_inputs` | Builds deterministic train, test, and out-of-time model samples for PD, LGD, and EAD |
| 36 | `36_write_findings.py` | 1.32 | `e_model_inputs` | Compares field IV and blank rates on real defaults and writes Module 1 findings and downstream hand-off |
| 37 | `37_write_module_report.py` | 1.33 | `e_model_inputs` | Generates the consolidated Module 1 summary report from validated database tables |

## How to run the whole module

```bash
.venv/bin/python residential_mortgages/1_data/00_run_module_1.py --sample             # sample database, all 37 scripts
.venv/bin/python residential_mortgages/1_data/00_run_module_1.py --sample --from 1.15 # start part-way
.venv/bin/python residential_mortgages/1_data/00_run_module_1.py                      # full data (run by hand)
```

The runner stops at the first failed check. Each script commits only when all its checks pass and logs the run in `run_log`. The module report (`module_report_sample.md` or `module_report_full.md`) and the findings (`e_model_inputs/findings.md` on the full run) are written at the end.

## Full-data results so far (steps 1.01-1.08)

Every check of steps 1.01-1.08 passed on the full database (data cut 2025-12). Outputs are in `a_load_and_reconcile/outputs/full/` and `b_data_review/outputs/full/`. The interim report is `module_report_full.md`; step 1.33 replaces it when the full run ends.

| Step | Checks passed | Warnings | Key result |
|---|---|---|---|
| 1.01 | 8 / 8 | 0 | 57,597,528 loans, unique IDs; 104 quarterly parquet files with one column set, 3,314,483,004 loan-months |
| 1.02 | 10 / 10 | 1 | All 104 quarters tie to `load_log` on loans, loan-months and $12.63 trillion original balance; reporting months 2000-01 to 2025-12 |
| 1.03 | 7 / 7 | 0 | 430 economy months from 1991-01; 52 places of house prices with no gaps; every interpolated month recomputed with no difference; 144,134 territory loans use the US index |
| 1.04 | 24 / 24 | 0 | The 17,275-loan sample and the 5,759,759-loan (10%) development subset match the full data; every PSI below 0.003 |
| 1.04b | 5 / 5 | 1 | Provisional 24-month outcome: bad 747,408 (1.30%), good 54,666,952, excluded 194,992 (0.34%), not yet observed 1,988,176 (3.45%); mature bad rate 1.35% (V4 1.33%) |
| 1.05 | 8 / 8 | 0 | 78 columns in `data_dictionary` (35 loan + 43 monthly); 72 of the first 113 layout positions loaded; restatement counts match |
| 1.06 | 20 / 20 | 10 | No duplicate or orphan keys; all codes are documented Fannie Mae values; 24 of 33 origination fields are at most 5% blank in every year |
| 1.07 | 7 / 7 | 0 | 15,429,074 loans active at the cut, 42,168,452 exited, 2 stopped without an exit code; 12,811 loans (0.02%) have internal gaps; no rows after exit |
| 1.08 | 7 / 7 | 3 | 16 numeric and 12 categorical fields profiled on all rows; 6,716 impossible values recorded and left as they are |

### Reading the full-data results to 1.08
- **Bad rate by vintage (1.04b).** The provisional 24-month bad rate peaks for 2007 (5.4%) and 2008 (5.2%) loans, then for 2019 (5.0%) and 2018 (3.2%) loans, whose 24 months ran into COVID forbearance. It is 0.2-0.5% for 2010-2015. Most 2024-2025 loans are not yet observed, so ignore their bad rates. This outcome is for screening only. Step 1.15 replaces it with the real default definition.
- **Late-starting good loans (1.04b warning).** 2,210,656 good loans (4.04%) have fewer than 25 observed months and no exit code. They first appear up to 6 months after the first payment, the usual delay before Fannie Mae buys a performing loan, so they stay good.
- **Missing data (1.06 warnings).** Blanks follow product history rather than errors. `mi_pct` and `mi_type` are blank wherever there is no mortgage insurance (up to 92.8% in 2010). `co_borrower_credit_score` is blank for single borrowers (up to 57.9%). `orig_classic_fico`, `property_valuation_method` and `io_first_pi_date` are nearly all blank in early years because Fannie Mae added them later. `orig_cltv` is 25% blank in 2000. Loans with a blank credit score have 1.86 times the bad rate, and blank DTI 1.32 times, so blank stays a band of its own.
- **Reporting before origination (1.06 warning).** 117 monthly rows (0.0000%) are dated before the loan's origination date. They are kept and flagged.
- **History (1.07).** Gaps are concentrated in 2000-2008 vintages (at most 0.14% of a year's loans) and none appear from 2020 onwards. The median loan is first seen 1 month after its first payment. 34% of loans changed servicer at least once.
- **Field shape (1.08).** The median credit score is 760 and the median LTV 75. LTV clusters at 80 (19% of loans), 95, 75 and 90. Balance clusters at round amounts and at the old $417,000 conforming limit. Note rates cluster at the ⅛-point grid. Impossible values: 6,323 loans have CLTV below LTV, 391 have DTI of 0 and 2 have terms of 36 and 48 months. They are flagged in `impossible_values`, not changed.
- **Book mix (1.08).** Owner-occupied loans make up 89.6% of loans, investors 6.6% and second homes 3.8%. Purchases are 38.9% of loans, rate-term refinancing 33.7% and cash-out refinancing 27.3%.

## Scripts

### Step 1.01 — Set up database (`a_load_and_reconcile/scripts/01_set_up_database.py`)
Renames legacy tables to plain credit risk names, rebuilds the `loan_months` view over relative parquet paths on the full database (the sample promotes its `_loan_monthly_table` to a `loan_months` table), checks the view-SQL rewrite took effect and that every parquet file has the same column set, validates schema and control counts (after step 1.03, also unique keys and full month/state coverage of the reference tables), and logs the run to `run_log`.

```bash
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/01_set_up_database.py --sample
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/01_set_up_database.py
```

### Step 1.02 — Reconcile to load log (`a_load_and_reconcile/scripts/02_reconcile_to_load_log.py`)
Reconciles `loans`, `loan_months` / parquet metadata, and `orig_upb` totals against `load_log` by quarter (a full outer join, so quarters missing from the ledger get a row with `in_ledger` false and fail; on the sample the ledger columns are full-portfolio reference values and the `*_diff` columns are left blank), verifies loan ID integrity (uniqueness on full; also loans <-> loan_months both ways on sample) and reporting months running from the first acquisition month to `data_cut_month`, checks optional published totals, writes `reconciliation_by_quarter` and `reconciliation_by_quarter.csv`, and logs the run to `run_log`.

```bash
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/02_reconcile_to_load_log.py --sample
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/02_reconcile_to_load_log.py
```

### Step 1.03 — Build economic data (`a_load_and_reconcile/scripts/03_build_economic_data.py`)
Drops `economy_features`, rebuilds `economy_monthly`, `state_house_prices`, and `economy_sources` from `data/raw/macro/` from 1991-01 onwards with `US` territory fallback and publication-lagged known-at columns, builds `state_house_prices_monthly` via log-linear interpolation, validates all 7 checks (including an independent SQL recompute of every interpolated month and of the `interpolated` flag), writes `economy_monthly.csv` and `house_prices_and_unemployment.png`, and logs the run to `run_log`.

```bash
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/03_build_economic_data.py --sample
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/03_build_economic_data.py
```

### Step 1.04 — Check samples (`a_load_and_reconcile/scripts/04_check_samples.py`)
Attaches the full database read-only, verifies sample origination fields, sample `loan_months` history against the full parquet view, quarterly stratification, 10% `development_subset_loans` integrity, and numeric/categorical representativeness (mean, median, 10-band decile PSI, and category shares/PSI), writes `sample_checks` and `sample_checks.csv` in `outputs/sample/`, and logs the run to the sample `run_log`.

```bash
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/04_check_samples.py
```

### Step 1.04b — Build provisional outcome (`a_load_and_reconcile/scripts/05_build_provisional_outcome.py`)
Builds `provisional_outcome` one acquisition quarter at a time over the 24-month window from `first_payment_date` through `first_payment_date + 24 months` (bounded by `data_cut_month`) for early data screening in steps 1.06–1.11 (replaced by the real default definition in step 1.15). Non-bad loans whose window ends after `data_cut_month` are classified as `not_yet_observed` even if they paid off inside the window. Validates row counts, outcome partitions, bad/good invariants, a hand-made known-answer set of 7 loans run through the real builder in an in-memory DuckDB, and V4 benchmark rates (warns if mature bad is outside 1.0-1.7%, excluded is above 1.0%, or not-yet-observed is more than 1pp from V4), warns on late-starting good loans, writes `provisional_outcome_counts.csv`, and logs the run to `run_log`.

```bash
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/05_build_provisional_outcome.py --sample
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/05_build_provisional_outcome.py
```

### Step 1.05 — Build data dictionary (`b_data_review/scripts/06_build_data_dictionary.py`)
Maintains the 118-field Fannie Mae glossary layout reference in `b_data_review/fannie_mae_layout.csv` (positions 1–113 in files with `loaded_as` or a reason group; positions 114–118 added in 2026 marked not in files). Checks partition coverage and non-null keys across `loans` and `loan_months` before scanning, then profiles `loans` and `loan_months` one acquisition quarter at a time up to `data_cut_month` (exact distinct counts on sample; summed per-quarter `loan_id` and one whole-table approximate distinct count per field on full, checked against per-quarter bounds), builds `data_dictionary` across all 78 columns (with `loans_restated_full_population` carrying full-population counts from `origination_restatements` rather than sample-only counts, plus 2000s/2010s/2020s fill rates for `loan_months`), verifies grain, cutoff, layout coverage, completeness, and restatement checks inside a single transaction, logs the run to `run_log`, and exports `data_dictionary.csv` and `monthly_fill_rate_by_decade.png`.

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/06_build_data_dictionary.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/06_build_data_dictionary.py
```

### Step 1.06 — Check data quality (`b_data_review/scripts/07_check_data_quality.py`)
Validates whole-table partition coverage (`loan_months.acquisition_quarter` non-blank and present in `loans`), NULL keys (`loan_id`, `reporting_period` before any date filter), cross-quarter `(loan_id, reporting_period)` duplicates, and allowed monthly values across all rows before scanning `loans` and `loan_months` one acquisition quarter at a time up to `data_cut_month`. Builds `missing_by_vintage` across all 33 origination fields and 26 acquisition years, screens origination fields at least 0.1% blank against `provisional_outcome` (mature `bad` + `good` loans, passing cleanly with `no field to screen` when none qualify; uses the provisional 24-month outcome and is rerun on real defaults in step 1.32), verifies `loans` and `loan_months` uniqueness (cross-checking step 1.05 `data_dictionary` for `loans.loan_id` when present), checks cross-table key integrity and `reporting_period >= orig_date`, validates allowed values on `zero_balance_code`, `modification_flag`, and `delinquency_months`, and checks categorical origination fields against Fannie Mae documented values. Writes `data_quality_checks` and `missing_by_vintage`, logs the run to `run_log` (a failed check rolls the tables back and writes no files), and exports `data_quality_checks.csv`, `missing_by_vintage.csv`, and `missing_by_vintage.png`.

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/07_check_data_quality.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/07_check_data_quality.py
```

### Step 1.07 — Check monthly history (`b_data_review/scripts/08_check_monthly_history.py`)
Scans `loans` and `loan_months` one acquisition quarter at a time using only needed columns up to `data_cut_month`, builds `loan_history_flags` (one row per loan) and `monthly_history_summary` (by `acquisition_year`), verifies grain against the current `loans` table, mutually exclusive lifecycle status (`active_at_cut`, `exited`, `stopped_without_exit`), internal gaps (reconciled to source; real gaps warn above 0.1% and never fail), post-exit rows, annual reconciliation, and a hand-made known-answer case (gap, exit, post-exit row, silent stop, seasoning, servicer change) inside one transaction, logs the run to `run_log`, and exports `monthly_history_summary.csv` and `seasoning_and_gaps_by_year.png`.

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/08_check_monthly_history.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/08_check_monthly_history.py
```

### Step 1.08 — Profile fields (`b_data_review/scripts/09_profile_fields.py`)
Validates whole-table partition coverage and non-null/non-duplicate keys across `loans` and `loan_months`, then profiles `loans` in two whole-table passes (one GROUPING SETS pass for all fields) and `loan_months` (up to `data_cut_month`) one acquisition quarter at a time to build `field_profile` (exact quantiles, moments, tail shares, and top-5 spike flags for 11 origination numeric fields; exact merged per-quarter value-count quantiles for discrete monthly fields `loan_age`, `months_to_maturity`, and `delinquency_months`; exact quantiles on sample and merged fine-bin histograms — `0.001%` for `current_rate`, `$100` bins plus exact zero mass for `current_upb` — on full, with Pébay central moments), `category_mix` (loan and UPB shares summing to 100% across 12 categorical fields), and `impossible_values` (8 range/consistency checks logged as warnings without mutating source data). Independently recomputes percentiles, category counts/balances/shares, and impossible-value counts from source tables inside a single transaction, logs the run to `run_log`, and exports `field_profile.csv`, `category_mix.csv`, `impossible_values.csv`, and `origination_field_histograms.png` (all flagged spikes labelled).

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/09_profile_fields.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/09_profile_fields.py
```

### Step 1.09 — Screen field pairs (`b_data_review/scripts/10_screen_field_pairs.py`)
Reads non-quarantined origination fields from `field_leakage`, verifies `loans` and `provisional_outcome` grain, scans all loans one acquisition quarter at a time to build `field_information_value` and `field_woe_bands` (exact Type-7 deciles of all loans plus `<BLANK>` for numeric/date fields, bad/good counted on mature loans only, 0.5% value pooling into `other` for categoricals, +0.5 zero-cell smoothing), computes pairwise Pearson/Spearman correlations (`field_correlations`), Cramer's V (`field_association`), and VIF (`field_vif`) on `development_subset_loans` (full) or all sample loans (sample), validates 10 checks inside a single transaction (the last three recompute every correlation, Cramer's V and WoE band count in plain SQL and fail on any difference), logs the run to `run_log`, and exports all five CSV tables plus `information_value_ranking.png` and `correlation_heatmap.png`.

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/10_screen_field_pairs.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/10_screen_field_pairs.py
```

### Reading the 1.09 results
- Decile band cuts are taken on all loans (full-population deciles); bad and good counts in each band use mature loans only (`bad` or `good` provisional outcome).
- `orig_date` and `first_payment_date` show high information value because they stand for the loan's vintage (when it was written), not for borrower risk. Treat them as vintage proxies; they are not borrower risk drivers.
- Pairwise VIF overstates overlap when some fields are mostly blank, because each pair uses a different set of loans. Use `vif_complete_cases` as the cross-check.

### Step 1.10 — Over time and by place (`b_data_review/scripts/11_profile_by_vintage_and_state.py`)
Validates whole-table partition coverage, non-null keys (`loan_id`, `reporting_period` before any date filter), and cross-quarter key uniqueness, then profiles `loans`, `provisional_outcome`, `economy_monthly`, and `loan_months` (one acquisition year/quarter at a time up to `data_cut_month`: loans are kept when their acquisition quarter is on or before the cut's quarter, and eras that start after the cut are dropped). Builds `vintage_profile` (including state balance HHI by acquisition year and `bad_rate_immature` = under half the vintage mature, so the rate is not representative), `era_stability` (10-band recovery-era decile and categorical PSI with `0.0001` empty-band floor), `state_profile` (with 95% Wilson confidence intervals), and `active_loans_by_month`, verifies all 9 checks inside one transaction (three recompute every vintage row, state row with Wilson bounds, and all 42 PSI values in plain SQL), logs the run to `run_log`, and exports `vintage_profile.csv`, `era_stability.csv`, `state_profile.csv`, `active_loans_by_month.csv`, `underwriting_by_vintage.png`, `active_loans_by_month.png`, and `bad_rate_by_state.png`.

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/11_profile_by_vintage_and_state.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/11_profile_by_vintage_and_state.py
```

### Step 1.11a — Concentration of sellers, servicers, and areas (`b_data_review/scripts/12_concentration_sellers_and_areas.py`)
Validates whole-table partition coverage and key integrity (`loans` and `loan_months` without date filters, including cross-quarter `loan_id` uniqueness) before scanning one acquisition quarter at a time up to `data_cut_month`. Aggregates annual loan counts and `orig_upb` by `loans.seller_name` and by each loan's latest non-blank `loan_months.servicer_name` up to `data_cut_month`, ranking named entities (excluding Fannie Mae's masked `Other` bucket and blanks while keeping all loans in the denominator) for top 5/10/20 loan and balance shares and computing named-entity balance HHI (0–1 scale; `hhi_balance` is the named entities' contribution over the whole book, a lower bound because the masked `Other` bucket cannot be split, and `hhi_balance_named_only` renormalises over named balance). Applies two-stage geographic pooling at the 1,000-loan threshold across `(field, property_state, original_value)` so small ZIP3s join `rest of state, <state>`, small or blank/`00000` MSAs join `non-metro or small metro, <state>`, and any residual state pool still under 1,000 loans joins `national rest`. Independently reconciles annual counts and UPB totals to `loans`, verifies top-N bounds and monotonicity, independently recomputes all annual seller and servicer shares and HHI across every year via SQL `ROW_NUMBER`, confirms 1-to-1 loan mapping and independently recomputes both pooling stages directly from `loans` to verify every mapping and group size (emitting a sample-only `WARN` for the 1,000-loan threshold), writes `seller_servicer_concentration` and `area_pooling`, logs the run to `run_log`, and exports `seller_servicer_concentration.csv`, `area_pooling.csv`, `area_pooling_summary.csv`, and `seller_concentration_by_year.png`.

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/12_concentration_sellers_and_areas.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/12_concentration_sellers_and_areas.py
```

### Step 1.11b — Check risk story (`b_data_review/scripts/13_check_risk_story.py`)
Joins `loans` and `provisional_outcome` one acquisition quarter at a time across mature loans (`outcome IN ('bad', 'good')`), builds `story_purpose_by_score`, `story_occupancy_by_ltv` (with 95% Wilson confidence intervals), and `story_comparisons` (`real effect` when both groups appear in every observed band and the pairwise bad-rate gap keeps the same sign in all of them, `inconclusive` when some observed band lacks one of the groups, `mix effect` otherwise; a descriptive association, not a causal claim). Independently verifies key integrity, band totals against `provisional_outcome`, SQL-recomputed Wilson bounds, and SQL-recomputed comparison verdicts inside one transaction, logs the run to `run_log`, and exports `story_purpose_by_score.csv`, `story_occupancy_by_ltv.csv`, `story_comparisons.csv`, and `risk_story_checks.png`.

```bash
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/13_check_risk_story.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/13_check_risk_story.py
```

### Step 1.12a - Leakage audit (`b_data_review/scripts/14_audit_leakage.py`)
Classifies every field so no model uses information it would not have had at the time. Monthly fields may be used only from the month before; outcome, exit and loss fields are quarantined (loss amounts are used only to measure realised loss); economy data only through the "known at" columns. Checks: one class per field, no non-input field in the 1.09-1.11b screening tables, differences against V4 must equal the reviewed list (one: `servicer_activity` now quarantined; any other difference fails until reviewed). Warns that 28 origination fields were corrected after delivery for some loans (largest seller_name, 9.8%); by user decision they stay usable with a treatment note (check the as-of value before final model use). `new_loan_rate_pct` and `new_loans_count` are an approved exception to the known-at rule (built from Fannie Mae's own new loans, used with a one-month lag).

### Step 1.12b - Feature catalogue (`b_data_review/scripts/15_build_feature_catalogue.py`)
Brings the leakage class and the findings of steps 1.05-1.11b together, field by field, and gives each a status with a plain treatment note (blank band, keep one of an overlapping group, check by era, segmentation only). Writes `feature_catalogue.csv` and the readable register `feature_catalogue.md` (sample run: in outputs/sample; full run: in b_data_review/). Checks: catalogue keys equal `field_leakage` keys exactly (both directions), quarantined fields never usable, approved fields have a use and a lag, every number and the monotonic flag equal their source table. Restated fields and the economy exception are "approved with treatment". Statuses rest on the provisional outcome (table comment says so) until step 1.32.

### Step 1.13 — Build clean base tables (`c_clean_data_and_defaults/scripts/16_build_clean_tables.py`)
Builds `loans_clean` with plain-word category labels beside coded fields, `origination_month`, `origination_year`, `era` from `settings [eras]`, and `first_payment_month`; processes `loan_months` one acquisition quarter at a time up to `data_cut_month` to create `loan_months_clean` (table in sample DB; sorted quarterly Parquet files in `data/clean/loan_months_clean/` staged in a temporary folder and swapped atomically before creating a relative-path view in full DB) with masked early balances estimated from the amortisation schedule and flagged (`upb_estimated`), carried-forward `modified` flags, and plain-word assistance/deferral labels; and aggregates `workout_cash_flows` across exited loans using the last non-blank value of each loss and disposition field. Validates all five checks inside one transaction (the exit check also proves each flagged exit month is the loan's first source month with an exit code), logs the run to `run_log`, and writes `clean_tables_summary.csv`.

```bash
.venv/bin/python residential_mortgages/1_data/c_clean_data_and_defaults/scripts/16_build_clean_tables.py --sample
.venv/bin/python residential_mortgages/1_data/c_clean_data_and_defaults/scripts/16_build_clean_tables.py
```

### Step 1.14 - Roll-forward (`c_clean_data_and_defaults/scripts/17_build_roll_forward.py`)
Explains every month how the book moved from opening to closing, in loans and in dollars, one acquisition quarter at a time. Opening and closing come from direct counts of open loans, so the bridge is a real test. One window pass per quarter feeds both the bridge and the re-aging events. Checks: count bridge ties every month and equals a direct count; unexplained balance under $1 every month (largest shown; a residual check on the stored components); re-aging events match an independent month-to-month join, event by event (counted by year). Outputs `portfolio_roll_forward.csv` and `balance_waterfall_by_year.png` (yearly inflows and outflows, not a cumulative waterfall; estimated balances hatched and drawn as their own closing line).

### Step 1.15 - Default definition (`c_clean_data_and_defaults/scripts/18_build_default_episodes.py`)
Applies the default definition (Basel CRE36.68-69, IFRS 9 B5.5.37) month by month per loan. Cure needs 3 clean months after an arrears default and 12 after a restructuring (project choice; Basel sets none); unknown months pause the count. The adjusted (main) version does not count COVID forbearance months (2020-03 to 2022-12) toward arrears (BCBS April 2020). A modification flag already on in a loan's first month is not a new restructuring (there is no earlier value to turn from). Restructuring means the carried modification flag turning on. Hand-made loans with known answers (cases 1-11b, including COVID forbearance) are run through the same code on every run. Checks: episodes in order with no overlap, balance at default present, adjusted <= reported, first default month per loan recomputed in SQL over every loan for both versions. Outputs `default_episodes_by_year.csv`, `cure_rates_by_arrears.csv` and `defaults_by_year_reported_vs_adjusted.png`.

### Step 1.16 - Roll rates (`c_clean_data_and_defaults/scripts/19_build_roll_rates.py`)
Turns every loan-month into a state and counts the moves to the next month. Pairs with an unknown-arrears month on either side are left out (exit months always take an exit state). Checks: rates sum to 1, transitions equal the known consecutive month pairs, exits absorb, projected shares sum to 1. Chart `roll_rates_by_era.png`.

### Step 1.17 - Emergence and thresholds (`c_clean_data_and_defaults/scripts/20_build_emergence_and_thresholds.py`)
Shows how long arrears take to become a default (median 2 months on the sample) and why 3 months behind is used: it explains the choice, it does not set it. First hits, cures and the December book are computed once for all three thresholds. Checks: hand-made loans with known emergence and threshold results; emergence never negative and present for every arrears default; fewer loans flagged as the threshold rises; shares between 0 and 1 and NULL only where there is no population; the December 12-month rate recomputed by a different SQL path for every threshold in 2008 and the last complete year; a row for every year and threshold. Chart `cure_and_default_by_threshold.png` (title computed from the data).

### Step 1.18 - Vintage curves (`c_clean_data_and_defaults/scripts/21_build_vintage_curves.py`)
Builds the time profile of default and prepayment. Loans enter the risk set when first seen (late entry) and leave at their first event or censoring. A hand-made set of 10 loans checks the cumulative incidence, and four hand-made loan-months check the partial-prepayment cap, on every run. Checks: curves never fall, CIF default + CIF prepayment <= 1, SMM between 0 and 1, vintage defaults equal the default episodes. Charts `cumulative_default_by_vintage.png`, `prepayment_speed_by_era.png`.

### Step 1.19 - Current LTV (`c_clean_data_and_defaults/scripts/22_build_current_ltv.py`)
Checks: origination value positive, downward-only LTV never below indexed when prices rose, indexed LTV in the origination month equals orig LTV x balance / orig balance, every loan-month has an index, band shares sum to 100%. Charts `negative_equity_share.png`, `peak_to_trough_by_state.png`.

### Step 1.20 - Outcome windows (`c_clean_data_and_defaults/scripts/23_build_book_snapshots.py`)
Builds the yearly book and its one-year outcome, the base of every PD model. Paid-off loans stay in the denominator as no default; censored loans (other exit, stopped reporting, window past the cut) never count as no default. Checks: rows equal open loans per snapshot, every row has an outcome, no loan labelled no_default has a default in its window, long-run average inside the yearly range; censored share printed. Charts `default_rate_history.png`, `censoring_heatmap.png`.

### Step 1.21 - Who is in and who is out (`d_portfolio_analytics/scripts/24_build_population_waterfall.py`)
Checks: start minus every drop equals the end for loans and rows, every drop has a reason, profile groups add to all loans. Chart `population_waterfall.png`.

### Step 1.22 - Risk drivers, feature base (`d_portfolio_analytics/scripts/25_build_loan_month_features.py`)
Checks: feature rows equal clean rows up to the data cut with no duplicate (loan, month) keys; on 1,000 random rows every lagged feature and every economy join is recomputed with separate subqueries (months before t only, known-at economy, new-loan rate from the month before); bands add to the population for every field; IV never negative. Outputs `risk_driver_bands.csv`, `risk_driver_strength.csv`, `risk_driver_pairs.csv` and chart `risk_driver_strength.png`. Pairs are pooled Pearson correlations over all December books together (numeric fields only), so a pair can move together because both follow era or cohort, not within one book. On the full database the Parquet files go to a new timestamped folder (`loan_month_features_<YYYYMMDD_HHMMSS>/`) and the view is repointed to it inside the transaction, so a failed check or a crash before COMMIT leaves the previous view and folder in place; older folders are deleted only after COMMIT. Steps 1.13 and 1.20 work the same way.

### Step 1.22b - Feature waterfall (`e_model_inputs/scripts/34_build_feature_waterfall.py`, notebook `e_model_inputs/notebooks/34_feature_waterfall.ipynb`)
118 glossary fields -> 5 not in the files -> 41 not loaded -> 2 keys -> 19 quarantined -> 21 screened out (weak, segmentation only, repeating, mostly blank) -> 30 kept, plus 26 added (derived and known-at economy) = 56 final features (sample run). Checks: every glossary field once, counts add up at every stage, final set = approved catalogue + derived. Also writes `feature_waterfall.md` and `feature_waterfall.png`. The sample run creates and executes the notebook.
Note: step 1.12b now marks weak (IV < 0.02, unless a real effect in step 1.11b) and repeating fields (weaker of a pair with |r| > 0.7) as not usable.

### Step 1.23 - Segmentation (`d_portfolio_analytics/scripts/26_build_segmentation_tests.py`)
Verdict rule: a significant rate difference (p < 0.05) with drivers ranking differently in a large segment (Spearman < 0.5) = separate model worth testing; a significant difference only = same model with a segment flag; else no split. The p-value comes from a chi-square test on one row per loan (its first December), because the same loan appears in many December books. Checks: segments add to the population and to the distinct loans, p-values in [0, 1], the book rate matches step 1.20's December history, and pockets match an independent recompute. Chart `default_rate_by_segment.png`.

### Step 1.24 - Default outcomes and losses (`d_portfolio_analytics/scripts/27_build_default_outcomes.py`)
Checks: net loss parts add up from the raw workout fields (1 cent), loss rates mostly between -50% and 150% (WARN count), every credit exit has a default episode, the triangle never falls for closed years. Charts `loss_rate_by_ltv_at_default.png`, `months_default_to_sale.png`.

### Step 1.25 - Forbearance (`d_portfolio_analytics/scripts/28_build_forbearance.py`)
Checks: monthly forbearance and COVID deferral counts equal a direct count; re-default rates between 0 and 1; adjusted defaults to date never above reported (a single month can be higher because suspended arrears default later). Chart `covid_forbearance_and_defaults.png`.

### Step 1.26 - Economy links (`d_portfolio_analytics/scripts/29_build_economy_links.py`)
Descriptive only; the stress models are built in Module 6. Checks: every quarter from 2000Q1 to the cut, rates in range, correlations in [-1, 1], every known-at economy value equals the raw value one publication lag earlier. Chart `default_rate_vs_unemployment_and_house_prices.png`.

### Step 1.27 - Cycle (`d_portfolio_analytics/scripts/30_build_cycle_analysis.py`)
Monthly rates come from the roll-forward (open loans) and the adjusted default episodes. Checks: tables have rows and keys, seasonal ratios average 1 in every year, the age-period-cohort fit reproduces the cell rates (R-squared at least 0.3). Chart `default_cycles_2008_and_2020.png`.

### Step 1.28 - Portfolio mix (`d_portfolio_analytics/scripts/31_build_portfolio_mix.py`)
Checks: mix shares add to 100%, grid rows add to the population, HHI in (0, 1], EPD leaves out late-seen loans. Charts `book_mix_over_time.png`, `credit_score_ltv_grid.png`.

### Step 1.29 - Representativeness (`d_portfolio_analytics/scripts/32_build_representativeness.py`)
Checks: PSI never negative and on all 11 bands of every numeric driver, every limit has a size, baseline shares sum to 1. Chart `today_vs_history_psi.png`.

### Step 1.30 - Survivorship (`d_portfolio_analytics/scripts/33_build_survivorship.py`)
Checks: the adjusted risk set never counts months before a loan was first seen (recounted directly), a curve for every vintage, groups add to all loans. Chart `survivorship_effect.png`.

### Step 1.31 - Model samples (`e_model_inputs/scripts/35_build_model_samples.py`)
A fixed rule on loan_id keeps each loan in one split, with no random seed. Checks: no loan in both train and test, out-of-time by date, train and test default rates within 10% (WARN otherwise), every sample's keys unique, its row count equal to the eligible source rows and its copied values equal to the source.

### Steps 1.32 and 1.33 - Findings, hand-off and module report (`e_model_inputs/scripts/36_write_findings.py`, `37_write_module_report.py`)
Step 1.32 builds the real 24-month outcome, compares field strength under the provisional and real outcomes, and writes the findings and the hand-off to Modules 2-7, every number read from a table. Step 1.33 writes the module report for leadership (`module_report_sample.md` or `module_report_full.md`), filled from `e_model_inputs/module_report_template.md` the way the root README is built: an executive summary, what each stage adds for the bank, six key insights with their charts and what they mean, the hand-off to Modules 2-7, how far to trust the numbers, and open items. Every number is read from a table.
