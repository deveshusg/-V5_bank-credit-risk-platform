# Module 2: Probability of Default

Module 2 builds the borrower probability of default (PD) models for US residential mortgages (Fannie Mae data, 2000–2025): a **through-the-cycle (TTC)** PD for Basel capital and a **point-in-time (PIT)** PD for IFRS 9 expected credit losses, together with application and behavioural scorecards, calibration checks, a master rating scale, and independent validation.

## Inputs from Module 1

- `model_sample_pd`: Performing snapshot rows (`snapshot_month`, `loan_id`, `outcome` default/no_default, `split` train/test/out_of_time up to `data_cut_month`).
- `book_snapshots`: Monthly and December snapshot attributes including `months_on_book` and default status.
- `loans`: Origination attributes known at loan approval.
- `loan_month_features`: One-month-lagged behavioural features and known-at macro features.
- `feature_catalogue` and `impossible_values`: Approved feature allowlist, permitted model uses, and out-of-range rules.
- `economy_monthly` and `state_house_prices_monthly`: Publication-lagged known-at macro series.
- `default_rate_summary`: Long-run average 12-month default rate and downturn reference years.
- `development_subset_loans`: Deterministic 10% development loan subset used for Python fitting on the full database.

## Run order

Module runner: `residential_mortgages/2_probability_of_default/00_run_module_2.py`. All timestamps are recorded in Indian Standard Time (`Asia/Kolkata`, columns ending `_ist`).

| Step | Script | Status | What it does |
| --- | --- | --- | --- |
| 2.1 | `scripts/01_build_application_scorecard.py` | Built | Builds and scores the origination points scorecard on loans with `months_on_book <= 24` |
| 2.2 | `scripts/02_build_behavioural_scorecard.py` | Built | Builds and scores the behavioural points scorecard using lagged performance features |
| 2.3 | `scripts/03_build_point_in_time_pd.py` | Built | Calibrates point-in-time 12-month PD incorporating known-at macroeconomic drivers |
| 2.4 | `scripts/04_build_through_the_cycle_pd.py` | Built | Derives through-the-cycle PD anchored to the long-run average default rate with the 0.05% Basel PD floor |
| 2.5 | `scripts/05_check_calibration.py` | Built | Checks PIT and TTC calibration across splits and December years, builds `pd_estimates`, and measures cyclicality |
| 2.6 | `scripts/06_build_master_rating_scale.py` | Built | Maps TTC PD onto 15 geometric performing grades plus default grade `D`, checks concentration limits, and computes 12-month grade migration |
| 2.7 | `scripts/07_validate_pd.py` | Built | Runs independent validation on mature windows, back-tests `capital_pd` and `grade_pd`, derives `pd_model_verdict` and `pd_final`, and writes `pd_validation_report_<sample\|full>.md` |

## How to run the module

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/00_run_module_2.py --sample          # sample database
.venv/bin/python residential_mortgages/2_probability_of_default/00_run_module_2.py --sample --from 2.1
.venv/bin/python residential_mortgages/2_probability_of_default/00_run_module_2.py                   # full database (run by hand)
```

## Tables

| Name | What it holds | Built by |
| --- | --- | --- |
| `application_scorecard_bands` | Coarse-classed origination bands with open-ended outer bounds or value lists, blank handling, train counts, bad rates, WoE, IV contribution, loan-clustered Logit coefficient, and scaled points (600 at 30:1 good:bad odds, 20 PDO) | Step 2.1 |
| `application_scorecard_fields` | Screening and loan-clustered Logit selection ledger for all 27 Step 2.1 origination candidates (`catalogue_status`, `came_back_from_112b`, `iv`, `spearman_r`, `kept`, `reason_dropped`, `coefficient`, `std_error`, `p_value`, `vif`) | Step 2.1 |
| `application_scores` | SQL-scored `application_score` compiled from `application_scorecard_bands` for every row of `model_sample_pd` joined to `book_snapshots` with `months_on_book <= 24` | Step 2.1 |
| `application_scorecard_sensitivity` | Restatement sensitivity refits excluding `orig_ltv` and `credit_score` one at a time, reporting mature test Gini change and 5pp warning flag | Step 2.1 |
| `behavioural_scorecard_bands` | Coarse-classed behavioural bands (`application_score` plus lagged monthly features) with bounds or value lists, standalone recency blank handling, train counts, bad rates, WoE, IV contribution, loan-clustered Logit coefficient, and scaled points (600 at 30:1 good:bad odds, 20 PDO) | Step 2.2 |
| `behavioural_scorecard_fields` | Screening and loan-clustered Logit selection ledger for all 12 Step 2.2 candidate fields (`iv`, `kept`, `reason_dropped`, `coefficient`, `std_error`, `p_value`, `vif`) | Step 2.2 |
| `behavioural_scores` | SQL-scored `application_score` and `behavioural_score` for every performing row of `book_snapshots` up to `data_cut_month` (`in_model_sample`, `split`, and `outcome` populated for `model_sample_pd` rows and NULL outside) | Step 2.2 |
| `pit_pd_model` | Point-in-time logistic regression coefficients, loan-clustered standard errors, clustered p-values, kept flags, source `macro_series`, `transformation`, and notes for both `with_economy` and `score_only` fits (IFRS 9 scenario hand-off table) | Step 2.3 |
| `pit_pd` | SQL-scored `pit_pd_score_only`, macro-adjusted `pit_pd`, and `used_score_only_fallback` flag for every row of `behavioural_scores`, alongside raw `unemployment_change_12m` and `state_hpi_change_12m` | Step 2.3 |
| `ttc_pd_anchor` | Central-tendency calibration anchor (`long_run_average_target` on development `train` mature Decembers, informational `long_run_average_dev_book` and `long_run_average_all_years`, `intercept_shift_k`, pre- and post-floor achieved averages, `years_used`, `years_all_mature`, `rows_floored`, and `pd_floor` with regulatory citations) | Step 2.4 |
| `ttc_pd` | Intermediate loan-level SQL-scored `ttc_pd` and `floored` flag alongside `pit_pd` and `behavioural_score` for every performing book row of `pit_pd` up to `data_cut_month` | Step 2.4 |
| `pd_estimates` | Intermediate joined Module 2 PD table (one row per performing book row of `behavioural_scores` up to `data_cut_month`): `snapshot_month`, `loan_id`, `in_model_sample`, `split`, `outcome`, `application_score`, `behavioural_score`, `pit_pd`, `ttc_pd` (Step 2.7 later produces final capital `pd_final`) | Step 2.5 |
| `calibration_results` | Mature-window calibration-in-the-large with loan-bootstrap p-values and 95% CIs (by split and mature December year), approximate December-snapshot Hosmer-Lemeshow goodness-of-fit and one-sided 99% binomial decile tests, and cyclicality index rows (`test`, `scope`, `split`, `year_or_decile`, `rows`, `expected`, `observed`, `difference`, `ratio`, `statistic`, `p_value`, `verdict`, `note`) | Step 2.5 |
| `cyclicality` | Yearly mature December performing-book calibration and cyclicality series (`year`, `rows`, `observed_rate`, `mean_pit_pd`, `mean_ttc_pd`) | Step 2.5 |
| `cyclicality_measures` | Summary cyclicality indexes (`cyclicality_index_pit`, `cyclicality_index_ttc`) and underlying yearly standard deviations across mature December years | Step 2.5 |
| `master_rating_scale` | 15 geometric assignment grades from `0.05%` (`CRE32.58`) to `30%` (grade 15 open-ended above) plus default grade `D`, with `midpoint_pd` scale descriptor and `CRE36.82` calibrated capital pool `grade_pd` (`observed_lra_pd`, `mean_ttc_pd_dev`, `years_used`, `dev_rows`, `defaults_used`, `low_default_fallback_used`, `pava_adjusted`, `grade_order`) | Step 2.6 |
| `rating_grades` | Grade assignment for every performing row of `pd_estimates` (`1`–`15`) and every in-default or probation row of `book_snapshots` (`D`) up to `data_cut_month` (`snapshot_month`, `loan_id`, `grade`, `ttc_pd`, `pit_pd`) | Step 2.6 |
| `grade_summary` | Pooled and latest December snapshot performance and exposure shares per grade (`grade`, `lower_pd`, `upper_pd`, `midpoint_pd`, `grade_pd`, mature `december_rows_with_outcome`, `defaults`, `observed_default_rate`, `mean_ttc_pd`, `total_balance`, `share_of_rows`, `share_of_balance`, and latest December shares) | Step 2.6 |
| `grade_migration` | 12-month December-to-December transition counts and rates (`from_grade` to `to_grade`, `D`, and `exited` = absent at `t+12m`) pooled over all consecutive December pairs and for the latest year | Step 2.6 |
| `pd_validation_results` | Structured validation tests across mature-window discrimination (AUC/Gini with loan-clustered 95% CI, KS, Gini drops, calendar sensitivity), OOT and full-history `capital_pd`/`grade_pd` calibration (binomial, Poisson-binomial, `jeffreys_lower_tail_p`), stability PSI, MoC, and low-default grades with green/amber/red traffic lights (`rows`, `defaults`, `ci_lower`, `ci_upper`) | Step 2.7 |
| `grade_backtest` | Per performing grade (`1`–`15`) and mature December year (`2000`–`2024`, split `development` vs `out_of_time`) back-test counts and observed rates alongside both pre-margin `grade_pd` (`_pool`) and published `capital_pd` (`_capital`) expected defaults, binomial p, `jeffreys_lower_tail_p`, and traffic lights | Step 2.7 |
| `margin_of_conservatism` | Basel `CRE36.67` Margin of Conservatism components (project conventions A/B/C): Category A (explicit PD data-deficiency flags), Category B (methodological era pooling), and Category C (one-sided 95% yearly t-interval around development train LRA) | Step 2.7 |
| `low_default_estimates` | Independent one-period Pluto-Tasche 90% upper PD bounds (sensitivity benchmark) beside `grade_pd` and `capital_pd` for performing grades with fewer than 20 defaults pooled across mature Decembers | Step 2.7 |
| `pd_model_verdict` | Structured model approval criteria and overall verdict (`approved`, `approved with conditions`, or `not approved`), kept separate from script execution status (`run_log`) | Step 2.7 |
| `pd_final` | Final Module 2 performing-book PD table (`pd_estimates` columns plus `grade`, Step 2.6 `grade_pd`, `margin`, and `capital_pd` floored at `0.05%` and capped at `100%`; defaulted/probation loans carry `grade = 'D'` in `rating_grades` with `PD = 1.0`) | Step 2.7 |

## Scripts

### Step 2.1 — Build application scorecard (`scripts/01_build_application_scorecard.py`)

Evaluates approved `PD application` origination features from `feature_catalogue` plus origination fields excluded in Step 1.12b only as weak or repeating (27 candidates total, excluding keys, segmentation-only, and mostly blank fields; treating `impossible_values` as blank). Stages mature development `train` rows (`months_on_book <= 24`, `snapshot_month <= development_cut` and `<= data_cut_month - 12m`) once, coarse-classes numeric fields from SQL quantiles and SQL grouped Spearman into contiguous open-ended monotone bands (`>= 5%` train rows and `>= 10` defaults on sample / `100` on full, `1%` blank rule) and categorical fields (`5%` threshold, `other` pooling, `1%` blank rule), drops weak fields (`IV < 0.02`), removes correlated WoE pairs (`|Pearson r| > 0.7`) and multicollinear fields (exact-inverse `VIF > 5`, rejecting singular designs), fits loan-clustered `statsmodels.Logit` (`cov_type='cluster'` by `loan_id`, bounded at `<= 3,000,000` rows on full via `development_subset_loans`, digit filter, and `HASH(loan_id)` whole-loan cap), prunes wrong-sign or insignificant (`p > 0.05`) fields, scales points (600 at 30:1 good:bad odds, 20 PDO), scores every population row in DuckDB SQL from the persisted `application_scorecard_bands` table, computes mature-window Gini/KS with 200-draw loan-level bootstrap 95% intervals plus loan-disjoint OOT (while partial-window rows are scored and reported only by row count as "scored, not judged (window incomplete)"), runs restatement sensitivity refits without `orig_ltv` and without `credit_score`, runs 17 independent validation checks (15 `pd_common` self-tests incl. open-top/singular-VIF/fit-safety, row-by-row key/split/outcome parity, all-27-field band coverage/size/WoE/IV/direction-specific monotonicity, whole-table SQL + Python score recomputes, second-way Gini/KS recomputes, and sensitivity gates), logs to `run_log`, and writes CSV tables and `application_score_bad_rate.png`.

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/01_build_application_scorecard.py --sample
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/01_build_application_scorecard.py
```

### Step 2.2 — Build behavioural scorecard (`scripts/02_build_behavioural_scorecard.py`)

Scores the Step 2.1 `application_score` across every performing row of `book_snapshots` up to `data_cut_month` and combines it with 11 one-month-lagged behavioural features from `loan_month_features` (no macroeconomic fields). Stages mature development `train` rows (`snapshot_month <= development_cut` and `<= data_cut_month - 12m`) once in DuckDB (`beh_train_stage`), keeps `0 / 1 / 2+` natural bands for months-behind fields (an approved departure from the 5% row-share rule, merging only if below the minimum train defaults of `10` sample / `100` full, and exempt from monotone PAVA merging with a `WARN` if non-monotone), treats boolean flags as two-band categoricals (`false`, `true`), keeps `<BLANK>` always standalone (never absorbed) for `months_since_last_arrears` while measuring the 5% band rule against all train rows, and coarse-classes continuous fields from SQL `QUANTILE_CONT` deciles and SQL grouped Spearman without pulling distinct continuous values into Python. Applies `IV >= 0.02`, `|r| <= 0.70`, exact-inverse `VIF <= 5`, and loan-clustered `statsmodels.Logit` (`cov_type='cluster'` by `loan_id`, bounded at `<= 3,000,000` rows on full via `development_subset_loans`, digit filter, and `HASH(loan_id)` whole-loan cap, rejecting non-converged/non-finite/singular fits) with sign `< 0` and `p <= 0.05`. Scales points (600 at 30:1 good:bad odds, 20 PDO), scores every performing book row in DuckDB SQL, computes mature-window Gini/KS with 200-draw loan-level bootstrap 95% intervals plus loan-disjoint OOT (reporting partial 2025 OOT and non-sample performing rows by row count only as scored, not judged), runs 23 independent validation checks (15 `pd_common` + 2 Step 2.2 self-tests, 1-to-1 `loan_month_features` coverage, key/split/outcome parity, all-12-field band coverage/size/WoE/IV/monotonicity, fit convergence, independent formula points recompute from `(intercept, coef, woe)`, Step 2.1 `application_score` parity, whole-table SQL + Python score recomputes on all sample / hash-random 1k per stratum on full, second-way Gini/KS recomputes for both behavioural and application scores, and OOT lift checks), logs the run to `run_log`, and writes CSV tables and `behavioural_vs_application_gini.png`.

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/02_build_behavioural_scorecard.py --sample
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/02_build_behavioural_scorecard.py
```

### Step 2.3 — Build point-in-time PD (`scripts/03_build_point_in_time_pd.py`)

Turns the Step 2.2 `behavioural_score` into a point-in-time 12-month PD conditional on the current (known-at) economy for IFRS 9. Stages mature development `train` rows (`snapshot_month <= development_cut` and `<= data_cut_month - 12m`, bounded at `<= 3,000,000` rows on full via `development_subset_loans`, digit filter, and `HASH(loan_id)` whole-loan cap) joined to `loan_month_features` (`reporting_period - 1m` vs `- 13m` macro changes), converts `behavioural_score` to its shifted score coordinate `(behavioural_score - 600) / 20 * ln(2) - ln(30)`, and fits loan-clustered `statsmodels.Logit` (`cov_type='cluster'` by `loan_id`, rejecting non-converged, non-finite, or singular fits) for both `score_only` (on all fit rows) and `with_economy` (`score_logodds`, `unemployment_change_12m`, `state_hpi_change_12m`). Drops any economy term with a wrong sign or clustered `p > 0.05` and refits with a warning; runs leave-one-December-year-out (LODO) refits in `pit_pd_term_stability.csv` (warning if a kept macro term flips sign or loses significance in any dropped year). Writes `pit_pd_model` with `macro_series` and `transformation` for Module 4 IFRS 9 scenario forecasting (`5.5.17`, `B5.5.42`, `B5.5.52`) without Basel floors or margins. Scores every performing row of `behavioural_scores` in DuckDB SQL via `pit_macro_lookup` (`economy_monthly` + `state_house_prices_monthly`), routing any row missing a kept macro driver to the `score_only` fallback model (`used_score_only_fallback`) rather than imputing `0.0` (warning if fallback exceeds 1% in any month). Runs 20 independent checks (4 self-tests incl. fit-safety and missing-macro fallback, Binomial GLM coefficient parity within `1e-6`, `loan_month_features` vs `pit_macro_lookup` parity, two-way key/label parity with `behavioural_scores`, whole-table SQL PD recompute, Python PD recompute from rejoined `loan_month_features` on all sample / hash-random 1k per stratum on full within `1e-12`, strict `(0, 1)` bounds, mature-window fit-cohort/test/OOT/disjoint-OOT calibration, mature December correlation, and LODO convergence), logs to `run_log`, and writes CSV tables and `pit_pd_vs_observed_by_year.png`.

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/03_build_point_in_time_pd.py --sample
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/03_build_point_in_time_pd.py
```

### Step 2.4 — Build through-the-cycle PD (`scripts/04_build_through_the_cycle_pd.py`)

Derives an **intermediate loan-level** through-the-cycle (TTC) 12-month PD providing borrower rank ordering within a cycle-neutral portfolio level. Starting from the Step 2.3 `score_only` Platt calibration (`a0 + b0 * score_logodds`), solves for the additive logit shift `k` using `scipy.optimize.brentq` over grouped `(year, behavioural_score)` counts restricted strictly to **development mature `train` Decembers** (`split = 'train'`, `snapshot_month <= development_cut` and `<= data_cut_month - 12m`), so `test` and `out_of_time` rows never enter the anchor, while reporting the development-book (`train + test`) and all-mature-years (`2000–2024`) LRAs from `default_rate_history` as informational benchmarks. Capital PD is **not** taken directly from loan-level `ttc_pd`: it is set per rating grade (pool) in Step 2.6 from observed long-run default rates (`CRE36.82`) with Margin of Conservatism (`CRE36.67`) and the `0.05%` PD floor (`CRE32.58`), and validated in Step 2.7. Applies `ttc_pd = max(ttc_pd, pd_floor)` in DuckDB SQL across every performing row of `pit_pd` up to `data_cut_month`. Runs 13 independent validation checks (an unequal-year, unequal-score analytical known-answer `k`-solver test that pooled weighting fails; grouped Spearman self-test; Basel 5-year minimum history check; independent `CRE32.58` `0.05%` PD floor validation; consolidated mature-December SQL recompute of the pre-floor anchor from source `behavioural_scores`; explicit bisection recompute of `k`; two-way key and payload parity with `pit_pd`; whole-table SQL recompute and finite `[pd_floor, 1)` bounds; Python recompute across every distinct `(behavioural_score, ttc_pd, floored)` tuple and a hash-random sample / full sample; grouped rank-order preservation; source-recomputed yearly summary including `observed_rate`; `default_rate_history` / `default_rate_summary` reconciliation; and year-to-year stability), logs to `run_log`, and writes CSV tables and `ttc_vs_pit_by_year.png`.

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/04_build_through_the_cycle_pd.py --sample
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/04_build_through_the_cycle_pd.py
```

### Step 2.5 — Calibration checks and cyclicality (`scripts/05_check_calibration.py`)

Joins Steps 2.2–2.4 in SQL to write the intermediate `pd_estimates` table (one row per performing book row of `behavioural_scores` up to `data_cut_month`; Step 2.7 later adds MoC and grade into `pd_final`). Restricts all 12-month calibration, decile, and cyclicality evaluations to mature windows (`snapshot_month <= data_cut_month - 12m`), reporting incomplete-window 2025 rows and non-sample performing rows as informational coverage counts only. Computes loan-level bootstrap p-values and 95% ratio CIs (`exact_loan_bootstrap` when `<= 200k` loans, `2,000` loan-hash clusters at full scale) for calibration-in-the-large across PIT (`train` INFO, `test` gate, mature `out_of_time` gate, `out_of_time_december` INFO) and TTC (split diagnostics plus `development_years` in-sample INFO, `out_of_time_years` gate against observed, and retrospective `all_mature_years` INFO). Runs SQL `NTILE(10)` Hosmer-Lemeshow (with sparse-cell `< 5` pooling in notes) and one-sided 99% binomial decile tests on mature December snapshots (`test` and `out_of_time_december`, one row per loan per year, labelled approximate). Computes mature December `cyclicality` and PIT/TTC cyclicality indexes `std(yearly mean PD) / std(yearly observed rate)` (handling flat observed series and zero TTC volatility safely). Verifies 5 known-answer/edge-case self-tests, two-way `pd_estimates` grain and source parity across Module 1 (`book_snapshots`, `model_sample_pd`) and Steps 2.1–2.4, scale-aware SQL/Python recomputations of every stored row, p-value, failed-decile count, and index read back from DuckDB, logs the run to `run_log`, and writes CSVs and charts.

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/05_check_calibration.py --sample
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/05_check_calibration.py
```

### Step 2.6 — Master rating scale (`scripts/06_build_master_rating_scale.py`)

Builds the 16-grade master rating scale (`master_rating_scale`, kept under the Step 2.6 specification name rather than renaming to `rating_scale` for Step 2.7 compatibility): 15 geometric assignment boundaries from the `0.05%` PD floor (`regulatory_parameters.toml` `[pd_floor]`, Basel `CRE32.58`) to the `30%` grade-15 reference endpoint (`upper_pd(g) = 0.0005 * (0.30 / 0.0005)^(g/15)` for `g = 1..14`, grade 15 open-ended above, retaining `midpoint_pd` as a scale descriptor) plus default grade `D` for `book_snapshots` rows whose `default_status_adjusted` is `in_default` or `in_probation` (under the project cure policy; Basel `CRE36.73` calls for non-default treatment once no default trigger remains). Calibrates each grade's capital pool `grade_pd` (`CRE36.82`) as the equal-year average of observed 1-year default rates over development mature `train` Decembers (`snapshot_month <= development_cut` and `mature_window_sql`, leaving `test` and `out_of_time` untouched for validation), using `max(observed_lra_pd, mean_ttc_pd_dev)` when `defaults_used < 20`, weighted pool-adjacent-violators (`dev_rows`) for non-decreasing order, `0.05%` floor (`CRE32.58`), and `100%` cap (margin of conservatism is added in Step 2.7). Assigns `rating_grades` in DuckDB SQL, aggregates December counts/balances once (with mature-only 12-month outcomes) into `grade_summary` and `grade_concentration.csv`, and computes `grade_migration` (`exited` = absent at `t+12m`) by pairing distinct December dates before joining `(snapshot_month, loan_id)` to avoid quadratic joins. Validates 5 self-tests, closed-form ladder bounds, independent `bisect_left` + PAVA recomputation of `grade_pd`, PD finiteness/range, two-way key and payload parity, SQL interval + Python `bisect_left` reassignment, safe Spearman (`>= 0.9 - 1e-9`), direct starting-snapshot migration totals, independent source-table concentration recompute (`CRE36.24` retail concentration expectation with `30%` WARN / `50%` FAIL project limits), and full-column scale-aware `grade_summary` recount including latest-December fields, logs to `run_log`, and writes CSVs and charts.

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/06_build_master_rating_scale.py --sample
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/06_build_master_rating_scale.py
```

### Step 2.7 — Independent validation and Module 2 report (`scripts/07_validate_pd.py`)

Runs end-to-end validation across discrimination, calibration/back-testing, stability, Margin of Conservatism, low-default sensitivity, and model verdict (`CRE36.122–36.126`, `CRE36.67`, `CRE36.80–82`, `CRE32.58`, and IFRS 9 `5.5.17` / `B5.5.37` / `B5.5.52`): (1) mature-window (`<= data_cut_month - 12m`) grouped-SQL AUC/Gini with loan-clustered 95% intervals (`loan_bootstrap_gini_ci`, switching to SQL loan-clustered DeLong above 500k loans), Hanley-McNeil vs DeLong SE tolerance check, KS, loan-disjoint OOT, train-to-OOT Gini drops, and OOT yearly sensitivity; (2) `margin_of_conservatism` (`CRE36.67` project conventions A/B/C) using explicit PD data-deficiency flags (`book_snapshots.upb_estimated`, `loan_month_features.current_ltv_known IS NULL`, missing macro / `pit_pd.used_score_only_fallback`, and kept application field restatements in `origination_restatements`) for Category A (`+5%` relative when triggered), era-pooling rule for Category B (`+5%` relative), and one-sided 95% yearly t-interval around development `train` mature December LRA for Category C; (3) `pd_final` carrying `pit_pd` (Module 4 IFRS 9 input), intermediate `ttc_pd`, `grade` (`1`–`15`), `grade_pd` (Step 2.6 pool PD), `margin`, and `capital_pd = min(1.0, max(0.0005, grade_pd * (1 + A + B) + C))` (Modules 3 & 5 capital input; defaulted/probation loans carry grade `D` with `PD = 1.0` in `rating_grades`); (4) mature December back-testing of both `capital_pd` and pre-margin `grade_pd` on OOT (`2021–2024`) and all mature Decembers (`2000–2024`), using heterogeneous Poisson-binomial tails (`exact_poisson_binomial_cf` up to 200k rows, Volkova refined normal above) for annual checks and `jeffreys_lower_tail_p` `P(p <= PD | D, N)` alongside binomial upper-tail p; (5) 20-point behavioural score and grade PSI (`train` vs `out_of_time` and `train` vs latest snapshot); (6) independent one-period Pluto-Tasche 90% sensitivity bounds in `low_default_estimates`; and (7) structured `pd_model_verdict` separate from `run_log` execution status (also printed by `00_run_module_2.py`). Verifies 7 known-answer self-tests, independent second-way recomputes, field-by-field `pd_final` parity and Python `bisect_left` grade reassignment, logs to `run_log`, exports CSVs/PNGs, and writes `pd_validation_report_<sample|full>.md` from committed tables.

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/07_validate_pd.py --sample
.venv/bin/python residential_mortgages/2_probability_of_default/scripts/07_validate_pd.py
```

## Regulatory framework used

- **PD floor (0.05%)**: Basel Framework `CRE32.58` (also stored in `regulatory_parameters.toml` under `[pd_floor]`).
- **Long-run average default rate**: Basel Framework `CRE36.82` (minimum 5-year historical observation period for retail PD).
- **Margin of conservatism (MoC)**: Basel Framework `CRE36.67` (accounting for data deficiencies and estimation uncertainty).
- **Validation**: Basel Framework `CRE36.122–36.127` (ongoing model validation, back-testing, discriminatory power, and calibration checks) and IFRS 9 expected credit loss requirements for point-in-time PD.

## Results (sample database, data cut `2025-12`)

### Step 2.1 — Application scorecard

- **Regulatory reference**: Basel Framework `CRE36.33`, `CRE36.66`, `CRE36.67–36.72`, `CRE36.82`, `CRE36.122–36.126`, `CRE32.58`, and `IFRS 9 B5.5.37` / `5.5.17`.
- **Population (`months_on_book <= 24`)**:
  - Mature windows (`<= 2024-12`): train **16,827** rows / **9,695** loans (119 defaults, 0.707%), test **7,079** rows / **4,092** loans (45 defaults, 0.636%), out-of-time **12,628** rows / **3,697** loans (70 defaults, 0.554%), loan-disjoint out-of-time (loans never in `train`) **11,831** rows / **2,929** loans (67 defaults, 0.566%).
  - Partial 2025 out-of-time window (`out_of_time_partial`): **452** rows — scored, not judged (window incomplete).
- **Features evaluated**: **27** origination candidates (15 approved `PD application` fields plus 12 Step 1.12b `weak`/`repeating` exclusions); 11 dropped as weak (`IV < 0.02`), 3 dropped for correlation (`orig_ltv` with `orig_cltv`, `mi_type` with `orig_cltv`, `mi_pct` with `mi_type`), 5 dropped as not significant under loan-clustered SEs (`p > 0.05`: `property_valuation_method`, `property_type`, `occupancy`, `property_state`, `orig_classic_fico`).
- **8 fields kept**: `credit_score` (IV 1.472), `note_rate` (IV 0.575), `co_borrower_credit_score` (IV 0.554, re-admitted from 1.12b), `dti` (IV 0.414), `orig_cltv` (IV 0.199, re-admitted from 1.12b), `loan_purpose` (IV 0.070), `num_borrowers` (IV 0.059), `orig_upb` (IV 0.026).
- **Mature discrimination (with 200-draw loan-bootstrap 95% intervals)**:
  - Train: Gini = **0.7433** `[0.6909, 0.7931]`, KS = **0.6125**
  - Test: Gini = **0.6808** `[0.6060, 0.7470]`, KS = **0.5382**
  - Out-of-time (mature): Gini = **0.5292** `[0.3031, 0.6763]`, KS = **0.4378**
  - Out-of-time loan-disjoint (mature): Gini = **0.5219** `[0.2592, 0.7178]`, KS = **0.4565**
- **Restatement sensitivity & limitations**:
  - Excluding `orig_ltv` leaves mature test Gini unchanged at **0.6808** (`0.00pp` drop) because `orig_cltv` already replaced `orig_ltv` during correlation screening (`orig_cltv` itself has 3,024 full-population restated loans vs 30,670 for `orig_ltv`). Excluding `credit_score` drops mature test Gini by **8.91pp** to **0.5917** (**WARN**, exceeding 5pp).
  - *Limitations*: Module 1 `loans` carries post-delivery restatements without loan-level correction dates, so approval-time provenance cannot be proved from this extract; the `months_on_book <= 24` early-life population reflects Fannie Mae acquired performing snapshots rather than pure month-0 underwriting; and the default target relies on 3-months-behind, modification-on, and COVID forbearance relief proxies.
- **Departures from audit**:
  - Re-admitting Step 1.12b repeating fields caused `orig_cltv` to replace `orig_ltv` in baseline selection, so the requested `without_orig_ltv` sensitivity shows `0.00pp` impact rather than isolating LTV removal when `orig_cltv` remains.
  - Categorical bands retain the 5% major-value rule and `other` residual pooling (`loan_purpose` `'U'`: 8 rows, 0 defaults) without a 10-default floor per category band, handled via `+0.5` WoE smoothing per Step 2.1 specification.
- **Checks**: 17 of 17 passed, 1 warning (`restatement_sensitivity_credit_score`).
- **Outputs**: `outputs/sample/application_scorecard.csv`, `outputs/sample/application_scorecard_fields.csv`, `outputs/sample/application_score_performance.csv`, `outputs/sample/application_scorecard_sensitivity.csv`, `outputs/sample/application_score_bad_rate.png`.

### Step 2.2 — Behavioural scorecard

- **Regulatory reference**: Basel Framework `CRE36.122–36.126` (ongoing discriminatory power, out-of-time validation, and performance monitoring), `CRE36.68–36.72` (default definition), `CRE36.82`, `CRE32.58`, and `IFRS 9 5.5.17` / `B5.5.37` (dynamic behavioural risk ranking input on performing exposures).
- **Population (`186,099` performing `book_snapshots` rows scored up to `2025-12`)**:
  - Mature windows (`<= 2024-12`): train **42,251** rows / **9,700** loans (433 defaults, 1.025%), test **17,218** rows / **4,098** loans (163 defaults, 0.947%), out-of-time **70,179** rows / **5,711** loans (369 defaults, 0.526%), loan-disjoint out-of-time (loans never in `train`) **43,541** rows / **3,521** loans (223 defaults, 0.512%).
  - Partial 2025 out-of-time window (`out_of_time_partial`): **1,951** rows — scored, not judged (window incomplete).
  - Non-sample performing rows (`NOT in_model_sample`): **54,500** rows — scored, not judged (censored/non-sample).
- **Features evaluated**: **12** candidate fields (`application_score` plus 11 lagged `loan_month_features`); 1 dropped as weak (`IV < 0.02`: `payment_deferral_12m`, IV 0.013), 2 dropped for correlation (`worst_arrears_12m` IV 1.780, `months_behind_last_month` IV 1.552, correlated with `worst_arrears_6m`), 2 dropped for wrong sign (`balance_paid_down_share` IV 0.151, `ever_forbearance_12m` IV 0.117), 2 dropped as not significant under loan-clustered SEs (`months_on_book` `p = 0.5430`, `ever_modified` `p = 0.7342`).
- **5 fields kept**: `worst_arrears_6m` (IV 1.828), `months_since_last_arrears` (IV 1.528), `application_score` (IV 1.517), `rate_incentive` (IV 0.626), `current_ltv_known` (IV 0.473).
- **Mature discrimination vs application score (identical rows, with 200-draw loan-bootstrap 95% intervals)**:
  - Train: Gini = **0.8217** `[0.7906, 0.8475]`, KS = **0.6692** (vs application Gini 0.6337, lift **+0.1881**)
  - Test: Gini = **0.8023** `[0.7526, 0.8495]`, KS = **0.6437** (vs application Gini 0.6030, lift **+0.1992**)
  - Out-of-time (mature): Gini = **0.7341** `[0.6218, 0.8184]`, KS = **0.5964** (vs application Gini 0.5264, lift **+0.2076**)
  - Out-of-time loan-disjoint (mature): Gini = **0.6971** `[0.5658, 0.7912]`, KS = **0.5229** (vs application Gini 0.5640, lift **+0.1330**)
- **What changed vs earlier pre-fix run** (train 0.8212 / test 0.8074 / all-rows OOT 0.7235 with 6 fields):
  - Fixing the upstream `loan_month_features` balance-imputation leak placed `5,227` unverified-balance train rows (`22` defaults, `0.421%` bad rate) into `current_ltv_known` `<BLANK>` (IV 0.473 vs 0.399).
  - Measuring the 5% recency threshold against all train rows with standalone `<BLANK>` condensed `months_since_last_arrears` to two bands (`all non-blank` 6.431% vs `<BLANK>` 0.411%, IV 1.528 vs 2.094), allowing `worst_arrears_6m` (IV 1.828) to win correlation elimination over `months_behind_last_month` (IV 1.552).
  - Switching to loan-clustered SEs (`9,700` train loans) dropped `months_on_book` (`p = 0.5430`), leaving 5 kept fields with mature Gini **0.8217** (train), **0.8023** (test), **0.7341** (mature OOT), and **0.6971** (loan-disjoint OOT).
- **Approved departures & limitations**:
  - *Arrears bands (approved departure)*: Keeping `0 / 1 / 2+` natural bands for `months_behind_last_month`, `worst_arrears_6m`, and `worst_arrears_12m` is an approved departure from the 5% row-share rule because arrears states are always a small share of performing loans; each non-blank band must still hold at least the minimum train defaults (`10` sample / `100` full), and PAVA monotonicity merging is disabled (`WARN` if non-monotone).
  - *Application score baseline*: `application_score` applies Step 2.1 `application_scorecard_bands` directly rather than out-of-fold loan refits so Step 2.2 preserves exact 1-to-1 parity with `application_scores` (`36,986` overlapping rows); Step 2.1's `16,827` early-life train rows overlap Step 2.2's `42,251` train rows, while `out_of_time_disjoint` (`43,541` mature rows / `3,521` unseen loans) reports performance on loans never seen in training.
  - *Upstream limitations*: Single-extract FHFA HPI without release-vintage history, post-delivery origination restatements without correction dates, and proxy default triggers (`3+` months behind, modification flag turning on, COVID forbearance relief).
- **Checks**: 23 of 23 passed, 0 warnings.
- **Outputs**: `outputs/sample/behavioural_scorecard.csv`, `outputs/sample/behavioural_scorecard_fields.csv`, `outputs/sample/behavioural_score_performance.csv`, `outputs/sample/behavioural_vs_application_gini.png`.

### Step 2.3 — Point-in-time PD

- **Regulatory reference & IFRS 9 hand-off**: IFRS 9 `5.5.17`, `B5.5.42`, and `B5.5.52` (forward-looking expected credit losses across probability-weighted economic scenarios) and Basel Framework `CRE36.122–36.126` (internal model calibration and back-testing). The PIT PD produced here is a **12-month PD conditional on the current (known-at) economy**; forward-looking, probability-weighted macroeconomic scenarios (and lifetime risk where required) are applied downstream in **Module 4** through `pit_pd_model` (using stored `term`, `coefficient`, `macro_series`, and `transformation`). Basel PD floors (`CRE32.58`) and Margins of Conservatism (`CRE36.67`) are **not** applied to PIT PD.
- **Population**: **186,099** performing `behavioural_scores` rows scored (`1,951` partial-window 2025 OOT rows and `54,500` non-sample performing rows are scored, not judged). Fitted on **42,251** mature development `train` rows (`9,700` loans, `433` defaults, `1.0248%`). Note: `4,684` rows on `2025-12-01` had `NULL` `unemployment_change_12m` (1-month-shifted missing 2025-10 BLS observation), but `0` rows triggered the `score_only` fallback because `unemployment_change_12m` was dropped from the final model and `state_hpi_change_12m` had `0` missing rows.
- **Fitted models** (loan-clustered `statsmodels.Logit`, `cov_type='cluster'` by `loan_id`):
  - `with_economy`: `intercept = -6.7260` (`se = 0.1053`), `score_logodds = -0.9979` (`se = 0.0269`, `p = 1.99e-300`; near `-1`, confirming 20 PDO scorecard scaling), `state_hpi_change_12m = -5.7735` (`se = 0.6222`, `p = 1.72e-20`, kept). `unemployment_change_12m` (`+0.0467`, `se = 0.0350`, clustered `p = 0.1819 > 0.05`) was **dropped** and refitted (**WARN**).
  - `score_only` (used for TTC anchoring in Step 2.4 and as the missing-macro fallback): `intercept = -6.8266` (`se = 0.1029`), `score_logodds = -1.0022` (`se = 0.0255`).
- **Leave-one-December-year-out (LODO) stability (21 years, 2000–2020)**:
  - `state_hpi_change_12m` (kept): coefficient range **[-6.0668, -5.5210]**, clustered p-value range **[4.65e-22, 1.02e-08]** (never flips sign or loses significance; `fragile = False`).
  - `unemployment_change_12m` (dropped): initial 2-macro LODO coefficient `[+0.0293, +0.0679]`, clustered `p = [0.1122, 0.4301]`.
- **Mature calibration in the large (`snapshot_month <= 2024-12-01`)**:
  - Train (fit cohort): mean `pit_pd` = **1.0248%** vs observed **1.0248%** (**+0.00%** relative)
  - Test: mean `pit_pd` = **0.9349%** vs observed **0.9467%** (**-1.25%** relative)
  - Out-of-time (mature, 70,179 rows / 5,711 loans): mean `pit_pd` = **0.4413%** vs observed **0.5258%** (**-16.07%** relative -> **PASS**, within 20% threshold)
  - Out-of-time loan-disjoint (mature, 43,541 rows / 3,521 loans): mean `pit_pd` = **0.4660%** vs observed **0.5122%** (**-9.01%** relative -> **PASS**)
- **Mature December cycle tracking (2000–2024, 25 years)**:
  - Observed vs `pit_pd` correlation = **0.9316** across 25 years (**0.9451** on 2000–2020 development, **0.3334** on 2021–2024 held-out OOT) vs **0.6964** for `pit_pd_score_only` (2008 peak **3.38%** observed vs **2.79%** `pit_pd` and **1.53%** `pit_pd_score_only`).
- **Upstream limitations**: Although upstream `loan_month_features` now applies an additional 1-month macro lag (`t - 1m` vs `t - 13m`), the single-extract FRED/FHFA tables do not contain point-in-time revision-vintage history (initial vs revised BLS/FHFA releases cannot be separated).
- **Checks**: 20 of 20 passed, 1 warning (`economy_term_dropped`).
- **Outputs**: `outputs/sample/pit_pd_model.csv`, `outputs/sample/pit_pd_by_year.csv`, `outputs/sample/pit_pd_term_stability.csv`, `outputs/sample/pit_pd_vs_observed_by_year.png`.

### Step 2.4 — Through-the-cycle PD

- **Regulatory reference**: Basel Framework `CRE36.82` (long-run average default rate across at least 5 years of observation), `CRE36.80–82` (external data portfolio linkage requirement), `CRE36.62` (pool PD calibration), and `CRE32.58` (`0.05%` retail mortgage PD floor from `regulatory_parameters.toml`).
- **Role in Module 2**: `ttc_pd` is an **intermediate loan-level** cycle-neutral PD used to rank borrowers into master-scale grades; the Basel capital PD is set **per grade** in Step 2.6 from observed long-run default rates (`CRE36.82`) and validated in Step 2.7.
- **Population**: **186,099** performing `pit_pd` rows scored up to `2025-12` (**42,251** development mature `train` Decembers in the anchor; **17,218** mature `test`, **70,179** mature `out_of_time`, **1,951** partial-window 2025, and **54,500** non-sample rows scored but excluded from the anchor).
- **Central-tendency anchor (development `train` mature Decembers, `2000–2020`, 21 years)**: Development `train` LRA target = **0.9658%** (`0.00965760`), additive logit shift `k = -0.078084` applied to Step 2.3 `score_only` (`a0 = -6.826581`, `b0 = -1.002206`), achieving **0.9658%** pre-floor (`rel_diff = 7.18e-16` on source-score SQL recompute) and **0.9658%** post-floor. Informational LRA benchmarks from `default_rate_history`: development-period book (`train + test`, `2000–2020`) = **0.9678%**; all-mature-years book (`2000–2024`, 25 Decembers) = **0.9039%** (`0.00903943`).
- **PD floor (`0.05%`, `CRE32.58`)**: **0** rows floored (**0.00%** of performing rows; minimum `ttc_pd` = `0.000521`, maximum = `0.537699`).
- **Rank order & stability**: Unfloored Spearman vs `pit_pd_score_only` = **1.000000000000** (`1.00000000` overall); year-to-year standard deviation across all 25 mature December years (`2000–2024`) is **0.3102%** for post-floor TTC PD vs **0.6177%** for PIT PD.
- **External-data limitation (`CRE36.80–82`)**: Anchors to public Fannie Mae historical default rates; production IRB deployment requires documenting the link between internal bank portfolio assignment/mix and the external benchmark with internal data as primary evidence.
- **Checks**: 13 of 13 passed, 0 warnings.
- **Outputs**: `outputs/sample/ttc_pd_anchor.csv`, `outputs/sample/ttc_vs_pit_by_year.csv`, `outputs/sample/ttc_vs_pit_by_year.png`.

### Step 2.5 — Calibration checks and cyclicality

- **Regulatory reference**: Basel Framework `CRE36.122–36.126` (ongoing calibration validation and back-testing by risk grade/bucket), `CRE36.82` (long-run average default rate across >= 5 years), `CRE32.58` (`0.05%` PD floor applied to TTC), and `IFRS 9 5.5.17` / `B5.5.49–52` (forward-looking ECL measurement). Equal December weights, the 20% PIT / 10% TTC tolerances, HL/binomial thresholds, and the cyclicality volatility ratio are project diagnostics.
- **`pd_estimates` intermediate table & coverage**: **186,099** performing book rows up to `2025-12` (exact 1-to-1 match with `book_snapshots`, `behavioural_scores`, `pit_pd`, `ttc_pd`, `model_sample_pd`, and overlapping `application_scores`; 0 value mismatches): **129,648** mature `model_sample_pd` rows (`<= 2024-12-01`), **54,500** non-sample performing rows (`54,422` right-censored in 2025 out of `56,373` performing 2025 rows), and **1,951** incomplete-window `2025-01`–`2025-11` sample rows (**205** early defaults, **1,746** payoffs, `10.51%` selected-cohort rate vs `1.29%` mean PIT PD; all-rows OOT `72,130` rows `0.7958%` obs vs `0.4644%` PIT). Incomplete-window and non-sample rows are scored and reported for coverage only — excluded from all calibration and cyclicality gates.
- **PIT calibration in the large (mature `<= 2024-12-01`, with loan-bootstrap p-values)**:
  - `train` (`INFO`, in-sample, `42,251` rows / `9,700` loans): mean `pit_pd` = **1.0248%** vs observed **1.0248%** (`ratio = 1.0000`, `boot_p = 1.0000`, 95% CI `[0.9035, 1.0949]`).
  - `test` (`PASS`, `17,218` rows / `4,098` loans): mean `pit_pd` = **0.9349%** vs observed **0.9467%** (`ratio = 0.9875`, `-1.25%` relative, `boot_p = 0.8861`, 95% CI `[0.8569, 1.1596]`).
  - `out_of_time` (`PASS`, mature `2021-12`–`2024-12`, `70,179` rows / `5,711` loans): mean `pit_pd` = **0.4413%** vs observed **0.5258%** (`ratio = 0.8393`, `-16.07%` relative, `boot_p = 0.2268`, 95% CI `[0.6704, 1.1198]`).
  - `out_of_time_december` (`INFO`, December-only slice, `18,582` rows / `5,700` loans): mean `pit_pd` = **0.4064%** vs observed **0.5704%** (`ratio = 0.7124`, `-28.76%` relative, `boot_p = 0.0050`, 95% CI `[0.5937, 0.8691]`).
- **TTC calibration diagnostics & gate (mature `<= 2024-12-01`, with loan-bootstrap p-values)**:
  - Split diagnostics (`INFO`): `train` **0.9580%** vs **1.0248%** (`ratio = 0.9348`, `-6.52%`, `boot_p = 0.1688`); `test` **0.8734%** vs **0.9467%** (`ratio = 0.9226`, `-7.74%`, `boot_p = 0.3417`); `out_of_time` **0.5308%** vs **0.5258%** (`ratio = 1.0094`, `+0.94%`, `boot_p = 0.9311`).
  - Development years (`INFO`, in-sample `2000–2020`, `21` Decembers): `development_train_years` **0.9658%** vs Step 2.4 anchor **0.9658%** (`-0.00%`); `development_years` (`59,469` rows) **0.9549%** vs observed **0.9678%** (`-1.33%`, `boot_p = 0.7642`).
  - Out-of-time years (`PASS`, `2021–2024`, `4` mature Decembers, `18,582` rows): equal-weight mean `ttc_pd` = **0.5474%** vs observed **0.5686%** (`ratio = 0.9627`, `-3.73%` relative, `boot_p = 0.6663`, 95% CI `[0.8029, 1.1758]`).
  - Retrospective `all_mature_years` (`INFO`, `2000–2024`, `78,051` rows): **0.8897%** vs observed **0.9039%** (`-1.57%`, `boot_p = 0.7053`).
- **Approximate Hosmer-Lemeshow & binomial decile tests (mature December snapshots, 1 row/loan/year)**:
  - `test` (`2000–2020`, `17,218` rows): HL = **8.85** (`p = 0.355`, `df = 8`, `6` sparse cells `< 5`, pooled HL = **5.66** `df = 3, p = 0.129` -> **PASS**); **0 of 10** deciles failed 99% one-sided binomial test (`min p = 0.2664` -> **PASS**).
  - `out_of_time_december` (`2021–2024`, `18,582` rows): HL = **19.81** (`p = 0.01108`, `df = 8`, `8/10` deciles `> 30%`, `7` sparse cells `< 5`, pooled HL = **15.89** `df = 2, p = 0.000355` -> **WARN**); **1 of 10** deciles failed 99% binomial test (`decile 10`, `69` obs vs `45.74` exp, `p = 0.0006866` -> **WARN**).
- **Cyclicality (`25` mature December years, `2000–2024`)**:
  - PIT cyclicality index = **0.8494** (`std(yearly mean pit_pd) = 0.6177%` vs `std(yearly observed) = 0.7271%`).
  - TTC cyclicality index = **0.4265** (`std(yearly mean ttc_pd) = 0.3102%`).
- **Checks**: 21 of 21 passed, 2 warnings (`hosmer_lemeshow_out_of_time_december`, `binomial_deciles_out_of_time_december`).
- **Outputs**: `outputs/sample/calibration_results.csv`, `outputs/sample/cyclicality.csv`, `outputs/sample/calibration_by_decile.png`, `outputs/sample/cyclicality.png`.

### Step 2.6 — Master rating scale

- **Regulatory reference**: Basel Framework `CRE32.58` (`0.05%` residential mortgage PD floor from `regulatory_parameters.toml` `[pd_floor]`), `CRE36.82` (long-run average one-year default rate per grade/pool), `CRE36.73` (cure criteria for `D` / probation), and `CRE36.24` (no undue retail concentration; `30%` WARN / `50%` FAIL project limits).
- **`master_rating_scale` calibration & `rating_grades` population**: **188,076** snapshot rows (**186,099** performing rows graded `1`–`15` from `pd_estimates`; **1,977** `in_default`/`in_probation` rows graded `D` from `book_snapshots`). Pool `grade_pd` is calibrated on development mature `train` Decembers (`2000–2020`, `development_cut = 2020-12-01`, `mature_cut = 2024-12-01`), leaving `test` and `out_of_time` untouched: **6** grades with `< 20` development defaults (`1`–`5`, `11`) take `max(observed_lra_pd, mean_ttc_pd_dev)`, Grades `9` and `10` are pooled by weighted PAVA (`0.026062`), and `grade_pd` spans **0.0694%** (Grade 1) to **20.79%** (Grade 15).
- **December grade profile & monotonicity**: Pooled December snapshots cover **83,985** rows (**78,051** mature performing rows with 12-month outcomes, **702** defaults; **1,211** `D` rows). Mature observed 12-month default rates span **0.0434%** (Grade 1) to **24.22%** (Grade 15), Spearman = **0.9964** across all 15 performing grades (minimum **339** mature outcome rows).
- **Concentration across December snapshots (2000–2025, `grade_concentration.csv`)**: Peak loan share = **30.02%** (`2025` Grade 2, exceeding the 30% soft limit -> **WARN**, below the 50% hard limit -> **PASS**); peak balance share = **25.83%** (`2000` Grade 4).
- **12-month migration**: Pooled (`2000-12 to 2025-12`) covers **79,261** transitions with **47.15%** diagonal share; latest year (`2024-12 to 2025-12`) covers **4,739** transitions with **82.57%** diagonal share (`exited` = absent at `t+12m`).
- **Departures & notes**: Retained `master_rating_scale` as the DuckDB table and CSV name (rather than renaming to `rating_scale`) to preserve continuity with Step 2.6/2.7 references; calibrated `grade_pd` strictly on `split = 'train'` development mature Decembers (`<= development_cut`) rather than `train + test` so Step 2.7 test-split back-tests remain out-of-sample.
- **Checks**: 17 of 17 passed, 1 warning (`concentration_limit_30pct`).
- **Outputs**: `outputs/sample/master_rating_scale.csv`, `outputs/sample/grade_summary.csv`, `outputs/sample/grade_concentration.csv`, `outputs/sample/grade_migration.csv`, `outputs/sample/grade_distribution.png`, `outputs/sample/observed_vs_grade_pd.png`.

### Step 2.7 — Validation and final Module 2 summary

- **Regulatory reference**: Basel Framework `CRE32.58` (`0.05%` PD floor), `CRE36.67` (Margin of Conservatism; Categories A/B/C are project conventions), `CRE36.80–82` (external data linkage and >= 5-year observation history), `CRE36.122–36.126` (ongoing validation, back-testing, stability, escalation), and IFRS 9 `5.5.17`, `B5.5.37`, `B5.5.52`.
- **Model verdict (`pd_model_verdict`, separate from `run_log` pass status)**: **`approved with conditions`** (`amber`) — all core mature OOT discrimination, OOT `capital_pd` back-test, and OOT PSI gates pass, subject to monitoring/remediation conditions for the OOT PIT shortfall (`-16.07%`), train-to-OOT Gini drops (`21.41pp` application / `10.57pp` PIT), latest-snapshot grade PSI (`0.5552`), 1 historical red pooled grade (Grade 10), and `CRE36.80–82` Fannie Mae proxy linkage / restatement & macro-vintage governance.
- **Mature out-of-time discrimination (`<= 2024-12`, `green`, Gini >= 0.50; `56,373` incomplete-window rows scored, not judged)**:
  - PIT PD: Gini = **0.7294** (loan-clustered 95% CI `[0.6339, 0.8102]`, KS = **0.5747**; loan-disjoint OOT = **0.6912**; drop **10.57pp** `red`).
  - Behavioural score & TTC PD: Gini = **0.7341** (`[0.6218, 0.8184]`, KS = **0.5964**; loan-disjoint OOT = **0.6971**; drop **8.77pp** `amber`).
  - Application score (MOB <= 24): Gini = **0.5292** (`[0.3031, 0.6763]`, KS = **0.4378**; loan-disjoint OOT = **0.5219**; drop **21.41pp** `red`).
- **Capital PD & pre-margin pool PD back-tests (`grade_backtest`)**:
  - Out-of-time mature Decembers (`2021–2024`, **18,582** rows, **106** defaults): `capital_pd` expects **179.4** defaults (**0** red grades, **0** red years via heterogeneous Poisson-binomial, **58/60** green cells, **2** amber, **0** red); pre-margin `grade_pd` expects **113.5** defaults (**0** red grades, **1** amber grade, **0/60** red cells).
  - All mature Decembers (`2000–2024`, **374** cells): `capital_pd` has **358** green (**95.7%**), **10** amber, **6** red cells (2008–2009), **1** red pooled grade (Grade 10), and **2** red crisis years (`2008–2009`).
- **Stability (PSI)**: Performing grade PSI is **0.0816** (`green`, train vs OOT) and **0.5552** (`red`, train vs `2025-12`). Behavioural score 20-point band PSI is **0.0510** (`green`, train vs OOT) and **0.0397** (`green`, train vs `2025-12`).
- **Margin of conservatism (`CRE36.67`) & `pd_final` / `rating_grades` consumer hand-off**:
  - Category A = **+5%** relative (explicit PD flags: `12.36%` of mature development rows with `upb_estimated` or missing `current_ltv_known` plus `<= 0.0159%` restated kept application fields without correction dates); Category B = **+5%** relative (era pooling); Category C = **+0.2934%** additive (one-sided 95% yearly t-interval over 21 development `train` Decembers around LRA **0.9658%**, `sd = 0.7795%`).
  - `pd_final` (**186,099** performing rows, grades `1`–`15`): mean `pit_pd` = **0.6625%** (Module 4 IFRS 9 input), mean `ttc_pd` = **0.6811%**, mean `grade_pd` = **0.7401%**, mean `margin` = **0.3674%**, mean `capital_pd` = **1.1075%** (Modules 3 & 5 capital input, bounded `[0.05%, 100%]`, observed `[0.3697%, 23.1585%]`). In-default/probation loans (**1,977** rows) carry grade **`D`** (`PD = 1.0`) in `rating_grades`.
- **Low-default grades (one-period independent sensitivity benchmark)**: **5** performing grades have `< 20` defaults pooled (Grades `1`–`4`, `11`); Pluto-Tasche 90% upper bounds range from **0.9443%** (G1) to **15.5902%** (G11).
- **Checks**: 17 of 17 passed, 8 warnings (`gini_drop_*`, `all_years_capital_pd_red_*`, `stability_grade_psi_latest`).
- **Outputs**: `outputs/sample/pd_validation_results.csv`, `outputs/sample/grade_backtest.csv`, `outputs/sample/margin_of_conservatism.csv`, `outputs/sample/low_default_estimates.csv`, `outputs/sample/pd_model_verdict.csv`, `outputs/sample/roc_curves.png`, `outputs/sample/backtest_traffic_lights.png`, and `pd_validation_report_sample.md`.

### Final Module 2 summary (sample run, all 7 steps)

| Step | Script | Checks | Warnings | Key output |
| --- | --- | ---: | ---: | --- |
| 2.1 | `01_build_application_scorecard.py` | 17 / 17 | 1 | 8-feature origination scorecard (mature OOT Gini **0.5292**, disjoint **0.5219**, KS **0.4378**) |
| 2.2 | `02_build_behavioural_scorecard.py` | 23 / 23 | 0 | 5-feature behavioural scorecard on 186,099 rows (mature OOT Gini **0.7341**, disjoint **0.6971**, KS **0.5964**) |
| 2.3 | `03_build_point_in_time_pd.py` | 20 / 20 | 1 | HPI-conditioned PIT PD (`state_hpi_change_12m = -5.7735`; mature OOT rel **-16.07%**, disjoint **-9.01%**, 25y corr **0.9316**) |
| 2.4 | `04_build_through_the_cycle_pd.py` | 13 / 13 | 0 | Intermediate TTC PD anchored to 21y dev `train` LRA **0.9658%** (`k = -0.078084`, `0` floored on sample, 25y std **0.3102%** vs **0.6177%** PIT) |
| 2.5 | `05_check_calibration.py` | 21 / 21 | 2 | Intermediate `pd_estimates` (186,099 rows), mature PIT/TTC calibration with loan-bootstrap p-values, cyclicality index (PIT **0.8494**, TTC **0.4265**) |
| 2.6 | `06_build_master_rating_scale.py` | 17 / 17 | 1 | 15 performing grades (`CRE36.82` `grade_pd` **0.0694%–20.79%**) + `D`, `rating_grades` (188,076 rows), Spearman **0.9964** |
| 2.7 | `07_validate_pd.py` | 17 / 17 | 8 | Independent validation (`approved with conditions`), OOT `capital_pd` 0 red grades, `pd_final` (mean `capital_pd` **1.1075%**), `pd_validation_report_sample.md` |

Run the entire Module 2 pipeline on the sample database with:

```bash
.venv/bin/python residential_mortgages/2_probability_of_default/00_run_module_2.py --sample
```
