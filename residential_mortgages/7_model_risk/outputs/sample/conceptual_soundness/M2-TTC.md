# Conceptual soundness: M2-TTC Through-the-cycle PD and master rating scale

Module 2, steps 2.4, 2.5, 2.6, 2.7; owner Credit risk modelling (PD); validator Independent model validation. Written from the tables and `residential_mortgages/2_probability_of_default/README.md`; refreshed on every run.

## Purpose

Through-the-cycle PD and master rating scale. Uses: capital. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/2_probability_of_default/README.md`: 5.5.17, B5.5.37, B5.5.49, B5.5.52, CRE32.58, CRE36.122–36.126, CRE36.24, CRE36.62, CRE36.67, CRE36.73, CRE36.80, CRE36.82.

## Method

Central-tendency anchor to the long-run default rate, 15-grade geometric master scale, margin of conservatism (`residential_mortgages/2_probability_of_default/README.md`, steps 2.4, 2.5, 2.6, 2.7)

## Data and population

`ttc_pd_anchor`: 10 rows; `ttc_pd`: 186,099 rows over 48 snapshots; `master_rating_scale`: 16 rows; `rating_grades`: 188,076 rows over 48 snapshots; `grade_backtest`: 374 rows; `pd_validation_results`: 217 rows; `pd_final`: 186,099 rows over 48 snapshots.

## Key assumptions

- Model verdict (`pd_model_verdict`, separate from `run_log` pass status): `approved with conditions` (`amber`) — all core mature OOT discrimination, OOT `capital_pd` back-test, and OOT PSI gates pass, subject to monitoring/remediation conditions for the OOT PIT shortfall (`-16.07%`), train-to-OOT Gini drops (`21.41pp` application / `10.57pp` PIT), latest-snapshot grade PSI (`0.5552`), 1 historical red pooled grade (Grade 10), and `CRE36.80–82` Fannie Mae proxy linkage / restatement & macro-vintage governance. (`residential_mortgages/2_probability_of_default/README.md` line 259)

## Limitations

- Derives an intermediate loan-level through-the-cycle (TTC) 12-month PD providing borrower rank ordering within a cycle-neutral portfolio level. (`residential_mortgages/2_probability_of_default/README.md` line 99)
- Validates 5 self-tests, closed-form ladder bounds, independent `bisect_left` + PAVA recomputation of `grade_pd`, PD finiteness/range, two-way key and payload parity, SQL interval + Python `bisect_left` reassignment, safe Spearman (`>= 0.9 - 1e-9`), direct starting-snapshot migration totals, independent source-table concentration recompute (`CRE36.24` retail concentration expectation with `30%` WARN / `50%` FAIL project limits), and full-column scale-aware `grade_summary` recount including latest-December fields, logs to `run_log`, and writes CSVs and charts. (`residential_mortgages/2_probability_of_default/README.md` line 117)
- External-data limitation (`CRE36.80–82`): Anchors to public Fannie Mae historical default rates; production IRB deployment requires documenting the link between internal bank portfolio assignment/mix and the external benchmark with internal data as primary evidence. (`residential_mortgages/2_probability_of_default/README.md` line 218)
- Checks: 13 of 13 passed, 0 warnings. (`residential_mortgages/2_probability_of_default/README.md` line 219)
- `out_of_time_december` (`2021–2024`, `18,582` rows): HL = 19.81 (`p = 0.01108`, `df = 8`, `8/10` deciles `> 30%`, `7` sparse cells `< 5`, pooled HL = 15.89 `df = 2, p = 0.000355` -> WARN); 1 of 10 deciles failed 99% binomial test (`decile 10`, `69` obs vs `45.74` exp, `p = 0.0006866` -> WARN). (`residential_mortgages/2_probability_of_default/README.md` line 238)
- Checks: 21 of 21 passed, 2 warnings (`hosmer_lemeshow_out_of_time_december`, `binomial_deciles_out_of_time_december`). (`residential_mortgages/2_probability_of_default/README.md` line 242)
- `30%` WARN / `50%` FAIL project limits). (`residential_mortgages/2_probability_of_default/README.md` line 247)
- Concentration across December snapshots (2000–2025, `grade_concentration.csv`): Peak loan share = 30.02% (`2025` Grade 2, exceeding the 30% soft limit -> WARN, below the 50% hard limit -> PASS); peak balance share = 25.83% (`2000` Grade 4). (`residential_mortgages/2_probability_of_default/README.md` line 250)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Starting from the Step 2.3 `score_only` Platt calibration (`a0 + b0 * score_logodds`), solves for the additive logit shift `k` using `scipy.optimize.brentq` over grouped `(year, behavioural_score)` counts restricted strictly to development mature `train` Decembers (`split = 'train'`, `snapshot_month <= development_cut` and `<= data_cut_month - 12m`), so `test` and `out_of_time` rows never enter the anchor, while reporting the development-book (`train + test`) and all-mature-years (`2000–2024`) LRAs from `default_rate_history` as informational benchmarks. (`residential_mortgages/2_probability_of_default/README.md` line 99)
- Builds the 16-grade master rating scale (`master_rating_scale`, kept under the Step 2.6 specification name rather than renaming to `rating_scale` for Step 2.7 compatibility): 15 geometric assignment boundaries from the `0.05%` PD floor (`regulatory_parameters.toml` `[pd_floor]`, Basel `CRE32.58`) to the `30%` grade-15 reference endpoint (`upper_pd(g) = 0.0005 * (0.30 / 0.0005)^(g/15)` for `g = 1..14`, grade 15 open-ended above, retaining `midpoint_pd` as a scale descriptor) plus default grade `D` for `book_snapshots` rows whose `default_status_adjusted` is `in_default` or `in_probation` (under the project cure policy; (`residential_mortgages/2_probability_of_default/README.md` line 117)
- Runs end-to-end validation across discrimination, calibration/back-testing, stability, Margin of Conservatism, low-default sensitivity, and model verdict (`CRE36.122–36.126`, `CRE36.67`, `CRE36.80–82`, `CRE32.58`, and IFRS 9 `5.5.17` / `B5.5.37` / `B5.5.52`): (1) mature-window (`<= data_cut_month - 12m`) grouped-SQL AUC/Gini with loan-clustered 95% intervals (`loan_bootstrap_gini_ci`, switching to SQL loan-clustered DeLong above 500k loans), Hanley-McNeil vs DeLong SE tolerance check, KS, loan-disjoint OOT, train-to-OOT Gini drops, and OOT yearly sensitivity; (`residential_mortgages/2_probability_of_default/README.md` line 126)
- (6) independent one-period Pluto-Tasche 90% sensitivity bounds in `low_default_estimates`; and (7) structured `pd_model_verdict` separate from `run_log` execution status (also printed by `00_run_module_2.py`). (`residential_mortgages/2_probability_of_default/README.md` line 126)
- Informational LRA benchmarks from `default_rate_history`: development-period book (`train + test`, `2000–2020`) = 0.9678%; all-mature-years book (`2000–2024`, 25 Decembers) = 0.9039% (`0.00903943`). (`residential_mortgages/2_probability_of_default/README.md` line 215)
- External-data limitation (`CRE36.80–82`): Anchors to public Fannie Mae historical default rates; production IRB deployment requires documenting the link between internal bank portfolio assignment/mix and the external benchmark with internal data as primary evidence. (`residential_mortgages/2_probability_of_default/README.md` line 218)
- Departures & notes: Retained `master_rating_scale` as the DuckDB table and CSV name (rather than renaming to `rating_scale`) to preserve continuity with Step 2.6/2.7 references; calibrated `grade_pd` strictly on `split = 'train'` development mature Decembers (`<= development_cut`) rather than `train + test` so Step 2.7 test-split back-tests remain out-of-sample. (`residential_mortgages/2_probability_of_default/README.md` line 252)
- Low-default grades (one-period independent sensitivity benchmark): 5 performing grades have `< 20` defaults pooled (Grades `1`–`4`, `11`); (`residential_mortgages/2_probability_of_default/README.md` line 271)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Model verdict (`pd_model_verdict`, separate from `run_log` pass status): `approved with conditions` (`amber`) — all core mature OOT discrimination, OOT `capital_pd` back-test, and OOT PSI gates pass, subject to monitoring/remediation conditions for the OOT PIT shortfall (`-16.07%`), train-to-OOT Gini drops (`21.41pp` application / `10.57pp` PIT), latest-snapshot grade PSI (`0.5552`), 1 historical red pooled grade (Grade 10), and `CRE36.80–82` Fannie Mae proxy linkage / restatement & macro-vintage governance. (`residential_mortgages/2_probability_of_default/README.md` line 259)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M2-TTC-001 | medium | Model verdict amber: Model verdict (`pd_model_verdict`, separate from `run_log` pass status): `approved with conditions` (`amber`) — all core mature OOT discrimination, OOT `capital_pd` back-test, and OOT PSI gates pass, subject to monitoring/remediation conditions for the OOT PIT shortfall (`-16.07%`), train-to-OOT Gini drops (`21.41pp` application / `10.57pp` PIT), latest-snapshot grade PSI (`0.5552`), 1 historical red pooled grade (Grade 10), and `CRE36.80–82` Fannie Mae proxy linkage / restatement & macro-vintage governance. | model_inventory | M2-TTC | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.2-M2-TTC-002 | high | PD approval criterion max_train_to_oot_gini_drop_pp is red: Largest mature drop in application_score (21.41pp); monitor era drift | pd_model_verdict | max_train_to_oot_gini_drop_pp | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-003 | medium | PD approval criterion oot_pit_calibration_abs_rel_gap_pct is amber: Mature OOT PIT shortfall vs observed (mean=0.4413% vs obs=0.5258%) | pd_model_verdict | oot_pit_calibration_abs_rel_gap_pct | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-004 | medium | PD approval criterion all_years_capital_pd_red_grades is amber: All-mature-years (2000-2024) grades red under capital_pd (1 red; 6 red cells) | pd_model_verdict | all_years_capital_pd_red_grades | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-005 | high | PD approval criterion max_psi_latest_snapshot is red: Max PSI across behavioural score and grades (train vs latest snapshot) | pd_model_verdict | max_psi_latest_snapshot | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-006 | medium | PD approval criterion external_proxy_and_data_governance is amber: Fannie Mae proxy book; 12.36% dev rows lack verified reported LTV; origination restatements lack correction dates; macro uses 1m lag proxy | pd_model_verdict | external_proxy_and_data_governance | Investigate the criterion and remediate or justify |
