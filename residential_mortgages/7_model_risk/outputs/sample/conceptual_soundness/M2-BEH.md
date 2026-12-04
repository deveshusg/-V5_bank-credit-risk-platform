# Conceptual soundness: M2-BEH Behavioural scorecard

Module 2, steps 2.2; owner Credit risk modelling (PD); validator Independent model validation. Written from the tables and `residential_mortgages/2_probability_of_default/README.md`; refreshed on every run.

## Purpose

Behavioural scorecard. Uses: capital, provisions. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/2_probability_of_default/README.md`: 5.5.17, B5.5.37, CRE32.58, CRE36.122–36.126, CRE36.68–36.72, CRE36.82.

## Method

WoE logistic scorecard on payment behaviour plus the application score (`residential_mortgages/2_probability_of_default/README.md`, steps 2.2)

## Data and population

`behavioural_scorecard_bands`: 28 rows; `behavioural_scorecard_fields`: 12 rows; `behavioural_scores`: 186,099 rows over 48 snapshots.

## Key assumptions

- Upstream limitations*: Single-extract FHFA HPI without release-vintage history, post-delivery origination restatements without correction dates, and proxy default triggers (`3+` months behind, modification flag turning on, COVID forbearance relief). (`residential_mortgages/2_probability_of_default/README.md` line 185)

## Limitations

- Stages mature development `train` rows (`snapshot_month <= development_cut` and `<= data_cut_month - 12m`) once in DuckDB (`beh_train_stage`), keeps `0 / 1 / 2+` natural bands for months-behind fields (an approved departure from the 5% row-share rule, merging only if below the minimum train defaults of `10` sample / `100` full, and exempt from monotone PAVA merging with a `WARN` if non-monotone), treats boolean flags as two-band categoricals (`false`, `true`), keeps `<BLANK>` always standalone (never absorbed) for `months_since_last_arrears` while measuring the 5% band rule against all train rows, and coarse-classes continuous fields from SQL `QUANTILE_CONT` deciles and SQL grouped Spearman without pulling distinct continuous values into Python. (`residential_mortgages/2_probability_of_default/README.md` line 81)
- Features evaluated: 12 candidate fields (`application_score` plus 11 lagged `loan_month_features`); 1 dropped as weak (`IV < 0.02`: `payment_deferral_12m`, IV 0.013), 2 dropped for correlation (`worst_arrears_12m` IV 1.780, `months_behind_last_month` IV 1.552, correlated with `worst_arrears_6m`), 2 dropped for wrong sign (`balance_paid_down_share` IV 0.151, `ever_forbearance_12m` IV 0.117), 2 dropped as not significant under loan-clustered SEs (`months_on_book` `p = 0.5430`, `ever_modified` `p = 0.7342`). (`residential_mortgages/2_probability_of_default/README.md` line 171)
- Approved departures & limitations: (`residential_mortgages/2_probability_of_default/README.md` line 182)
- Arrears bands (approved departure)*: Keeping `0 / 1 / 2+` natural bands for `months_behind_last_month`, `worst_arrears_6m`, and `worst_arrears_12m` is an approved departure from the 5% row-share rule because arrears states are always a small share of performing loans; each non-blank band must still hold at least the minimum train defaults (`10` sample / `100` full), and PAVA monotonicity merging is disabled (`WARN` if non-monotone). (`residential_mortgages/2_probability_of_default/README.md` line 183)
- Upstream limitations*: Single-extract FHFA HPI without release-vintage history, post-delivery origination restatements without correction dates, and proxy default triggers (`3+` months behind, modification flag turning on, COVID forbearance relief). (`residential_mortgages/2_probability_of_default/README.md` line 185)
- Checks: 23 of 23 passed, 0 warnings. (`residential_mortgages/2_probability_of_default/README.md` line 186)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Application score baseline*: `application_score` applies Step 2.1 `application_scorecard_bands` directly rather than out-of-fold loan refits so Step 2.2 preserves exact 1-to-1 parity with `application_scores` (`36,986` overlapping rows); (`residential_mortgages/2_probability_of_default/README.md` line 184)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict`

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M2-BEH-001 | medium | Model verdict amber: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict` | model_inventory | M2-BEH | Address the stated weakness or record a compensating control and re-assess the verdict |
