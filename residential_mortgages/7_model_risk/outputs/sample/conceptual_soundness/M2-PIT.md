# Conceptual soundness: M2-PIT Point-in-time PD

Module 2, steps 2.3; owner Credit risk modelling (PD); validator Independent model validation. Written from the tables and `residential_mortgages/2_probability_of_default/README.md`; refreshed on every run.

## Purpose

Point-in-time PD. Uses: provisions, stress. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/2_probability_of_default/README.md`: 5.5.17, B5.5.42, B5.5.52, CRE32.58, CRE36.122–36.126, CRE36.67.

## Method

Logistic calibration of the behavioural score with house price and unemployment terms (`residential_mortgages/2_probability_of_default/README.md`, steps 2.3)

## Data and population

`pit_pd_model`: 6 rows; `pit_pd`: 186,099 rows over 48 snapshots.

## Key assumptions

Gap: nothing recorded. See findings.

## Limitations

- Drops any economy term with a wrong sign or clustered `p > 0.05` and refits with a warning; runs leave-one-December-year-out (LODO) refits in `pit_pd_term_stability.csv` (warning if a kept macro term flips sign or loses significance in any dropped year). (`residential_mortgages/2_probability_of_default/README.md` line 90)
- Scores every performing row of `behavioural_scores` in DuckDB SQL via `pit_macro_lookup` (`economy_monthly` + `state_house_prices_monthly`), routing any row missing a kept macro driver to the `score_only` fallback model (`used_score_only_fallback`) rather than imputing `0.0` (warning if fallback exceeds 1% in any month). (`residential_mortgages/2_probability_of_default/README.md` line 90)
- Runs 20 independent checks (4 self-tests incl. fit-safety and missing-macro fallback, Binomial GLM coefficient parity within `1e-6`, `loan_month_features` vs `pit_macro_lookup` parity, two-way key/label parity with `behavioural_scores`, whole-table SQL PD recompute, Python PD recompute from rejoined `loan_month_features` on all sample / hash-random 1k per stratum on full within `1e-12`, strict `(0, 1)` bounds, mature-window fit-cohort/test/OOT/disjoint-OOT calibration, mature December correlation, and LODO convergence), logs to `run_log`, and writes CSV tables and `pit_pd_vs_observed_by_year.png`. (`residential_mortgages/2_probability_of_default/README.md` line 90)
- `unemployment_change_12m` (`+0.0467`, `se = 0.0350`, clustered `p = 0.1819 > 0.05`) was dropped and refitted (WARN). (`residential_mortgages/2_probability_of_default/README.md` line 194)
- Out-of-time (mature, 70,179 rows / 5,711 loans): mean `pit_pd` = 0.4413% vs observed 0.5258% (-16.07% relative -> PASS, within 20% threshold) (`residential_mortgages/2_probability_of_default/README.md` line 202)
- Upstream limitations: Although upstream `loan_month_features` now applies an additional 1-month macro lag (`t - 1m` vs `t - 13m`), the single-extract FRED/FHFA tables do not contain point-in-time revision-vintage history (initial vs revised BLS/FHFA releases cannot be separated). (`residential_mortgages/2_probability_of_default/README.md` line 206)
- Checks: 20 of 20 passed, 1 warning (`economy_term_dropped`). (`residential_mortgages/2_probability_of_default/README.md` line 207)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Scores every performing row of `behavioural_scores` in DuckDB SQL via `pit_macro_lookup` (`economy_monthly` + `state_house_prices_monthly`), routing any row missing a kept macro driver to the `score_only` fallback model (`used_score_only_fallback`) rather than imputing `0.0` (warning if fallback exceeds 1% in any month). (`residential_mortgages/2_probability_of_default/README.md` line 90)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict`

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M2-PIT-001 | medium | Conceptual soundness gap: no key assumptions recorded for Point-in-time PD | model_inventory | M2-PIT | Record the key assumptions in the module README and rerun 7.2 |
| F-7.2-M2-PIT-002 | medium | Model verdict amber: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict` | model_inventory | M2-PIT | Address the stated weakness or record a compensating control and re-assess the verdict |
