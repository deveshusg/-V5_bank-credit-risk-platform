# Conceptual soundness: M4-LTPD Lifetime PD term structure

Module 4, steps 4.2; owner IFRS 9 provisioning; validator Independent model validation. Written from the tables and `residential_mortgages/4_ifrs9_provisions/README.md`; refreshed on every run.

## Purpose

Lifetime PD term structure. Uses: provisions. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/4_ifrs9_provisions/README.md`: 5.5.11, 5.5.17, 5.5.3, 5.5.5, AppendixA, B5.5.11, B5.5.13, B5.5.40, B5.5.43, B5.5.44.

## Method

Competing-risk development hazards scaled per loan to the 12-month PIT PD (`residential_mortgages/4_ifrs9_provisions/README.md`, steps 4.2)

## Data and population

`lifetime_pd_curve`: 721 rows; `loan_pd_multiplier`: 186,099 rows over 48 snapshots; `lifetime_pd`: 188,076 rows over 48 snapshots.

## Key assumptions

- All staging inputs are point-in-time without Basel floors or downturn overlays (`5.5.17`), and discounting uses the contractual `note_rate` as the EIR proxy. (`residential_mortgages/4_ifrs9_provisions/README.md` line 103)
- Quantitative (12-month PD proxy, `(verify B5.5.13)`): `pit_pd` at the snapshot (`pd_now`) compared with the loan's origination PD aged to its current months on book (`pd_reference`), triggered when both `pd_now / pd_reference >= 2.0` and `pd_now - pd_reference >= 0.005` (`0.5` percentage points). (`residential_mortgages/4_ifrs9_provisions/README.md` line 107)
- Qualitative: On a forbearance, trial, or repayment plan (`book_snapshots.forbearance_plan <> 'none'`), forbearance or payment deferral within the prior 12 months (`loan_month_features.ever_forbearance_12m`, `payment_deferral_12m`), modification flag (`loan_month_features.ever_modified`, carried once turned on after a restructuring default; a deliberate, more prudent choice than the 12-month window: once a loan is modified it stays Stage 2 for as long as it performs, and on the sample `966` Stage 2 rows whose only reason is qualitative carry this flag), or `1+` month behind now (watch list). (`residential_mortgages/4_ifrs9_provisions/README.md` line 108)
- Unemployment: base flat at the latest known-at rate at the data cut. (`residential_mortgages/4_ifrs9_provisions/README.md` line 115)
- Scenario-weighted ECL (step 4.4, `5.5.3`, `5.5.5`, `5.5.17`): 12-month ECL for Stage 1 and lifetime ECL for Stages 2 and 3, probability-weighted over the three 4.3 scenarios and discounted at the note rate as the effective-interest-rate proxy. (`residential_mortgages/4_ifrs9_provisions/README.md` line 116)
- This is a simplification: a historical allowance would have used the scenarios available at that date. (`residential_mortgages/4_ifrs9_provisions/README.md` line 116)
- Stage 1 exposures receive 12-month ECL (`5.5.5`) and Stage 2 and Stage 3 exposures receive lifetime ECL (`5.5.3`), discounted at the contractual note rate as the effective interest rate (EIR) proxy without Basel regulatory PD/LGD floors or downturn adjustments (`5.5.17`). (`residential_mortgages/4_ifrs9_provisions/README.md` line 3)

## Limitations

- `505` first defaults and `9,717` full payoffs; months on book from `184` onward carry the last reliable hazard (thin tail). (`residential_mortgages/4_ifrs9_provisions/README.md` line 148)
- Scaling: all `186,099` Stage 1/2 rows solved; the 12-month PD from the term structure equals `pit_pd` within `2.8e-16` (no capped multipliers, at most `7` Newton steps). (`residential_mortgages/4_ifrs9_provisions/README.md` line 149)
- By cohort, `18` of `44` cohort-horizon rows miss by more than 25% relative, `12` of them outside the interval: the term structure under-predicts the 2006-2007 cohorts (the crisis deepened after the 12-month PIT anchor) and 2018-2019 (pandemic), and over-predicts 2001-2003. (`residential_mortgages/4_ifrs9_provisions/README.md` line 151)
- Execution status vs model verdict: script execution passed 13 of 13 checks (including the shared self-tests) with 1 warning (`lifetime_pd_backtest_mature_development_cohorts`); hazard counts recomputed a second way by expanding every loan's at-risk months (exact match), `2,000` hash-random paths recomputed in Python within `2.2e-15`. (`residential_mortgages/4_ifrs9_provisions/README.md` line 152)
- Separate model-assessment status: amber: accurate on average, but it misses turning points cohort by cohort. (`residential_mortgages/4_ifrs9_provisions/README.md` line 152)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

Gap: nothing recorded. See findings.

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Execution status vs model verdict: script execution passed 13 of 13 checks (including the shared self-tests) with 1 warning (`lifetime_pd_backtest_mature_development_cohorts`); hazard counts recomputed a second way by expanding every loan's at-risk months (exact match), `2,000` hash-random paths recomputed in Python within `2.2e-15`. Separate model-assessment status: amber: accurate on average, but it misses turning points cohort by cohort. (`residential_mortgages/4_ifrs9_provisions/README.md` line 152)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M4-LTPD-001 | low | Conceptual soundness gap: no alternatives considered recorded for Lifetime PD term structure | model_inventory | M4-LTPD | Record the alternatives considered in the module README and rerun 7.2 |
| F-7.2-M4-LTPD-002 | medium | Model verdict amber: Execution status vs model verdict: script execution passed 13 of 13 checks (including the shared self-tests) with 1 warning (`lifetime_pd_backtest_mature_development_cohorts`); hazard counts recomputed a second way by expanding every loan's at-risk months (exact match), `2,000` hash-random paths recomputed in Python within `2.2e-15`. Separate model-assessment status: amber: accurate on average, but it misses turning points cohort by cohort. | model_inventory | M4-LTPD | Address the stated weakness or record a compensating control and re-assess the verdict |
