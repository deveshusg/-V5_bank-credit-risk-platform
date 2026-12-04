# Conceptual soundness: M4-FWD Forward-looking scenarios, LGD and EAD

Module 4, steps 4.3; owner IFRS 9 provisioning; validator Independent model validation. Written from the tables and `residential_mortgages/4_ifrs9_provisions/README.md`; refreshed on every run.

## Purpose

Forward-looking scenarios, LGD and EAD. Uses: provisions. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/4_ifrs9_provisions/README.md`: 5.5.11, 5.5.17, 5.5.3, 5.5.5, AppendixA, B5.5.11, B5.5.13, B5.5.40, B5.5.43, B5.5.44.

## Method

Three weighted national scenarios; point-in-time component LGD and annuity EAD inputs (`residential_mortgages/4_ifrs9_provisions/README.md`, steps 4.3)

## Data and population

`ecl_scenarios`: 1,083 rows; `forward_lgd_inputs`: 188,076 rows over 48 snapshots; `forward_ead_inputs`: 188,076 rows over 48 snapshots.

## Key assumptions

- All staging inputs are point-in-time without Basel floors or downturn overlays (`5.5.17`), and discounting uses the contractual `note_rate` as the EIR proxy. (`residential_mortgages/4_ifrs9_provisions/README.md` line 103)
- Quantitative (12-month PD proxy, `(verify B5.5.13)`): `pit_pd` at the snapshot (`pd_now`) compared with the loan's origination PD aged to its current months on book (`pd_reference`), triggered when both `pd_now / pd_reference >= 2.0` and `pd_now - pd_reference >= 0.005` (`0.5` percentage points). (`residential_mortgages/4_ifrs9_provisions/README.md` line 107)
- Qualitative: On a forbearance, trial, or repayment plan (`book_snapshots.forbearance_plan <> 'none'`), forbearance or payment deferral within the prior 12 months (`loan_month_features.ever_forbearance_12m`, `payment_deferral_12m`), modification flag (`loan_month_features.ever_modified`, carried once turned on after a restructuring default; a deliberate, more prudent choice than the 12-month window: once a loan is modified it stays Stage 2 for as long as it performs, and on the sample `966` Stage 2 rows whose only reason is qualitative carry this flag), or `1+` month behind now (watch list). (`residential_mortgages/4_ifrs9_provisions/README.md` line 108)
- Unemployment: base flat at the latest known-at rate at the data cut. (`residential_mortgages/4_ifrs9_provisions/README.md` line 115)
- Scenario-weighted ECL (step 4.4, `5.5.3`, `5.5.5`, `5.5.17`): 12-month ECL for Stage 1 and lifetime ECL for Stages 2 and 3, probability-weighted over the three 4.3 scenarios and discounted at the note rate as the effective-interest-rate proxy. (`residential_mortgages/4_ifrs9_provisions/README.md` line 116)
- This is a simplification: a historical allowance would have used the scenarios available at that date. (`residential_mortgages/4_ifrs9_provisions/README.md` line 116)
- Stage 1 exposures receive 12-month ECL (`5.5.5`) and Stage 2 and Stage 3 exposures receive lifetime ECL (`5.5.3`), discounted at the contractual note rate as the effective interest rate (EIR) proxy without Basel regulatory PD/LGD floors or downturn adjustments (`5.5.17`). (`residential_mortgages/4_ifrs9_provisions/README.md` line 3)

## Limitations

- Execution status: 15 of 15 checks passed, 0 warnings. (`residential_mortgages/4_ifrs9_provisions/README.md` line 160)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Model verdict: not assessed separately here; the scenario ECL and its sensitivity are judged in 4.4. (`residential_mortgages/4_ifrs9_provisions/README.md` line 160)

## Conclusion

Gap: nothing recorded. See findings.

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M4-FWD-001 | medium | Conceptual soundness gap: no conclusion recorded for Forward-looking scenarios, LGD and EAD | model_inventory | M4-FWD | Record the conclusion in the module README and rerun 7.2 |
