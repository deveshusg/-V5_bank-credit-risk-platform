# Conceptual soundness: M4-ECL Scenario-weighted ECL

Module 4, steps 4.4; owner IFRS 9 provisioning; validator Independent model validation. Written from the tables and `residential_mortgages/4_ifrs9_provisions/README.md`; refreshed on every run.

## Purpose

Scenario-weighted ECL. Uses: provisions. Kind: calculator. Risk tier 1.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/4_ifrs9_provisions/README.md`: 5.5.11, 5.5.17, 5.5.3, 5.5.5, AppendixA, B5.5.11, B5.5.13, B5.5.40, B5.5.43, B5.5.44.

## Method

Monthly marginal PD x LGD x EAD discounted at the note rate, 50/25/25 weights (`residential_mortgages/4_ifrs9_provisions/README.md`, steps 4.4)

## Data and population

`ecl_by_loan`: 188,076 rows over 48 snapshots; `ecl_summary`: 143 rows over 48 snapshots; `ecl_scenario_summary`: 192 rows over 48 snapshots.

## Key assumptions

- Against Module 3: the latest December's Stage 1 ECL is $347,521 vs Module 3's 12-month ECL proxy $310,046 for the same loans (`+12.1%`, inside the `50%` gate). (`residential_mortgages/4_ifrs9_provisions/README.md` line 169)
- The proxy is one-period PD x LGD x EAD discounted 6 months; 4.4 spreads default over 12 months with amortising EAD, monthly discounting and scenario LGDs. (`residential_mortgages/4_ifrs9_provisions/README.md` line 169)
- All staging inputs are point-in-time without Basel floors or downturn overlays (`5.5.17`), and discounting uses the contractual `note_rate` as the EIR proxy. (`residential_mortgages/4_ifrs9_provisions/README.md` line 103)
- Quantitative (12-month PD proxy, `(verify B5.5.13)`): `pit_pd` at the snapshot (`pd_now`) compared with the loan's origination PD aged to its current months on book (`pd_reference`), triggered when both `pd_now / pd_reference >= 2.0` and `pd_now - pd_reference >= 0.005` (`0.5` percentage points). (`residential_mortgages/4_ifrs9_provisions/README.md` line 107)
- Qualitative: On a forbearance, trial, or repayment plan (`book_snapshots.forbearance_plan <> 'none'`), forbearance or payment deferral within the prior 12 months (`loan_month_features.ever_forbearance_12m`, `payment_deferral_12m`), modification flag (`loan_month_features.ever_modified`, carried once turned on after a restructuring default; a deliberate, more prudent choice than the 12-month window: once a loan is modified it stays Stage 2 for as long as it performs, and on the sample `966` Stage 2 rows whose only reason is qualitative carry this flag), or `1+` month behind now (watch list). (`residential_mortgages/4_ifrs9_provisions/README.md` line 108)
- Unemployment: base flat at the latest known-at rate at the data cut. (`residential_mortgages/4_ifrs9_provisions/README.md` line 115)
- Scenario-weighted ECL (step 4.4, `5.5.3`, `5.5.5`, `5.5.17`): 12-month ECL for Stage 1 and lifetime ECL for Stages 2 and 3, probability-weighted over the three 4.3 scenarios and discounted at the note rate as the effective-interest-rate proxy. (`residential_mortgages/4_ifrs9_provisions/README.md` line 116)
- This is a simplification: a historical allowance would have used the scenarios available at that date. (`residential_mortgages/4_ifrs9_provisions/README.md` line 116)

## Limitations

- Execution status: 17 of 17 checks passed, 0 warnings. (`residential_mortgages/4_ifrs9_provisions/README.md` line 170)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

Gap: nothing recorded. See findings.

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Execution status: 17 of 17 checks passed, 0 warnings. Every staged row has one ECL row, each ECL lies in `[0, EAD]`, Stage 1 = 12-month and Stage 2 = lifetime, and lifetime >= 12-month for every loan. Scenario totals are ordered downside >= base >= upside in all `48` snapshots. All `186,099` performing loans were recomputed month by month in Python (max relative difference `4.6e-12`), and both summaries were recomputed from `ifrs9_stages` and `book_snapshots`. Model verdict: amber. The level is reasonable against Module 3, but the scenario effect runs only through house prices: the unemployment term was dropped from the PIT model, so the unemployment paths do not move the PD. (`residential_mortgages/4_ifrs9_provisions/README.md` line 170)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M4-ECL-001 | low | Conceptual soundness gap: no alternatives considered recorded for Scenario-weighted ECL | model_inventory | M4-ECL | Record the alternatives considered in the module README and rerun 7.2 |
| F-7.2-M4-ECL-002 | medium | Model verdict amber: Execution status: 17 of 17 checks passed, 0 warnings. Every staged row has one ECL row, each ECL lies in `[0, EAD]`, Stage 1 = 12-month and Stage 2 = lifetime, and lifetime >= 12-month for every loan. Scenario totals are ordered downside >= base >= upside in all `48` snapshots. All `186,099` performing loans were recomputed month by month in Python (max relative difference `4.6e-12`), and both summaries were recomputed from `ifrs9_stages` and `book_snapshots`. Model verdict: amber. The level is reasonable against Module 3, but the scenario effect runs only through house prices: the unemployment term was dropped from the PIT model, so the unemployment paths do not move the PD. | model_inventory | M4-ECL | Address the stated weakness or record a compensating control and re-assess the verdict |
