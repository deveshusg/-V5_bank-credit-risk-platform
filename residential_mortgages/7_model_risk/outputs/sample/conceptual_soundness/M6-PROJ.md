# Conceptual soundness: M6-PROJ Five-year stress projection

Module 6, steps 6.2; owner Stress testing; validator Independent model validation. Written from the tables and `residential_mortgages/6_stress_testing/README.md`; refreshed on every run.

## Purpose

Five-year stress projection. Uses: stress. Kind: estimate. Risk tier 2.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/6_stress_testing/README.md`: RBC20, RBC30.

## Method

Grade-level projection of losses, allowance, RWA and CET1 under baseline and severe paths (`residential_mortgages/6_stress_testing/README.md`, steps 6.2)

## Data and population

`stress_scenarios`: 40 rows; `stress_projection`: 40 rows; `stress_reconciliation`: 40 rows.

## Key assumptions

- Baseline: unemployment and fed funds flat at the latest values; house prices grow at the development long-run rate. (`residential_mortgages/6_stress_testing/README.md` line 87)
- EAD: static balance sheet. (`residential_mortgages/6_stress_testing/README.md` line 91)
- A-IRB RWA: per grade, `RWA_0 x K(stressed capital PD, downturn LGD) / K(starting PD, LGD)` with the Module 5 function, plus the defaulted RWA held at its starting value. (`residential_mortgages/6_stress_testing/README.md` line 94)
- CET1: opening CET1 = `12%` of A-IRB RWA (illustrative); each quarter adds PPNR (`0.75%` a year of the performing book: margin 1.25% less costs 0.50%, illustrative), less the impairment charge, less tax at `21%` on positive profit (no tax credit on losses). (`residential_mortgages/6_stress_testing/README.md` line 95)
- Baseline: losses `$3.5m` over five years, peak default rate `0.66%`, CET1 rising to `21%` (no dividends, static balance sheet). (`residential_mortgages/6_stress_testing/README.md` line 141)
- The default path runs through house prices only (unemployment did not enter the sample ARDL), the allowance link is a reduced form of Module 4, and the balance sheet and income are illustrative. (`residential_mortgages/6_stress_testing/README.md` line 142)
- The balance sheet, income and costs are illustrative and stated in `stress_common.py`. (`residential_mortgages/6_stress_testing/README.md` line 3)

## Limitations

- quarter 0 reproduces the Module 5 RWA and Module 4 allowance (within 1%); (`residential_mortgages/6_stress_testing/README.md` line 102)
- Execution status: 8 of 8 checks passed, 0 warnings. (`residential_mortgages/6_stress_testing/README.md` line 142)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- The annual book default rate peaks at 2.46% in quarter 10 (`5.0x` the cut level); the Vasicek challenger peaks at `1.83%`. (`residential_mortgages/6_stress_testing/README.md` line 136)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Execution status: 8 of 8 checks passed, 0 warnings. Model verdict: amber. The default path runs through house prices only (unemployment did not enter the sample ARDL), the allowance link is a reduced form of Module 4, and the balance sheet and income are illustrative. On the sample, the binding constraint is the capital buffer, not the minimum. (`residential_mortgages/6_stress_testing/README.md` line 142)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M6-PROJ-001 | medium | Model verdict amber: Execution status: 8 of 8 checks passed, 0 warnings. Model verdict: amber. The default path runs through house prices only (unemployment did not enter the sample ARDL), the allowance link is a reduced form of Module 4, and the balance sheet and income are illustrative. On the sample, the binding constraint is the capital buffer, not the minimum. | model_inventory | M6-PROJ | Address the stated weakness or record a compensating control and re-assess the verdict |
