# Conceptual soundness: M6-REV Reverse stress test

Module 6, steps 6.3; owner Stress testing; validator Independent model validation. Written from the tables and `residential_mortgages/6_stress_testing/README.md`; refreshed on every run.

## Purpose

Reverse stress test. Uses: stress. Kind: estimate. Risk tier 2.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/6_stress_testing/README.md`: RBC20, RBC30.

## Method

Bisection on a shock multiplier to the 4.5% CET1 minimum, Mahalanobis plausibility (`residential_mortgages/6_stress_testing/README.md`, steps 6.3)

## Data and population

`reverse_stress_search`: 62 rows; `reverse_stress_result`: 2 rows.

## Key assumptions

- The balance sheet, income and costs are illustrative and stated in `stress_common.py`. (`residential_mortgages/6_stress_testing/README.md` line 3)

## Limitations

- It searches for the most plausible scenario that takes the CET1 ratio below `4.5%` within 20 quarters, rerunning the 6.2 engine from the same starting point. (`residential_mortgages/6_stress_testing/README.md` line 112)
- Inside the first step that breaks, bisection finds the smallest k to within `0.001`, with the minimum CET1 within `0.01` points of 4.5%. (`residential_mortgages/6_stress_testing/README.md` line 112)
- If even k = 3 does not break, this is reported as a WARN, not a failure. 6 checks: the shared self-tests; minimum CET1 non-increasing in k on the grid; each solution within tolerance; k = 1 equal to the 6.2 severe run quarter by quarter. (`residential_mortgages/6_stress_testing/README.md` line 112)
- Both families break at the same k because unemployment does not enter the sample default model; only the house price shock moves CET1. (`residential_mortgages/6_stress_testing/README.md` line 148)
- The breaking scenario is a house price fall about a fifth deeper than 2007-2011, beyond anything in the data but not extreme. (`residential_mortgages/6_stress_testing/README.md` line 148)
- Execution status: 7 of 7 checks passed, 0 warnings. k = 1 reproduces the 6.2 severe CET1 path exactly. (`residential_mortgages/6_stress_testing/README.md` line 150)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Most plausible: house prices alone (distance 3.32, with unemployment on the 6.2 path peaking at `9.9%`) rather than the joint scaling (distance `3.60`, unemployment peaking at `11.0%`). (`residential_mortgages/6_stress_testing/README.md` line 148)
- Model verdict: inherits 6.2 (amber); the sensitivity to unemployment will only show on the full data if unemployment enters the ARDL there. (`residential_mortgages/6_stress_testing/README.md` line 150)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Execution status: 7 of 7 checks passed, 0 warnings. k = 1 reproduces the 6.2 severe CET1 path exactly. Model verdict: inherits 6.2 (amber); the sensitivity to unemployment will only show on the full data if unemployment enters the ARDL there. (`residential_mortgages/6_stress_testing/README.md` line 150)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M6-REV-001 | medium | Model verdict amber: Execution status: 7 of 7 checks passed, 0 warnings. k = 1 reproduces the 6.2 severe CET1 path exactly. Model verdict: inherits 6.2 (amber); the sensitivity to unemployment will only show on the full data if unemployment enters the ARDL there. | model_inventory | M6-REV | Address the stated weakness or record a compensating control and re-assess the verdict |
