# Conceptual soundness: M5-FLOOR Output floor and approach comparison

Module 5, steps 5.4; owner Regulatory capital; validator Independent model validation. Written from the tables and `residential_mortgages/5_capital/README.md`; refreshed on every run.

## Purpose

Output floor and approach comparison. Uses: capital. Kind: calculator. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/5_capital/README.md`: RBC20.11, RBC90.

## Method

max(A-IRB, 72.5% x standardised) at portfolio level (`residential_mortgages/5_capital/README.md`, steps 5.4)

## Data and population

`rwa_comparison`: 104 rows over 26 snapshots; `output_floor`: 26 rows over 26 snapshots; `rwa_density_by_segment`: 615 rows over 26 snapshots.

## Key assumptions

- Stage 1 and 2 allowances are treated as general provisions and not netted. (`residential_mortgages/5_capital/README.md` line 138)
- Investor loans proxy exposures whose repayment depends materially on the property's cash flows (CRE20.85 (verify)): `30 / 35 / 45 / 60 / 75 / 105%`. (`residential_mortgages/5_capital/README.md` line 140)
- Eligibility (CRE20.71-20.73 (verify)): every loan is treated as meeting the criteria for the real estate tables (finished property, legal enforceability, prudent valuation, underwriting); loans that fail them are out of scope. (`residential_mortgages/5_capital/README.md` line 141)

## Limitations

- Execution status: 5 of 5 checks passed, 0 warnings. (`residential_mortgages/5_capital/README.md` line 183)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- December 2025: standardised $318.8m, F-IRB benchmark $287.2m, A-IRB $290.7m (`91%` of standardised). (`residential_mortgages/5_capital/README.md` line 180)

## Conclusion

Rule-based calculator; conceptual soundness rests on the regulatory text and the hand-worked checks. Stated verdict: Execution status: 5 of 5 checks passed, 0 warnings. Model verdict: not applicable (comparison). (`residential_mortgages/5_capital/README.md` line 183)
