# Conceptual soundness: M6-SAT Stress satellite models

Module 6, steps 6.1; owner Stress testing; validator Independent model validation. Written from the tables and `residential_mortgages/6_stress_testing/README.md`; refreshed on every run.

## Purpose

Stress satellite models. Uses: stress. Kind: estimate. Risk tier 2.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/6_stress_testing/README.md`: RBC20, RBC30.

## Method

ARDL on the logit quarterly default rate, Vasicek factor link, LGD-house price link (`residential_mortgages/6_stress_testing/README.md`, steps 6.1)

## Data and population

`stress_quarterly_data`: 104 rows; `stationarity_tests`: 12 rows; `satellite_models`: 8 rows; `satellite_fit`: 96 rows; `vasicek_factors`: 25 rows; `lgd_satellite`: 25 rows.

## Key assumptions

- The balance sheet, income and costs are illustrative and stated in `stress_common.py`. (`residential_mortgages/6_stress_testing/README.md` line 3)

## Limitations

- Quarterly data: book-level rates from `portfolio_rates_quarterly` (occupancy splits have too few defaults on the sample: investor `31` in 25 years) and the economy from `economy_monthly` known-at values averaged to quarters. (`residential_mortgages/6_stress_testing/README.md` line 63)
- out-of-time RMSE (WARN above 50% of the development mean rate); (`residential_mortgages/6_stress_testing/README.md` line 73)
- Data: `104` consecutive quarters (`2000Q1`-`2025Q4`): `8` thin (under 1,000 performing loans), `76` development (to `2020Q4`), `20` test. (`residential_mortgages/6_stress_testing/README.md` line 123)
- Out of time (2021-2025, dynamic): RMSE `0.052%` against a development mean quarterly rate of `0.173%` (30%); within the 50% limit. (`residential_mortgages/6_stress_testing/README.md` line 126)
- The unemployment term has the right sign but is not significant (p `0.97`). (`residential_mortgages/6_stress_testing/README.md` line 127)
- Execution status: 9 of 9 checks passed, 0 warnings. (`residential_mortgages/6_stress_testing/README.md` line 129)
- On the sample, unemployment does not enter the default model; the severe scenario therefore works through house prices, and sample default counts per quarter are small (0-14). (`residential_mortgages/6_stress_testing/README.md` line 129)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Vasicek state inversion (challenger): for each December year, Z from the book default rate over the next 12 months against the development TTC rate (R = `0.15`), and by maximum likelihood across grades against each grade PD. (`residential_mortgages/6_stress_testing/README.md` line 66)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Execution status: 9 of 9 checks passed, 0 warnings. Model verdict: amber. On the sample, unemployment does not enter the default model; the severe scenario therefore works through house prices, and sample default counts per quarter are small (0-14). (`residential_mortgages/6_stress_testing/README.md` line 129)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M6-SAT-001 | medium | Model verdict amber: Execution status: 9 of 9 checks passed, 0 warnings. Model verdict: amber. On the sample, unemployment does not enter the default model; the severe scenario therefore works through house prices, and sample default counts per quarter are small (0-14). | model_inventory | M6-SAT | Address the stated weakness or record a compensating control and re-assess the verdict |
