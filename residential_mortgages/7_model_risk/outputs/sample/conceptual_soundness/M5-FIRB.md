# Conceptual soundness: M5-FIRB Foundation IRB benchmark

Module 5, steps 5.2; owner Regulatory capital; validator Independent model validation. Written from the tables and `residential_mortgages/5_capital/README.md`; refreshed on every run.

## Purpose

Foundation IRB benchmark. Uses: capital. Kind: benchmark. Risk tier 2.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/5_capital/README.md`: CRE30, CRE32.

## Method

Retail mortgage formula with the supervisory LGD for residential collateral (`residential_mortgages/5_capital/README.md`, steps 5.2)

## Data and population

`firb_rwa`: 83,985 rows over 26 snapshots; `firb_rwa_summary`: 414 rows over 26 snapshots.

## Key assumptions

- Stage 1 and 2 allowances are treated as general provisions and not netted. (`residential_mortgages/5_capital/README.md` line 138)
- Investor loans proxy exposures whose repayment depends materially on the property's cash flows (CRE20.85 (verify)): `30 / 35 / 45 / 60 / 75 / 105%`. (`residential_mortgages/5_capital/README.md` line 140)
- Eligibility (CRE20.71-20.73 (verify)): every loan is treated as meeting the criteria for the real estate tables (finished property, legal enforceability, prudent valuation, underwriting); loans that fail them are out of scope. (`residential_mortgages/5_capital/README.md` line 141)

## Limitations

- Execution status: 9 of 9 checks passed, 0 warnings; all `83,985` K values recomputed with scipy with no difference above `1e-9` relative. (`residential_mortgages/5_capital/README.md` line 166)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Foundation IRB is built here only as a benchmark, by user decision of 2026-12-02. (`residential_mortgages/5_capital/README.md` line 78)
- The corporate formula (PD-dependent correlation, maturity `2.5` years) is shown only as a sensitivity in `firb_corporate_formula_sensitivity.csv`. 9 checks: the shared self-tests, one performing and one defaulted loan worked by hand, keys both ways with the December book and `pd_final`, PD floor and LGD bounds, every K, LGD* and RWA recomputed with scipy (hash-random 100,000 on the full data), summary and capital recomputed. (`residential_mortgages/5_capital/README.md` line 78)
- Corporate formula sensitivity: the corporate formula with maturity `2.5` years gives `1.56x` the RWA of the retail mortgage function at December 2025, mostly from the maturity adjustment and the higher correlation at low PDs. (`residential_mortgages/5_capital/README.md` line 165)
- Model verdict: benchmark only; not a permitted approach for retail. (`residential_mortgages/5_capital/README.md` line 166)

## Conclusion

Benchmark only; not used for a regulatory figure. Stated verdict: Execution status: 9 of 9 checks passed, 0 warnings; all `83,985` K values recomputed with scipy with no difference above `1e-9` relative. Model verdict: benchmark only; not a permitted approach for retail. (`residential_mortgages/5_capital/README.md` line 166)
