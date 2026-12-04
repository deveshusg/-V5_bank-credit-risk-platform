# Conceptual soundness: M5-SA Standardised approach capital calculator

Module 5, steps 5.1; owner Regulatory capital; validator Independent model validation. Written from the tables and `residential_mortgages/5_capital/README.md`; refreshed on every run.

## Purpose

Standardised approach capital calculator. Uses: capital. Kind: calculator. Risk tier 1.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/5_capital/README.md`: CRE20.71-20.73, CRE20.74, CRE20.82, CRE20.83, CRE20.85, CRE20.89, CRE20.89-20.90, CRE31, CRE32.6, CRE32.9-32.12, CRE35, CRE36.87-36.89, RBC20.1, RBC30.

## Method

Whole-loan LTV risk-weight tables, defaulted net of specific provisions (`residential_mortgages/5_capital/README.md`, steps 5.1)

## Data and population

`standardised_rwa`: 83,985 rows over 26 snapshots; `standardised_rwa_summary`: 269 rows over 26 snapshots; `capital_requirement`: 78 rows over 26 snapshots.

## Key assumptions

- Stage 1 and 2 allowances are treated as general provisions and not netted. (`residential_mortgages/5_capital/README.md` line 138)
- Investor loans proxy exposures whose repayment depends materially on the property's cash flows (CRE20.85 (verify)): `30 / 35 / 45 / 60 / 75 / 105%`. (`residential_mortgages/5_capital/README.md` line 140)
- Eligibility (CRE20.71-20.73 (verify)): every loan is treated as meeting the criteria for the real estate tables (finished property, legal enforceability, prudent valuation, underwriting); loans that fail them are out of scope. (`residential_mortgages/5_capital/README.md` line 141)

## Limitations

- Execution status: 9 of 9 checks passed, 0 warnings. (`residential_mortgages/5_capital/README.md` line 157)
- LTV band shares match Module 1 within `2.2e-16`. (`residential_mortgages/5_capital/README.md` line 157)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

Gap: nothing recorded. See findings.

## Conclusion

Rule-based calculator; conceptual soundness rests on the regulatory text and the hand-worked checks. Stated verdict: Execution status: 9 of 9 checks passed, 0 warnings. All `83,985` risk weights recomputed in Python with no difference; LTV band shares match Module 1 within `2.2e-16`. Model verdict: not applicable (rule-based). The standardised table values and paragraphs are marked (verify) until checked against the Basel text. (`residential_mortgages/5_capital/README.md` line 157)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M5-SA-001 | low | Conceptual soundness gap: no alternatives considered recorded for Standardised approach capital calculator | model_inventory | M5-SA | Record the alternatives considered in the module README and rerun 7.2 |
