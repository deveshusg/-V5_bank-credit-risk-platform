# Conceptual soundness: M5-AIRB Advanced IRB capital calculator

Module 5, steps 5.3; owner Regulatory capital; validator Independent model validation. Written from the tables and `residential_mortgages/5_capital/README.md`; refreshed on every run.

## Purpose

Advanced IRB capital calculator. Uses: capital. Kind: calculator. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/5_capital/README.md`: CRE31, CRE31.14, CRE32.58, CRE32.59, CRE35, CRE36.87-36.89.

## Method

Retail mortgage K with own PD, downturn LGD and EAD; EL against provisions (`residential_mortgages/5_capital/README.md`, steps 5.3)

## Data and population

`airb_rwa`: 83,985 rows over 26 snapshots; `airb_rwa_summary`: 414 rows over 26 snapshots; `el_provision_comparison`: 26 rows over 26 snapshots.

## Key assumptions

- The in-default LGD for defaulted loans is a proxy, stated above. (`residential_mortgages/5_capital/README.md` line 175)
- Stage 1 and 2 allowances are treated as general provisions and not netted. (`residential_mortgages/5_capital/README.md` line 138)
- Investor loans proxy exposures whose repayment depends materially on the property's cash flows (CRE20.85 (verify)): `30 / 35 / 45 / 60 / 75 / 105%`. (`residential_mortgages/5_capital/README.md` line 140)
- Eligibility (CRE20.71-20.73 (verify)): every loan is treated as meeting the criteria for the real estate tables (finished property, legal enforceability, prudent valuation, underwriting); loans that fail them are out of scope. (`residential_mortgages/5_capital/README.md` line 141)

## Limitations

- Grades 11-15 are thin (`13-49` loans each). 7 of 15 grades (1-6 and 11), holding `72%` of performing EAD, sit below the standardised average. (`residential_mortgages/5_capital/README.md` line 172)
- Execution status: 12 of 12 checks passed, 0 warnings. (`residential_mortgages/5_capital/README.md` line 175)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- EL is then compared with the Module 4 IFRS 9 allowance as eligible provisions (CRE35 (verify)). 12 checks: (`residential_mortgages/5_capital/README.md` line 87)

## Conclusion

Gap: nothing recorded. See findings.

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M5-AIRB-001 | medium | Conceptual soundness gap: no conclusion recorded for Advanced IRB capital calculator | model_inventory | M5-AIRB | Record the conclusion in the module README and rerun 7.2 |
