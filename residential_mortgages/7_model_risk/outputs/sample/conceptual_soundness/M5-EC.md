# Conceptual soundness: M5-EC Economic capital and RAROC

Module 5, steps 5.5; owner Regulatory capital; validator Independent model validation. Written from the tables and `residential_mortgages/5_capital/README.md`; refreshed on every run.

## Purpose

Economic capital and RAROC. Uses: economic capital, pricing. Kind: estimate. Risk tier 2.

## Regulatory basis

Paragraphs cited in the module regulation section of `residential_mortgages/5_capital/README.md`: CRE20.71-20.73, CRE20.74, CRE20.82, CRE20.83, CRE20.85, CRE20.89, CRE20.89-20.90, CRE31, CRE32.6, CRE32.9-32.12, CRE35, CRE36.87-36.89, RBC20.1, RBC30.

## Method

One-factor Gaussian copula simulation, Euler allocation (`residential_mortgages/5_capital/README.md`, steps 5.5)

## Data and population

`economic_capital`: 52 rows over 26 snapshots; `loss_distribution`: 16 rows over 1 snapshots; `raroc_by_segment`: 6 rows.

## Key assumptions

- the hurdle is `10%`; all of these are illustrative constants. (`residential_mortgages/5_capital/README.md` line 119)
- Stage 1 and 2 allowances are treated as general provisions and not netted. (`residential_mortgages/5_capital/README.md` line 138)
- Investor loans proxy exposures whose repayment depends materially on the property's cash flows (CRE20.85 (verify)): `30 / 35 / 45 / 60 / 75 / 105%`. (`residential_mortgages/5_capital/README.md` line 140)
- Eligibility (CRE20.71-20.73 (verify)): every loan is treated as meeting the criteria for the real estate tables (finished property, legal enforceability, prudent valuation, underwriting); loans that fail them are out of scope. (`residential_mortgages/5_capital/README.md` line 141)

## Limitations

- the simulated 99.9% loss with idiosyncratic risk off against the Vasicek closed form, within +-3 standard errors of the simulated factor quantile; (`residential_mortgages/5_capital/README.md` line 125)
- simulated mean loss against sum PD x LGD x EAD within `0.5%` in every run; (`residential_mortgages/5_capital/README.md` line 126)
- Execution status: 8 of 8 checks passed, 0 warnings. (`residential_mortgages/5_capital/README.md` line 191)
- The simulated 99.9% loss without idiosyncratic risk (`$11.20m`) sits within the +-3 standard-error band around the closed form (`$11.18m`), and simulated EL is within `0.22%` of sum PD x LGD x EAD in all `52` runs. (`residential_mortgages/5_capital/README.md` line 191)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- The base correlation is Module 1's implied asset correlation net of sampling noise, with `0.15` as a sensitivity. (`residential_mortgages/5_capital/README.md` line 115)

## Conclusion

Not fit for purpose until the findings are remediated. Stated verdict: Execution status: 8 of 8 checks passed, 0 warnings. The simulated 99.9% loss without idiosyncratic risk (`$11.20m`) sits within the +-3 standard-error band around the closed form (`$11.18m`), and simulated EL is within `0.22%` of sum PD x LGD x EAD in all `52` runs. Model verdict: amber for EC (correlation from 25 annual default rates, wide uncertainty) and red for RAROC as a pricing signal until a term funding curve is available. (`residential_mortgages/5_capital/README.md` line 191)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M5-EC-001 | high | Model verdict red: Execution status: 8 of 8 checks passed, 0 warnings. The simulated 99.9% loss without idiosyncratic risk (`$11.20m`) sits within the +-3 standard-error band around the closed form (`$11.18m`), and simulated EL is within `0.22%` of sum PD x LGD x EAD in all `52` runs. Model verdict: amber for EC (correlation from 25 annual default rates, wide uncertainty) and red for RAROC as a pricing signal until a term funding curve is available. | model_inventory | M5-EC | Address the stated weakness or record a compensating control and re-assess the verdict |
