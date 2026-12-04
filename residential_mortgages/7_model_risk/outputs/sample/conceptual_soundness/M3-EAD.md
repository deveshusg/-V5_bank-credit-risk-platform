# Conceptual soundness: M3-EAD Exposure at default

Module 3, steps 3.2; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Written from the tables and `residential_mortgages/3_loss_and_exposure/README.md`; refreshed on every run.

## Purpose

Exposure at default. Uses: capital, provisions. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/3_loss_and_exposure/README.md`: CRE36.76.

## Method

Balance plus unpaid-interest uplift factors by arrears segment (`residential_mortgages/3_loss_and_exposure/README.md`, steps 3.2)

## Data and population

`ead_factors`: 3 rows; `loan_ead`: 186,099 rows over 48 snapshots.

## Key assumptions

- The IFRS 9 12-month ECL proxy uses unfloored point-in-time PD/LGD/EAD discounted half a year at the contractual note rate (simplification ahead of Module 4 staging and lifetime ECL), compared against regulatory EL per December (`CRE35.8–35.9 (verify)`). (`residential_mortgages/3_loss_and_exposure/README.md` line 95)

## Limitations

- Estimates the EAD ratio `(balance_at_default + unpaid_interest) / balance_12m_before` on development `train` episodes from `model_sample_ead` joined to `workout_lgd` and 12-month-prior arrears in `loan_months_clean`, models a constant uplift per segment (`0`, `1`, `2+` months behind) with 400-draw loan-clustered bootstrap 95% intervals, scores `capital_ead = balance * max(1, mean_ratio)` (never below drawn balance) and unfloored `ifrs9_ead = balance * mean_ratio` across all performing `book_snapshots` rows in SQL, runs 14 independent checks and mature segment back-tests (`WARN` outside 2%) inside one transaction, logs to `run_log`, and exports CSVs and `ead_ratio_distribution.png`. (`residential_mortgages/3_loss_and_exposure/README.md` line 65)
- Segment `0` `1.0240` vs `1.0321` (`-0.79%`), Segment `1` `1.0122` vs `1.0121` (`+0.01%`), Segment `2+` `1.0389` vs `1.0326` (`+0.61%`) — all PASS within 2%. (`residential_mortgages/3_loss_and_exposure/README.md` line 127)
- Segment `0` `1.0240` vs `1.0152` (`+0.87%`), Segment `1` `1.0122` vs `1.0186` (`-0.62%`), Segment `2+` `1.0389` vs `1.0335` (`+0.53%`) — all PASS within 2%. (`residential_mortgages/3_loss_and_exposure/README.md` line 128)
- Execution status vs model verdict: Script execution passed 14 of 14 checks with 0 warnings (`ead_factors` recomputed independently from Module 1 raw tables within `4.34e-16` max rel diff; (`residential_mortgages/3_loss_and_exposure/README.md` line 129)
- `loan_ead` recomputed within `0.00e+00` in Python and `8.51e-15` in SQL). (`residential_mortgages/3_loss_and_exposure/README.md` line 129)
- Separate model-assessment status: green across all three segments in both mature test and mature out-of-time back-tests (all within `±1%`, inside the `±2%` gate). (`residential_mortgages/3_loss_and_exposure/README.md` line 129)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

Gap: nothing recorded. See findings.

## Conclusion

Fit for purpose. Stated verdict: Execution status vs model verdict: Script execution passed 14 of 14 checks with 0 warnings (`ead_factors` recomputed independently from Module 1 raw tables within `4.34e-16` max rel diff; `loan_ead` recomputed within `0.00e+00` in Python and `8.51e-15` in SQL). Separate model-assessment status: green across all three segments in both mature test and mature out-of-time back-tests (all within `±1%`, inside the `±2%` gate). (`residential_mortgages/3_loss_and_exposure/README.md` line 129)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M3-EAD-001 | low | Conceptual soundness gap: no alternatives considered recorded for Exposure at default | model_inventory | M3-EAD | Record the alternatives considered in the module README and rerun 7.2 |
