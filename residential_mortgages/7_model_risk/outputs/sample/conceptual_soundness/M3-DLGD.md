# Conceptual soundness: M3-DLGD Downturn and component LGD

Module 3, steps 3.3; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Written from the tables and `residential_mortgages/3_loss_and_exposure/README.md`; refreshed on every run.

## Purpose

Downturn and component LGD. Uses: capital, provisions. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/3_loss_and_exposure/README.md`: CRE32.59, CRE36.83.

## Method

Component LGD with a state peak-to-trough house price fall, 5% floor (`residential_mortgages/3_loss_and_exposure/README.md`, steps 3.3)

## Data and population

`downturn_house_price_fall`: 52 rows; `lgd_components`: 9 rows; `loan_lgd`: 82,774 rows over 26 snapshots.

## Key assumptions

- Cure-model assumption (`P(no cure)`): Performing loans do not have an observed default LTV; (`residential_mortgages/3_loss_and_exposure/README.md` line 137)
- `pit_lgd` evaluates Step 3.1's Stage 1 cure model at current `current_ltv_known` and snapshot era (assuming a default occurring today cures at its current-LTV odds), whereas `downturn_lgd_before_floor` evaluates `P(no cure)` at stressed LTV `current_ltv_known / (1 - downturn_hpi_fall)` with `era_pandemic = 0` so temporary 2020–2021 COVID moratoria relief does not depress Basel downturn LGD. (`residential_mortgages/3_loss_and_exposure/README.md` line 137)
- The IFRS 9 12-month ECL proxy uses unfloored point-in-time PD/LGD/EAD discounted half a year at the contractual note rate (simplification ahead of Module 4 staging and lifetime ECL), compared against regulatory EL per December (`CRE35.8–35.9 (verify)`). (`residential_mortgages/3_loss_and_exposure/README.md` line 95)

## Limitations

- Downturn benchmark checks (`CRE36.83`): Portfolio mean `downturn_lgd_before_floor` (17.90%) exceeds the mature closed `workout_lgd` long-run average (15.91%, PASS), and is below the worst 3 consecutive default years' realised LGD (2007–2009, `n = 158`, 24.21% -> WARN; during 2008–2011 snapshots, `capital_lgd` reached `23.4%–28.2%`, while post-2012 home-price appreciation lowered current LTVs across recent Decembers). (`residential_mortgages/3_loss_and_exposure/README.md` line 141)
- Execution status vs model verdict: Script execution passed 10 of 10 checks with 1 warning (`downturn_lgd_vs_worst_3yr_realised`; (`residential_mortgages/3_loss_and_exposure/README.md` line 142)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Downturn benchmark checks (`CRE36.83`): Portfolio mean `downturn_lgd_before_floor` (17.90%) exceeds the mature closed `workout_lgd` long-run average (15.91%, PASS), and is below the worst 3 consecutive default years' realised LGD (2007–2009, `n = 158`, 24.21% -> WARN; during 2008–2011 snapshots, `capital_lgd` reached `23.4%–28.2%`, while post-2012 home-price appreciation lowered current LTVs across recent Decembers). (`residential_mortgages/3_loss_and_exposure/README.md` line 141)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Execution status vs model verdict: Script execution passed 10 of 10 checks with 1 warning (`downturn_lgd_vs_worst_3yr_realised`; `82,774`-row Python source recompute max diff `1.67e-16`, SQL snapshot recompute max rel diff `6.54e-14`, HPI self-join max rel diff `0.00e+00`). Separate model-assessment status: amber on the portfolio-wide comparison to `2007–2009` because recent low-LTV books pull the all-December average below the `24.21%` crisis peak, while passing the long-run average floor (`17.90% >= 15.91%`). (`residential_mortgages/3_loss_and_exposure/README.md` line 142)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M3-DLGD-001 | medium | Model verdict amber: Execution status vs model verdict: Script execution passed 10 of 10 checks with 1 warning (`downturn_lgd_vs_worst_3yr_realised`; `82,774`-row Python source recompute max diff `1.67e-16`, SQL snapshot recompute max rel diff `6.54e-14`, HPI self-join max rel diff `0.00e+00`). Separate model-assessment status: amber on the portfolio-wide comparison to `2007–2009` because recent low-LTV books pull the all-December average below the `24.21%` crisis peak, while passing the long-run average floor (`17.90% >= 15.91%`). | model_inventory | M3-DLGD | Address the stated weakness or record a compensating control and re-assess the verdict |
