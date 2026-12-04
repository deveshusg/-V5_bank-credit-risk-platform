# Conceptual soundness: M3-LGD Workout LGD

Module 3, steps 3.1; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Written from the tables and `residential_mortgages/3_loss_and_exposure/README.md`; refreshed on every run.

## Purpose

Workout LGD. Uses: capital, provisions. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/3_loss_and_exposure/README.md`: CRE36.76.

## Method

Two-stage workout LGD: cure logit and severity given no cure on discounted cash flows (`residential_mortgages/3_loss_and_exposure/README.md`, steps 3.1)

## Data and population

`workout_lgd`: 672 rows; `lgd_model_terms`: 18 rows; `lgd_predictions`: 672 rows.

## Key assumptions

- The IFRS 9 12-month ECL proxy uses unfloored point-in-time PD/LGD/EAD discounted half a year at the contractual note rate (simplification ahead of Module 4 staging and lifetime ECL), compared against regulatory EL per December (`CRE35.8–35.9 (verify)`). (`residential_mortgages/3_loss_and_exposure/README.md` line 95)

## Limitations

- Credit exits (230 episodes): `1 - PV(total_proceeds - total_costs) / EAD`, discounted from `default_month` to disposition/exit month over whole months at the contractual `note_rate` (`note_rate / 1200` monthly); 5 credit exits with `proceeds_missing = TRUE` (`net_sales_proceeds` blank) are kept in `workout_lgd` and excluded from model fitting (WARN). (`residential_mortgages/3_loss_and_exposure/README.md` line 104)
- Stage 2 (`Severity | no cure` Binomial GLM, 156 train credit exits): `ltv_ratio` dropped for wrong sign on the 156-row sample (`-0.5677`, `p = 0.217`), and `hpi_chg_12m` (`-1.5814`, `p = 0.141`), `occ_I` (`p = 0.395`), and `occ_S` (`p = 0.082`) dropped for `p > 0.05`, leaving intercept-only (`-0.2597`, `SE = 0.0936`, implied mean exit severity `43.54%`) (WARN on sample; full DB requires `>= 2` Stage 2 drivers). (`residential_mortgages/3_loss_and_exposure/README.md` line 110)
- `out_of_time_mature` (`19` episodes / `19` loans): predicted 11.57% vs realised 2.36% (`diff = +9.21pp` `[+6.12pp, +11.81pp]`, `+390.2%` rel -> WARN), Spearman = 0.2336 `[-0.1730, 0.6347]`, cure AUC = 0.7353 `[0.3125, 1.0000]` (PASS). (`residential_mortgages/3_loss_and_exposure/README.md` line 113)
- Execution status vs model verdict: Script execution passed 13 of 13 checks with 3 warnings (`missing_proceeds_excluded_from_fit`, `stage2_minimum_drivers` on small sample, `backtest_calibration_out_of_time_mature`). (`residential_mortgages/3_loss_and_exposure/README.md` line 114)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Portfolio averages across `model_sample_lgd` (672 closed episodes): mean realised LGD (clipped `[0, 1]`) = 14.87% (16.51% under `+5pp` discount-rate sensitivity, `+1.64pp` delta); 2 gain episodes (`realised_lgd_unclipped < 0`). (`residential_mortgages/3_loss_and_exposure/README.md` line 106)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Execution status vs model verdict: Script execution passed 13 of 13 checks with 3 warnings (`missing_proceeds_excluded_from_fit`, `stage2_minimum_drivers` on small sample, `backtest_calibration_out_of_time_mature`). Separate model-assessment status: `stage1` cure discrimination is green (`AUC = 0.769` test / `0.735` mature OOT), while `stage2` severity heterogeneity and OOT calibration are amber on the 17k-loan sample pending full-database fitting. (`residential_mortgages/3_loss_and_exposure/README.md` line 114)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M3-LGD-001 | medium | Model verdict amber: Execution status vs model verdict: Script execution passed 13 of 13 checks with 3 warnings (`missing_proceeds_excluded_from_fit`, `stage2_minimum_drivers` on small sample, `backtest_calibration_out_of_time_mature`). Separate model-assessment status: `stage1` cure discrimination is green (`AUC = 0.769` test / `0.735` mature OOT), while `stage2` severity heterogeneity and OOT calibration are amber on the 17k-loan sample pending full-database fitting. | model_inventory | M3-LGD | Address the stated weakness or record a compensating control and re-assess the verdict |
