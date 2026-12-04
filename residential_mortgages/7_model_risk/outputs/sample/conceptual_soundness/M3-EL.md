# Conceptual soundness: M3-EL Regulatory expected loss and EL-ECL bridge

Module 3, steps 3.4; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Written from the tables and `residential_mortgages/3_loss_and_exposure/README.md`; refreshed on every run.

## Purpose

Regulatory expected loss and EL-ECL bridge. Uses: capital. Kind: calculator. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/3_loss_and_exposure/README.md`: CRE32.59, CRE35, CRE35.8–35.9, CRE36.83.

## Method

PD x LGD x EAD per loan, ordered bridge to the IFRS 9 12-month proxy (`residential_mortgages/3_loss_and_exposure/README.md`, steps 3.4)

## Data and population

`expected_loss`: 83,985 rows over 26 snapshots; `el_ecl_bridge`: 156 rows over 26 snapshots; `el_summary`: 440 rows over 26 snapshots.

## Key assumptions

- Computes Basel regulatory expected loss (`capital_pd * capital_lgd * capital_ead`) across every performing December loan (`pd_final` × `loan_lgd` × `loan_ead`) and defaulted grade `D` loans (`PD = 1.0`, best-estimate `pit_lgd`, drawn balance EAD per `CRE35 (verify)`), computes an IFRS 9 12-month ECL proxy (`pit_pd * pit_lgd * ifrs9_ead` discounted 6 months at `note_rate / 1200`; staging and lifetime ECL are deferred to Module 4), decomposes the December difference `EL -> ECL` in the fixed order `PD -> LGD -> EAD -> Discounting` (`el_ecl_bridge`), compares ECL proxy minus EL as provision excess or shortfall (`CRE35.8–35.9 (verify)`), aggregates grade and portfolio summaries (`el_summary`), validates 9 independent SQL, Python, key-parity, and additivity checks inside one transaction, logs to `run_log`, and exports CSVs and `el_ecl_bridge.png`. (`residential_mortgages/3_loss_and_exposure/README.md` line 83)
- Regulatory reference: Basel Framework `CRE35` / `CRE35.8–35.9 (verify)` (expected loss vs eligible provisions shortfall/excess, and best-estimate LGD with `PD = 1.0` for defaulted grade `D` loans), `CRE36.83` (downturn LGD), `CRE32.59` (5% LGD floor), and IFRS 9 12-month ECL proxy using unfloored point-in-time inputs discounted half a year at `note_rate / 1200` (staging and lifetime ECL are Module 4). (`residential_mortgages/3_loss_and_exposure/README.md` line 147)
- Cumulative 26-December totals: `capital_ead` = $15,247,851,123, `ifrs9_ead` = $15,247,851,123, `regulatory_el` = $83,218,486 (`$53,542,566` performing + `$29,675,920` grade `D`), `ifrs9_ecl_proxy` = $44,614,228 (`$15,700,606` performing + `$28,913,622` grade `D`), cumulative `ECL - EL` = -$38,604,259 (shortfall). (`residential_mortgages/3_loss_and_exposure/README.md` line 149)
- `ifrs9_ecl_proxy` = $1,413,249 (`0.1345%` of `$1,050,788,623` `ifrs9_ead`; (`residential_mortgages/3_loss_and_exposure/README.md` line 152)
- Sum of steps = -$2,487,588, reconciling `regulatory_el` (`$3,900,836`) to `ifrs9_ecl_proxy` (`$1,413,249`) with residual `<= 1.58e-08` across all 26 Decembers. (`residential_mortgages/3_loss_and_exposure/README.md` line 158)
- EL vs provisions (`CRE35.8–35.9 (verify)`): `ECL proxy - EL` is negative (shortfall) in every December (`-$2,487,588` or `-63.8%` in `2025-12-01`; narrowest in `2008-12` at `-$534,628` when PIT PD/LGD surged during the housing crash). (`residential_mortgages/3_loss_and_exposure/README.md` line 159)
- The shortfall arises because Basel regulatory EL applies through-the-cycle grade PD with Margin of Conservatism, downturn HPI-stressed LGD with the 5% mortgage floor, and no discounting, whereas the IFRS 9 proxy uses lower point-in-time post-appreciation PD/LGD without regulatory floors plus 6-month discounting (and excludes Stage 2/3 lifetime ECL, which Module 4 adds). (`residential_mortgages/3_loss_and_exposure/README.md` line 159)
- The IFRS 9 12-month ECL proxy uses unfloored point-in-time PD/LGD/EAD discounted half a year at the contractual note rate (simplification ahead of Module 4 staging and lifetime ECL), compared against regulatory EL per December (`CRE35.8–35.9 (verify)`). (`residential_mortgages/3_loss_and_exposure/README.md` line 95)

## Limitations

- Execution status vs model verdict: Script execution passed 9 of 9 checks with 0 warnings (`expected_loss_sql_recompute` max rel diff `3.40e-15`, `expected_loss_python_recompute` over all `83,985` rows max abs diff `1.46e-11`, `el_summary_grade_totals_match_portfolio` max rel diff `1.63e-14`). (`residential_mortgages/3_loss_and_exposure/README.md` line 160)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

Gap: nothing recorded. See findings.

## Conclusion

Fit for purpose. Stated verdict: Execution status vs model verdict: Script execution passed 9 of 9 checks with 0 warnings (`expected_loss_sql_recompute` max rel diff `3.40e-15`, `expected_loss_python_recompute` over all `83,985` rows max abs diff `1.46e-11`, `el_summary_grade_totals_match_portfolio` max rel diff `1.63e-14`). No new statistical model is fitted in Step 3.4; reconciliation status is green with Module 4 lifetime staging noted as the structural driver of the `ECL - EL` gap. (`residential_mortgages/3_loss_and_exposure/README.md` line 160)

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M3-EL-001 | low | Conceptual soundness gap: no alternatives considered recorded for Regulatory expected loss and EL-ECL bridge | model_inventory | M3-EL | Record the alternatives considered in the module README and rerun 7.2 |
