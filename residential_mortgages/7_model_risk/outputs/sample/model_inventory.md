# Model inventory (sample database)

Tier 1: an estimate or calculator used directly for regulatory capital or IFRS 9 provisions; Tier 2: any other estimate, calculator or benchmark (stress, economic capital, pricing, challengers); Tier 3: descriptive or reporting only.

| model_id | name | steps | uses | kind | risk_tier | owner_role | last_run_ist | sample_run_status | full_run_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2-APP | Application scorecard | 2.1 | capital, provisions | estimate | 1 | Credit risk modelling (PD) | 2026-12-03 20:16:47.550722 | passed | not run |
| M2-BEH | Behavioural scorecard | 2.2 | capital, provisions | estimate | 1 | Credit risk modelling (PD) | 2026-12-03 20:20:38.157143 | passed | not run |
| M2-PIT | Point-in-time PD | 2.3 | provisions, stress | estimate | 1 | Credit risk modelling (PD) | 2026-12-03 20:33:50.164897 | passed | not run |
| M2-TTC | Through-the-cycle PD and master rating scale | 2.4, 2.5, 2.6, 2.7 | capital | estimate | 1 | Credit risk modelling (PD) | 2026-12-03 21:37:14.676294 | passed | not run |
| M3-LGD | Workout LGD | 3.1 | capital, provisions | estimate | 1 | Credit risk modelling (LGD / EAD) | 2026-12-03 22:11:58.899012 | passed | not run |
| M3-EAD | Exposure at default | 3.2 | capital, provisions | estimate | 1 | Credit risk modelling (LGD / EAD) | 2026-12-03 22:26:12.901345 | passed | not run |
| M3-DLGD | Downturn and component LGD | 3.3 | capital, provisions | estimate | 1 | Credit risk modelling (LGD / EAD) | 2026-12-04 12:52:31.090561 | passed | not run |
| M3-EL | Regulatory expected loss and EL-ECL bridge | 3.4 | capital | calculator | 1 | Credit risk modelling (LGD / EAD) | 2026-12-04 12:58:12.971304 | passed | not run |
| M4-STAGE | IFRS 9 staging | 4.1 | provisions | estimate | 1 | IFRS 9 provisioning | 2026-12-04 21:12:14.107691 | passed | not run |
| M4-LTPD | Lifetime PD term structure | 4.2 | provisions | estimate | 1 | IFRS 9 provisioning | 2026-12-04 21:17:16.746819 | passed | not run |
| M4-FWD | Forward-looking scenarios, LGD and EAD | 4.3 | provisions | estimate | 1 | IFRS 9 provisioning | 2026-12-04 21:13:07.359059 | passed | not run |
| M4-ECL | Scenario-weighted ECL | 4.4 | provisions | calculator | 1 | IFRS 9 provisioning | 2026-12-04 21:19:01.220905 | passed | not run |
| M4-WF | Allowance movement waterfall | 4.5 | provisions | descriptive | 3 | IFRS 9 provisioning | 2026-12-04 21:19:05.828390 | passed | not run |
| M5-SA | Standardised approach capital calculator | 5.1 | capital | calculator | 1 | Regulatory capital | 2026-12-04 21:36:22.491684 | passed | not run |
| M5-FIRB | Foundation IRB benchmark | 5.2 | capital | benchmark | 2 | Regulatory capital | 2026-12-04 21:36:46.007225 | passed | not run |
| M5-AIRB | Advanced IRB capital calculator | 5.3 | capital | calculator | 1 | Regulatory capital | 2026-12-04 21:37:14.318668 | passed | not run |
| M5-FLOOR | Output floor and approach comparison | 5.4 | capital | calculator | 1 | Regulatory capital | 2026-12-04 21:37:16.395452 | passed | not run |
| M5-EC | Economic capital and RAROC | 5.5 | economic capital, pricing | estimate | 2 | Regulatory capital | 2026-12-04 21:37:39.258963 | passed | not run |
| M6-SAT | Stress satellite models | 6.1 | stress | estimate | 2 | Stress testing | 2026-12-04 21:48:06.136994 | passed | not run |
| M6-PROJ | Five-year stress projection | 6.2 | stress | estimate | 2 | Stress testing | 2026-12-04 21:48:08.271859 | passed | not run |
| M6-REV | Reverse stress test | 6.3 | stress | estimate | 2 | Stress testing | 2026-12-04 21:48:17.317756 | passed | not run |

## Dependencies

| from_model | to_model | via_table |
| --- | --- | --- |
| M2-APP | M2-BEH | application_scores |
| M2-BEH | M2-PIT | behavioural_scores |
| M2-BEH | M2-TTC | behavioural_scores |
| M2-PIT | M2-TTC | pit_pd |
| M2-PIT | M4-ECL | pit_pd_model |
| M2-PIT | M4-LTPD | pit_pd |
| M2-PIT | M4-STAGE | pit_pd |
| M2-TTC | M3-EL | pd_final |
| M2-TTC | M5-AIRB | master_rating_scale |
| M2-TTC | M5-AIRB | pd_final |
| M2-TTC | M5-FIRB | master_rating_scale |
| M2-TTC | M5-FIRB | pd_final |
| M2-TTC | M6-PROJ | pd_final |
| M2-TTC | M6-REV | pd_final |
| M2-TTC | M6-SAT | grade_backtest |
| M3-DLGD | M3-EL | loan_lgd |
| M3-DLGD | M4-FWD | lgd_components |
| M3-DLGD | M5-AIRB | loan_lgd |
| M3-DLGD | M6-PROJ | loan_lgd |
| M3-DLGD | M6-REV | loan_lgd |
| M3-EAD | M3-DLGD | loan_ead |
| M3-EAD | M3-EL | loan_ead |
| M3-EAD | M4-FWD | loan_ead |
| M3-EAD | M5-AIRB | loan_ead |
| M3-EL | M5-AIRB | expected_loss |
| M3-LGD | M3-DLGD | lgd_model_terms |
| M3-LGD | M3-DLGD | workout_lgd |
| M3-LGD | M4-FWD | lgd_model_terms |
| M3-LGD | M6-SAT | workout_lgd |
| M4-ECL | M4-WF | ecl_by_loan |
| M4-ECL | M5-AIRB | ecl_by_loan |
| M4-ECL | M5-SA | ecl_by_loan |
| M4-ECL | M6-PROJ | ecl_by_loan |
| M4-ECL | M6-PROJ | ecl_summary |
| M4-ECL | M6-REV | ecl_summary |
| M4-FWD | M4-ECL | ecl_scenarios |
| M4-FWD | M4-ECL | forward_ead_inputs |
| M4-FWD | M4-ECL | forward_lgd_inputs |
| M4-FWD | M4-WF | forward_lgd_inputs |
| M4-FWD | M5-AIRB | forward_lgd_inputs |
| M4-LTPD | M4-ECL | lifetime_pd |
| M4-LTPD | M4-ECL | loan_pd_multiplier |
| M4-STAGE | M4-ECL | ifrs9_stages |
| M4-STAGE | M4-FWD | ifrs9_stages |
| M4-STAGE | M4-LTPD | ifrs9_stages |
| M4-STAGE | M4-WF | ifrs9_stages |
| M4-STAGE | M6-PROJ | stage_summary |
| M5-AIRB | M5-EC | airb_rwa |
| M5-AIRB | M5-FLOOR | airb_rwa |
| M5-AIRB | M6-PROJ | airb_rwa |
| M5-AIRB | M6-REV | airb_rwa |
| M5-FIRB | M5-FLOOR | firb_rwa |
| M5-SA | M5-EC | standardised_rwa |
| M5-SA | M5-FLOOR | standardised_rwa |
| M6-PROJ | M6-REV | stress_projection |
| M6-SAT | M6-PROJ | satellite_models |
| M6-SAT | M6-PROJ | stress_quarterly_data |
| M6-SAT | M6-PROJ | vasicek_factors |
| M6-SAT | M6-REV | satellite_models |
| M6-SAT | M6-REV | stress_quarterly_data |
| M6-SAT | M6-REV | vasicek_factors |
