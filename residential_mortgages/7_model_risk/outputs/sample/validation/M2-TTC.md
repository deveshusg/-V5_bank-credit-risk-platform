# Validation report: M2-TTC Through-the-cycle PD and master rating scale

Module 2, steps 2.4, 2.5, 2.6, 2.7; risk tier 1; owner Credit risk modelling (PD); validator Independent model validation. Results are read from the module tables; no model is refitted.

IRB model: validation follows CRE36.122-36.127 (checked).

## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M2-TTC.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| lowest out-of-time capital PD binomial p by grade | 0.0687201065744862 | green >= 0.05, red < 0.01 | green | pd_validation_results[oot_capital_pd_grade_*].value (minimum) |
| grade PSI, train vs latest snapshot | 0.555195340222618 | green <= 0.1, red >= 0.25 | red | pd_validation_results[grade_distribution_psi, train_vs_latest_snapshot].value |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 2.4, 2.5, 2.6, 2.7) |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M2-TTC-001 | 7.2 | medium | Model verdict amber: Model verdict (`pd_model_verdict`, separate from `run_log` pass status): `approved with conditions` (`amber`) — all core mature OOT discrimination, OOT `capital_pd` back-test, and OOT PSI gates pass, subject to monitoring/remediation conditions for the OOT PIT shortfall (`-16.07%`), train-to-OOT Gini drops (`21.41pp` application / `10.57pp` PIT), latest-snapshot grade PSI (`0.5552`), 1 historical red pooled grade (Grade 10), and `CRE36.80–82` Fannie Mae proxy linkage / restatement & macro-vintage governance. | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.2-M2-TTC-002 | 7.2 | high | PD approval criterion max_train_to_oot_gini_drop_pp is red: Largest mature drop in application_score (21.41pp); monitor era drift | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-003 | 7.2 | medium | PD approval criterion oot_pit_calibration_abs_rel_gap_pct is amber: Mature OOT PIT shortfall vs observed (mean=0.4413% vs obs=0.5258%) | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-004 | 7.2 | medium | PD approval criterion all_years_capital_pd_red_grades is amber: All-mature-years (2000-2024) grades red under capital_pd (1 red; 6 red cells) | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-005 | 7.2 | high | PD approval criterion max_psi_latest_snapshot is red: Max PSI across behavioural score and grades (train vs latest snapshot) | Investigate the criterion and remediate or justify |
| F-7.2-M2-TTC-006 | 7.2 | medium | PD approval criterion external_proxy_and_data_governance is amber: Fannie Mae proxy book; 12.36% dev rows lack verified reported LTV; origination restatements lack correction dates; macro uses 1m lag proxy | Investigate the criterion and remediate or justify |
| F-7.3-M2-TTC-001 | 7.3 | high | grade PSI, train vs latest snapshot: 0.5552 is red (green <= 0.1, red >= 0.25) | Investigate the cause, recalibrate or justify, and re-validate |

## Overall rating

**unsatisfactory** (3 high, 4 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
