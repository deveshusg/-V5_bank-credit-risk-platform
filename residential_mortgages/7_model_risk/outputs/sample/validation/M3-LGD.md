# Validation report: M3-LGD Workout LGD

Module 3, steps 3.1; risk tier 1; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Results are read from the module tables; no model is refitted.

IRB model: validation follows CRE36.122-36.127 (checked).

## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M3-LGD.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| LGD back-test, test split (mature) | 0.09575286696199381 | green <= 0.1, red >= 0.25 | green | lgd_predictions[test, mature] predicted vs realised |
| LGD back-test, out of time (mature) | 2.9800501003542488 | green <= 0.1, red >= 0.25 | red | lgd_predictions[out_of_time, mature] predicted vs realised |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 3.1) |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M3-LGD-001 | 7.2 | medium | Model verdict amber: Execution status vs model verdict: Script execution passed 13 of 13 checks with 3 warnings (`missing_proceeds_excluded_from_fit`, `stage2_minimum_drivers` on small sample, `backtest_calibration_out_of_time_mature`). Separate model-assessment status: `stage1` cure discrimination is green (`AUC = 0.769` test / `0.735` mature OOT), while `stage2` severity heterogeneity and OOT calibration are amber on the 17k-loan sample pending full-database fitting. | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.3-M3-LGD-001 | 7.3 | high | LGD back-test, out of time (mature): 2.98 is red (green <= 0.1, red >= 0.25) | Investigate the cause, recalibrate or justify, and re-validate |

## Overall rating

**unsatisfactory** (1 high, 1 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
