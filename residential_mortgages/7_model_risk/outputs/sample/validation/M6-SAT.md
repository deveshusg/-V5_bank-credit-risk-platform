# Validation report: M6-SAT Stress satellite models

Module 6, steps 6.1; risk tier 2; owner Stress testing; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M6-SAT.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| out-of-time RMSE / development mean default rate | 0.30002720954555867 | green <= 0.25, red >= 0.5 | amber | satellite_fit (test RMSE / development mean) |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 6.1) |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M6-SAT-001 | 7.2 | medium | Model verdict amber: Execution status: 9 of 9 checks passed, 0 warnings. Model verdict: amber. On the sample, unemployment does not enter the default model; the severe scenario therefore works through house prices, and sample default counts per quarter are small (0-14). | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.3-M6-SAT-001 | 7.3 | medium | out-of-time RMSE / development mean default rate: 0.3 is amber (green <= 0.25, red >= 0.5) | Investigate the cause, recalibrate or justify, and re-validate |

## Overall rating

**satisfactory with findings** (0 high, 2 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
