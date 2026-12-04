# Validation report: M5-FIRB Foundation IRB benchmark

Module 5, steps 5.2; risk tier 2; owner Regulatory capital; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M5-FIRB.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 5.2) |

## Benchmarking

| test | value | source |
| --- | --- | --- |
| F-IRB / A-IRB RWA, latest December | 0.9878943553657558 | rwa_comparison (latest December) |

## Findings log

None.

## Overall rating

**satisfactory** (0 high, 0 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
