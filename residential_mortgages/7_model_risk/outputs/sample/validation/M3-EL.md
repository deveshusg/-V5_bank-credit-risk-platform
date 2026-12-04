# Validation report: M3-EL Regulatory expected loss and EL-ECL bridge

Module 3, steps 3.4; risk tier 1; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

7 of 8 sections complete; see `conceptual_soundness/M3-EL.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 3.4) |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M3-EL-001 | 7.2 | low | Conceptual soundness gap: no alternatives considered recorded for Regulatory expected loss and EL-ECL bridge | Record the alternatives considered in the module README and rerun 7.2 |

## Overall rating

**satisfactory with findings** (0 high, 0 medium, 1 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
