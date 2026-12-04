# Validation report: M4-STAGE IFRS 9 staging

Module 4, steps 4.1; risk tier 1; owner IFRS 9 provisioning; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M4-STAGE.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 4.1) |
| outcome back-test stored in a table |  | an outcome metric must exist | grey | no table |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.3-M4-STAGE-001 | 7.3 | medium | outcome back-test stored in a table: nan is grey (an outcome metric must exist) | Store the back-test as a table and monitor it |

## Overall rating

**satisfactory with findings** (0 high, 1 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
