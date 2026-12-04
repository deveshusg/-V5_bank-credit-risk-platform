# Validation report: M6-REV Reverse stress test

Module 6, steps 6.3; risk tier 2; owner Stress testing; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M6-REV.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 6.3) |
| outcome back-test stored in a table |  | an outcome metric must exist | grey | no table |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M6-REV-001 | 7.2 | medium | Model verdict amber: Execution status: 7 of 7 checks passed, 0 warnings. k = 1 reproduces the 6.2 severe CET1 path exactly. Model verdict: inherits 6.2 (amber); the sensitivity to unemployment will only show on the full data if unemployment enters the ARDL there. | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.3-M6-REV-001 | 7.3 | low | outcome back-test stored in a table: nan is grey (an outcome metric must exist) | Store the back-test as a table and monitor it |

## Overall rating

**satisfactory with findings** (0 high, 1 medium, 1 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
