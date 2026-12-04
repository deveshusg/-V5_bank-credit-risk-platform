# Validation report: M6-PROJ Five-year stress projection

Module 6, steps 6.2; risk tier 2; owner Stress testing; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M6-PROJ.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 6.2) |
| outcome back-test stored in a table |  | an outcome metric must exist | grey | no table |

## Benchmarking

| test | value | source |
| --- | --- | --- |
| challenger (Vasicek) / ARDL peak severe default rate | 0.7434705333278925 | stress_projection (severe) |

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M6-PROJ-001 | 7.2 | medium | Model verdict amber: Execution status: 8 of 8 checks passed, 0 warnings. Model verdict: amber. The default path runs through house prices only (unemployment did not enter the sample ARDL), the allowance link is a reduced form of Module 4, and the balance sheet and income are illustrative. On the sample, the binding constraint is the capital buffer, not the minimum. | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.3-M6-PROJ-001 | 7.3 | low | outcome back-test stored in a table: nan is grey (an outcome metric must exist) | Store the back-test as a table and monitor it |

## Overall rating

**satisfactory with findings** (0 high, 1 medium, 1 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
