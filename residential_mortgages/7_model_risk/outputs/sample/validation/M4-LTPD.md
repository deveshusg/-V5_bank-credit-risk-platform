# Validation report: M4-LTPD Lifetime PD term structure

Module 4, steps 4.2; risk tier 1; owner IFRS 9 provisioning; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

7 of 8 sections complete; see `conceptual_soundness/M4-LTPD.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 4.2) |
| outcome back-test stored in a table |  | an outcome metric must exist | grey | no table |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M4-LTPD-001 | 7.2 | low | Conceptual soundness gap: no alternatives considered recorded for Lifetime PD term structure | Record the alternatives considered in the module README and rerun 7.2 |
| F-7.2-M4-LTPD-002 | 7.2 | medium | Model verdict amber: Execution status vs model verdict: script execution passed 13 of 13 checks (including the shared self-tests) with 1 warning (`lifetime_pd_backtest_mature_development_cohorts`); hazard counts recomputed a second way by expanding every loan's at-risk months (exact match), `2,000` hash-random paths recomputed in Python within `2.2e-15`. Separate model-assessment status: amber: accurate on average, but it misses turning points cohort by cohort. | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.3-M4-LTPD-001 | 7.3 | medium | outcome back-test stored in a table: nan is grey (an outcome metric must exist) | Store the back-test as a table and monitor it |

## Overall rating

**satisfactory with findings** (0 high, 2 medium, 1 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
