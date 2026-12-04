# Validation report: M3-DLGD Downturn and component LGD

Module 3, steps 3.3; risk tier 1; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Results are read from the module tables; no model is refitted.

IRB model: validation follows CRE36.122-36.127 (checked).

## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M3-DLGD.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 3.3) |
| outcome back-test stored in a table |  | an outcome metric must exist | grey | no table |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M3-DLGD-001 | 7.2 | medium | Model verdict amber: Execution status vs model verdict: Script execution passed 10 of 10 checks with 1 warning (`downturn_lgd_vs_worst_3yr_realised`; `82,774`-row Python source recompute max diff `1.67e-16`, SQL snapshot recompute max rel diff `6.54e-14`, HPI self-join max rel diff `0.00e+00`). Separate model-assessment status: amber on the portfolio-wide comparison to `2007–2009` because recent low-LTV books pull the all-December average below the `24.21%` crisis peak, while passing the long-run average floor (`17.90% >= 15.91%`). | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.3-M3-DLGD-001 | 7.3 | medium | outcome back-test stored in a table: nan is grey (an outcome metric must exist) | Store the back-test as a table and monitor it |

## Overall rating

**satisfactory with findings** (0 high, 2 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
