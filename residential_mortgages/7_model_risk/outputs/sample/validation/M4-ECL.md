# Validation report: M4-ECL Scenario-weighted ECL

Module 4, steps 4.4; risk tier 1; owner IFRS 9 provisioning; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

7 of 8 sections complete; see `conceptual_soundness/M4-ECL.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 4.4) |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M4-ECL-001 | 7.2 | low | Conceptual soundness gap: no alternatives considered recorded for Scenario-weighted ECL | Record the alternatives considered in the module README and rerun 7.2 |
| F-7.2-M4-ECL-002 | 7.2 | medium | Model verdict amber: Execution status: 17 of 17 checks passed, 0 warnings. Every staged row has one ECL row, each ECL lies in `[0, EAD]`, Stage 1 = 12-month and Stage 2 = lifetime, and lifetime >= 12-month for every loan. Scenario totals are ordered downside >= base >= upside in all `48` snapshots. All `186,099` performing loans were recomputed month by month in Python (max relative difference `4.6e-12`), and both summaries were recomputed from `ifrs9_stages` and `book_snapshots`. Model verdict: amber. The level is reasonable against Module 3, but the scenario effect runs only through house prices: the unemployment term was dropped from the PIT model, so the unemployment paths do not move the PD. | Address the stated weakness or record a compensating control and re-assess the verdict |

## Overall rating

**satisfactory with findings** (0 high, 1 medium, 1 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
