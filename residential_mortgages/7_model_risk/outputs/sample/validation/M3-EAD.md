# Validation report: M3-EAD Exposure at default

Module 3, steps 3.2; risk tier 1; owner Credit risk modelling (LGD / EAD); validator Independent model validation. Results are read from the module tables; no model is refitted.

IRB model: validation follows CRE36.122-36.127 (checked).

## Conceptual review summary

7 of 8 sections complete; see `conceptual_soundness/M3-EAD.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 3.2) |
| outcome back-test stored in a table |  | an outcome metric must exist | grey | no table |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M3-EAD-001 | 7.2 | low | Conceptual soundness gap: no alternatives considered recorded for Exposure at default | Record the alternatives considered in the module README and rerun 7.2 |
| F-7.3-M3-EAD-001 | 7.3 | medium | outcome back-test stored in a table: nan is grey (an outcome metric must exist) | Store the back-test as a table and monitor it |

## Overall rating

**satisfactory with findings** (0 high, 1 medium, 1 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
