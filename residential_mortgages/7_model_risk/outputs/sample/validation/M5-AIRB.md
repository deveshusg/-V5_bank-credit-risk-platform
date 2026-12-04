# Validation report: M5-AIRB Advanced IRB capital calculator

Module 5, steps 5.3; risk tier 1; owner Regulatory capital; validator Independent model validation. Results are read from the module tables; no model is refitted.

IRB model: validation follows CRE36.122-36.127 (checked).

## Conceptual review summary

7 of 8 sections complete; see `conceptual_soundness/M5-AIRB.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 5.3) |

## Benchmarking

| test | value | source |
| --- | --- | --- |
| A-IRB / standardised RWA, latest December | 0.9119426506001578 | output_floor.irb_to_standardised (latest) |

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M5-AIRB-001 | 7.2 | medium | Conceptual soundness gap: no conclusion recorded for Advanced IRB capital calculator | Record the conclusion in the module README and rerun 7.2 |

## Overall rating

**satisfactory with findings** (0 high, 1 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
