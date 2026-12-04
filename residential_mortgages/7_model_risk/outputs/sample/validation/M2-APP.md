# Validation report: M2-APP Application scorecard

Module 2, steps 2.1; risk tier 1; owner Credit risk modelling (PD); validator Independent model validation. Results are read from the module tables; no model is refitted.

IRB model: validation follows CRE36.122-36.127 (checked).

## Conceptual review summary

7 of 8 sections complete; see `conceptual_soundness/M2-APP.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| out-of-time Gini | 0.5291766204809683 | green >= 0.5, red < 0.35 | green | pd_validation_results[application_score_gini, out_of_time].value |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 2.1) |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M2-APP-001 | 7.2 | medium | Conceptual soundness gap: no key assumptions recorded for Application scorecard | Record the key assumptions in the module README and rerun 7.2 |
| F-7.2-M2-APP-002 | 7.2 | medium | Model verdict amber: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict` | Address the stated weakness or record a compensating control and re-assess the verdict |

## Overall rating

**satisfactory with findings** (0 high, 2 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
