# Validation report: M2-BEH Behavioural scorecard

Module 2, steps 2.2; risk tier 1; owner Credit risk modelling (PD); validator Independent model validation. Results are read from the module tables; no model is refitted.

IRB model: validation follows CRE36.122-36.127 (checked).

## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M2-BEH.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| out-of-time Gini | 0.7340530957236231 | green >= 0.5, red < 0.35 | green | pd_validation_results[behavioural_score_gini, out_of_time].value |
| score PSI, train vs latest snapshot | 0.03974134022069914 | green <= 0.1, red >= 0.25 | green | pd_validation_results[behavioural_score_psi, train_vs_latest_snapshot].value |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 2.2) |

## Benchmarking

No challenger result recorded in the module tables for this model.

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M2-BEH-001 | 7.2 | medium | Model verdict amber: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict` | Address the stated weakness or record a compensating control and re-assess the verdict |

## Overall rating

**satisfactory with findings** (0 high, 1 medium, 0 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
