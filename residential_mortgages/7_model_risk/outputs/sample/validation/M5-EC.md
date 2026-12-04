# Validation report: M5-EC Economic capital and RAROC

Module 5, steps 5.5; risk tier 2; owner Regulatory capital; validator Independent model validation. Results are read from the module tables; no model is refitted.


## Conceptual review summary

8 of 8 sections complete; see `conceptual_soundness/M5-EC.md`.

## Outcomes analysis and traffic lights

| test | value | threshold | light | source |
| --- | --- | --- | --- | --- |
| implementation checks passed (latest run) | 1.0 | green >= 1.0, red < 1.0 | green | run_log (sample, steps 5.5) |
| outcome back-test stored in a table |  | an outcome metric must exist | grey | no table |

## Benchmarking

| test | value | source |
| --- | --- | --- |
| economic capital / A-IRB capital, latest December, implied correlation | 0.3712219167643965 | economic_capital.ec_to_airb_capital (latest, base) |

## Findings log

| finding_id | source_step | severity | text | remediation |
| --- | --- | --- | --- | --- |
| F-7.2-M5-EC-001 | 7.2 | high | Model verdict red: Execution status: 8 of 8 checks passed, 0 warnings. The simulated 99.9% loss without idiosyncratic risk (`$11.20m`) sits within the +-3 standard-error band around the closed form (`$11.18m`), and simulated EL is within `0.22%` of sum PD x LGD x EAD in all `52` runs. Model verdict: amber for EC (correlation from 25 annual default rates, wide uncertainty) and red for RAROC as a pricing signal until a term funding curve is available. | Address the stated weakness or record a compensating control and re-assess the verdict |
| F-7.3-M5-EC-001 | 7.3 | low | outcome back-test stored in a table: nan is grey (an outcome metric must exist) | Store the back-test as a table and monitor it |

## Overall rating

**unsatisfactory** (1 high, 0 medium, 1 low open findings). Rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory.
