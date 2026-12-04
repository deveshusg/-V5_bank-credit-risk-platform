# Model monitoring report (sample database)

Latest value, light and trend per monitored series; lights by the 7.1 rules; benchmarks and levels show `n/a`.

| model_id | dimension | label | metric | latest_snapshot | latest_value | latest_light | trend | points | red_points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2-APP | discrimination | application score Gini | gini | 2024-12-01 | 0.5844 | green | stable | 36 | 0 |
| M2-APP | stability | application score PSI | psi | 2025-12-01 | 0.0444 | green | stable | 48 | 2 |
| M2-BEH | discrimination | behavioural score Gini | gini | 2024-12-01 | 0.6735 | green | worsening | 36 | 0 |
| M2-BEH | stability | behavioural score PSI | psi | 2025-12-01 | 0.0397 | green | improving | 48 | 5 |
| M2-PIT | calibration | PIT PD binomial p | binomial_p | 2024-12-01 | 0.6314 | green | improving | 36 | 2 |
| M2-PIT | discrimination | PIT PD Gini | gini | 2024-12-01 | 0.6755 | green | worsening | 36 | 0 |
| M2-PIT | stability | behavioural score PSI | psi | 2025-12-01 | 0.0397 | green | improving | 48 | 5 |
| M2-TTC | calibration | capital PD binomial p (one-sided) | binomial_p | 2024-12-01 | 0.9994 | green | stable | 36 | 1 |
| M2-TTC | discrimination | capital PD Gini | gini | 2024-12-01 | 0.656 | green | worsening | 36 | 0 |
| M2-TTC | stability | grade distribution PSI | psi | 2025-12-01 | 0.5552 | red | improving | 48 | 31 |
| M3-EL | level | regulatory EL rate | info | 2025-12-01 | 0.0037 | n/a | up | 26 | 0 |
| M3-LGD | back-test | LGD predicted / realised - 1 by default year | relative_error | 2022-12-01 | 2.9482 | red | worsening | 21 | 12 |
| M4-ECL | level | Stage 1 coverage | info | 2025-12-01 | 0.0004 | n/a | stable | 48 | 0 |
| M4-ECL | level | Stage 2 coverage | info | 2025-12-01 | 0.0111 | n/a | stable | 48 | 0 |
| M4-ECL | level | Stage 3 coverage | info | 2025-12-01 | 0.0787 | n/a | up | 47 | 0 |
| M4-STAGE | back-test | Stage 2 / Stage 1 12-month default rate | info | 2024-12-01 | 21.0588 | n/a | up | 36 | 0 |
| M5-AIRB | level | RWA density (advanced irb) | info | 2025-12-01 | 0.2832 | n/a | up | 26 | 0 |
| M5-FLOOR | level | RWA density (advanced irb with output floor) | info | 2025-12-01 | 0.2832 | n/a | up | 26 | 0 |
| M5-SA | level | RWA density (standardised) | info | 2025-12-01 | 0.3106 | n/a | stable | 26 | 0 |

## Monitoring gaps

| finding_id | model_id | text |
| --- | --- | --- |
| F-7.4-M3-EAD-001 | M3-EAD | No back-test monitoring metric: the stored EAD drift (balance at default / 12 months before) is not comparable with the EAD factor (includes unpaid interest) |
| F-7.4-M3-DLGD-001 | M3-DLGD | No back-test monitoring metric: no downturn-period LGD back-test is stored as a table |
| F-7.4-M4-LTPD-001 | M4-LTPD | No back-test monitoring metric: the cohort back-test is written only as a CSV |
| F-7.4-M4-FWD-001 | M4-FWD | No back-test monitoring metric: forward LGD and EAD paths are inputs to 4.4 and have no stored realised comparison |
