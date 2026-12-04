# Module 2 Probability of Default — Validation Report (sample)

- **Database**: `sample`
- **Data cut month**: `2025-12` (mature 12-month outcome cutoff: `2024-12`; development cutoff: `2020-12`)
- **Generated (IST)**: `2026-12-03 21:37 IST`
- **Overall model verdict (separate from execution status)**: **`APPROVED WITH CONDITIONS`** (`amber`) — All core OOT discrimination, capital back-test, and OOT PSI gates pass, with 5 amber/red monitoring conditions (OOT PIT shortfall, Gini drop, latest PSI, CRE36.80-82 proxy linkage)
- **Framework**: Basel Framework (`CRE32.58`, `CRE36.67`, `CRE36.80-82`, `CRE36.122-36.126`) and IFRS 9 (`5.5.17`, `B5.5.37`, `B5.5.52`)

## 1. Executive summary

- **Mature out-of-time discrimination**: Restricted to complete 12-month windows (`<= 2024-12`), PIT PD achieves Gini **0.7294** (loan-clustered 95% CI `[0.6339, 0.8102]`, KS **0.5747**, `green`; loan-disjoint OOT Gini **0.6912**), behavioural score and TTC PD achieve Gini **0.7341** (KS **0.5964**, `green`), and application score (MOB <= 24) achieves Gini **0.5292** (`green`).
- **Mature PIT calibration shortfall**: In Step 2.5 mature `out_of_time`, mean `pit_pd` is **0.4413%** vs observed **0.5258%** (**-16.07%** relative shortfall, `boot_p=0.2268`); in `out_of_time_december`, mean `pit_pd` is **0.4064%** vs observed **0.5704%** (**-28.76%**, `boot_p=0.0050`).
- **Published `capital_pd` and pre-margin `grade_pd` back-tests**: Across out-of-time mature Decembers (`2021–2024`, **18,582** rows, **106** observed defaults vs **179.4** expected under `capital_pd` and **113.5** under `grade_pd`), `capital_pd` records **0** red grades and **58/60** green cells (2 amber, 0 red), while `grade_pd` records **0** red grades. Across all mature Decembers (`2000–2024`, **374** cells), `capital_pd` records **358** green, **10** amber, and **6** red cells (1 pooled red grade).
- **Population stability**: Performing grade PSI is `green` train vs OOT (**0.0816**) and `red` train vs latest snapshot (**0.5552**). Behavioural score 20-point band PSI is `green` vs OOT (**0.0510**) and `green` vs latest snapshot (**0.0397**).
- **Margin of conservatism (`CRE36.67`, project conventions A/B/C) & `pd_final`**: Category A **+5%** relative (explicit data flags), Category B **+5%** relative (era pooling), and Category C **+0.2934%** additive (one-sided 95% yearly t-interval over 21 development train Decembers around LRA **0.9658%**). Across **186,099** performing `pd_final` rows, mean `capital_pd` is **1.1075%** vs mean `grade_pd` **0.7401%** (floored at **0.0500%**, capped at **100%**); **1,977** defaulted/probation rows carry grade `D` (`PD = 100%`) in `rating_grades`.

## 2. Model verdict & governance (`CRE36.122–36.126`)

Execution status (`PASS` in `run_log`, confirming code and data integrity checks) is separate from model approval (`pd_model_verdict`).

| Criterion | Value | Threshold | Light | Verdict | Note |
| --- | ---: | --- | --- | --- | --- |
| oot_pit_pd_gini | 0.7294 | >= 0.50 green, 0.30-0.50 amber, < 0.30 red | green | approved | Mature out-of-time PIT PD Gini (disjoint=0.6912) |
| oot_ttc_pd_gini | 0.7341 | >= 0.50 green, 0.30-0.50 amber, < 0.30 red | green | approved | Mature out-of-time TTC PD / behavioural score Gini |
| oot_disjoint_pit_pd_gini | 0.6912 | >= 0.50 green, 0.30-0.50 amber, < 0.30 red | green | approved | Mature loan-disjoint out-of-time PIT PD Gini (unseen loans only) |
| oot_application_score_gini | 0.5292 | >= 0.50 green, 0.30-0.50 amber, < 0.30 red | green | approved | Mature out-of-time application score Gini (MOB <= 24) |
| max_train_to_oot_gini_drop_pp | 21.4098 | < 5pp green, 5-10pp amber, > 10pp red | red | not approved | Largest mature drop in application_score (21.41pp); monitor era drift |
| oot_capital_pd_red_grades | 0.0000 | 0 green, 1-2 amber, >= 3 red | green | approved | OOT mature December grades red under capital_pd (pool before margin had 0 red) |
| oot_capital_pd_red_cells_pct | 0.0000 | 0% green, <= 5% amber, > 5% red | green | approved | 0 of 60 OOT grade x year cells red under capital_pd |
| oot_pit_calibration_abs_rel_gap_pct | 16.0716 | <= 10% green, 10-20% amber, > 20% red | amber | approved with conditions | Mature OOT PIT shortfall vs observed (mean=0.4413% vs obs=0.5258%) |
| all_years_capital_pd_red_grades | 1.0000 | 0 green, 1-2 amber, >= 3 red | amber | approved with conditions | All-mature-years (2000-2024) grades red under capital_pd (1 red; 6 red cells) |
| max_psi_oot | 0.0816 | < 0.10 green, 0.10-0.25 amber, > 0.25 red | green | approved | Max PSI across behavioural score and grades (train vs out_of_time) |
| max_psi_latest_snapshot | 0.5552 | < 0.10 green, 0.10-0.25 amber, > 0.25 red | red | not approved | Max PSI across behavioural score and grades (train vs latest snapshot) |
| external_proxy_and_data_governance | 12.3611 | CRE36.80-82 linkage + restatement/macro vintage evidence | amber | approved with conditions | Fannie Mae proxy book; 12.36% dev rows lack verified reported LTV; origination restatements lack correction dates; macro uses 1m lag proxy |
| overall_model_verdict | 5.0000 | 0 core red + 0 non-green -> approved; 0 core red -> approved with conditions; >=1 core red -> not approved | amber | approved with conditions | All core OOT discrimination, capital back-test, and OOT PSI gates pass, with 5 amber/red monitoring conditions (OOT PIT shortfall, Gini drop, latest PSI, CRE36.80-82 proxy linkage) |

- **Governance, ownership & escalation (`CRE36.124–36.126`)**: Model Risk / Validation owns annual monitoring, external benchmark comparisons, and approval conditions; Model Development owns recalibration. Persistent out-of-time underprediction (OOT PIT gap > 20% or OOT `capital_pd` red grades >= 2 consecutive years) or OOT Gini falling below 0.30 escalates to the Model Risk Committee for recalibration or interim MoC uplift.
- **Non-judged coverage disclosure**: **56,373** performing rows after `2024-12` (`1,951` partial-window sample rows + `54,500` non-sample rows) are scored in `pd_final` but excluded from all 12-month performance tests.

## 3. Discrimination (mature windows only)

| Model | Split | Rows | Defaults | AUC | Gini | Loan-clustered 95% Gini CI | KS | Traffic light |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Application score (MOB <= 24) | train | 16,827 | 119 | 0.8716 | 0.7433 | [0.6909, 0.7931] | 0.6125 | green |
| Application score (MOB <= 24) | test | 7,079 | 45 | 0.8404 | 0.6808 | [0.6060, 0.7470] | 0.5382 | green |
| Application score (MOB <= 24) | out_of_time | 12,628 | 70 | 0.7646 | 0.5292 | [0.3031, 0.6763] | 0.4378 | green |
| Application score (MOB <= 24) | out_of_time_disjoint | 11,831 | 67 | 0.7610 | 0.5219 | [0.2592, 0.7178] | 0.4565 | green |
| Application score (all performing) | train | 42,251 | 433 | 0.8168 | 0.6337 | [0.5927, 0.6745] | 0.5001 | green |
| Application score (all performing) | test | 17,218 | 163 | 0.8015 | 0.6030 | [0.5211, 0.6672] | 0.4634 | green |
| Application score (all performing) | out_of_time | 70,179 | 369 | 0.7632 | 0.5264 | [0.4181, 0.6238] | 0.4158 | green |
| Application score (all performing) | out_of_time_disjoint | 43,541 | 223 | 0.7820 | 0.5640 | [0.4266, 0.6777] | 0.4667 | green |
| Behavioural score | train | 42,251 | 433 | 0.9109 | 0.8217 | [0.7906, 0.8475] | 0.6692 | green |
| Behavioural score | test | 17,218 | 163 | 0.9011 | 0.8023 | [0.7526, 0.8495] | 0.6437 | green |
| Behavioural score | out_of_time | 70,179 | 369 | 0.8670 | 0.7341 | [0.6218, 0.8184] | 0.5964 | green |
| Behavioural score | out_of_time_disjoint | 43,541 | 223 | 0.8485 | 0.6971 | [0.5658, 0.7912] | 0.5229 | green |
| PIT PD | train | 42,251 | 433 | 0.9176 | 0.8352 | [0.8022, 0.8605] | 0.7019 | green |
| PIT PD | test | 17,218 | 163 | 0.9144 | 0.8288 | [0.7940, 0.8748] | 0.6660 | green |
| PIT PD | out_of_time | 70,179 | 369 | 0.8647 | 0.7294 | [0.6339, 0.8102] | 0.5747 | green |
| PIT PD | out_of_time_disjoint | 43,541 | 223 | 0.8456 | 0.6912 | [0.5686, 0.7837] | 0.5119 | green |
| TTC PD | train | 42,251 | 433 | 0.9109 | 0.8217 | [0.7906, 0.8475] | 0.6692 | green |
| TTC PD | test | 17,218 | 163 | 0.9011 | 0.8023 | [0.7526, 0.8495] | 0.6437 | green |
| TTC PD | out_of_time | 70,179 | 369 | 0.8670 | 0.7341 | [0.6218, 0.8184] | 0.5964 | green |
| TTC PD | out_of_time_disjoint | 43,541 | 223 | 0.8485 | 0.6971 | [0.5658, 0.7912] | 0.5229 | green |

### Train-to-out-of-time Gini stability

| Model | Train Gini | OOT Gini | Drop (pp) | OOT Disjoint Gini | Disjoint Drop (pp) | Light (OOT) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Application score (MOB <= 24) | 0.7433 | 0.5292 | 21.41 | 0.5219 | 22.13 | red |
| Application score (all performing) | 0.6337 | 0.5264 | 10.72 | 0.5640 | 6.96 | red |
| Behavioural score | 0.8217 | 0.7341 | 8.77 | 0.6971 | 12.46 | amber |
| PIT PD | 0.8352 | 0.7294 | 10.57 | 0.6912 | 14.40 | red |
| TTC PD | 0.8217 | 0.7341 | 8.77 | 0.6971 | 12.46 | amber |

![Out-of-time ROC curves](outputs/sample/roc_curves.png)

## 4. Calibration and back-test (capital PD and pre-margin pool PD)

Traffic lights apply the stricter of the one-sided Binomial / heterogeneous Poisson-binomial upper-tail test and the **Jeffreys `Beta(D+0.5, N-D+0.5)` lower-tail probability** `P(p <= PD | D, N)` (small values `< 0.01` red, `0.01–0.05` amber indicate observed defaults exceed the predicted PD).

### Out-of-time mature Decembers (2021–2024) by performing grade

| Grade | Rows | Defaults | Obs rate | Pool PD | Pool min p | Pool light | Capital PD | Capital min p | Capital light |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 1 | 1,434 | 0 | 0.0000% | 0.0694% | 0.8418 | green | 0.3697% | 0.9989 | green |
| 2 | 5,103 | 5 | 0.0980% | 0.1002% | 0.4904 | green | 0.4037% | 1.0000 | green |
| 3 | 1,991 | 5 | 0.2511% | 0.1441% | 0.1096 | green | 0.4519% | 0.9188 | green |
| 4 | 2,513 | 6 | 0.2388% | 0.2290% | 0.4320 | green | 0.5453% | 0.9892 | green |
| 5 | 2,938 | 6 | 0.2042% | 0.3504% | 0.9189 | green | 0.6789% | 0.9999 | green |
| 6 | 1,912 | 8 | 0.4184% | 0.5486% | 0.7734 | green | 0.8968% | 0.9925 | green |
| 7 | 1,340 | 11 | 0.8209% | 0.8567% | 0.5373 | green | 1.2358% | 0.9222 | green |
| 8 | 543 | 7 | 1.2891% | 1.6154% | 0.7146 | green | 2.0703% | 0.9066 | green |
| 9 | 272 | 7 | 2.5735% | 2.6062% | 0.4891 | green | 3.1603% | 0.6964 | green |
| 10 | 172 | 9 | 5.2326% | 2.6062% | 0.0242 | amber | 3.1603% | 0.0687 | green |
| 11 | 67 | 4 | 5.9701% | 4.2646% | 0.2291 | green | 4.9845% | 0.3286 | green |
| 12 | 124 | 12 | 9.6774% | 10.8463% | 0.6504 | green | 12.2243% | 0.8045 | green |
| 13 | 71 | 12 | 16.9014% | 14.4725% | 0.2716 | green | 16.2132% | 0.4236 | green |
| 14 | 61 | 5 | 8.1967% | 18.1429% | 0.9850 | green | 20.2505% | 0.9946 | green |
| 15 | 41 | 9 | 21.9512% | 20.7864% | 0.4129 | green | 23.1585% | 0.5597 | green |

### Annual heterogeneous back-test (Poisson-binomial across grade PDs, 2000–2024)

| Year | Period | Rows | Defaults | Obs rate | Exp (pool) | Pool p | Pool light | Exp (capital) | Capital p | Capital light |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 2000 | development | 361 | 1 | 0.2770% | 2.97 | 0.8862 | green | 4.32 | 0.9663 | green |
| 2001 | development | 1,073 | 9 | 0.8388% | 13.15 | 0.8797 | green | 17.62 | 0.9875 | green |
| 2002 | development | 1,712 | 5 | 0.2921% | 19.29 | 0.9999 | green | 26.24 | 1.0000 | green |
| 2003 | development | 2,524 | 11 | 0.4358% | 22.84 | 0.9968 | green | 32.53 | 1.0000 | green |
| 2004 | development | 2,580 | 16 | 0.6202% | 24.77 | 0.9684 | green | 34.81 | 0.9998 | green |
| 2005 | development | 2,595 | 12 | 0.4624% | 27.01 | 0.9994 | green | 37.32 | 1.0000 | green |
| 2006 | development | 2,630 | 16 | 0.6084% | 28.05 | 0.9929 | green | 38.57 | 1.0000 | green |
| 2007 | development | 2,731 | 41 | 1.5013% | 26.16 | 0.0028 | red | 36.78 | 0.2377 | green |
| 2008 | development | 2,898 | 98 | 3.3816% | 39.35 | 0.0000 | red | 51.79 | 0.0000 | red |
| 2009 | development | 2,981 | 69 | 2.3147% | 39.23 | 0.0000 | red | 51.90 | 0.0096 | red |
| 2010 | development | 3,005 | 55 | 1.8303% | 42.26 | 0.0265 | amber | 55.30 | 0.5078 | green |
| 2011 | development | 3,022 | 51 | 1.6876% | 40.11 | 0.0459 | amber | 52.99 | 0.6004 | green |
| 2012 | development | 2,980 | 29 | 0.9732% | 34.43 | 0.8235 | green | 46.62 | 0.9972 | green |
| 2013 | development | 3,062 | 21 | 0.6858% | 25.58 | 0.8174 | green | 37.13 | 0.9979 | green |
| 2014 | development | 3,145 | 17 | 0.5405% | 23.57 | 0.9184 | green | 35.16 | 0.9997 | green |
| 2015 | development | 3,269 | 21 | 0.6424% | 23.05 | 0.6552 | green | 34.94 | 0.9943 | green |
| 2016 | development | 3,415 | 25 | 0.7321% | 21.62 | 0.2274 | green | 33.80 | 0.9411 | green |
| 2017 | development | 3,595 | 12 | 0.3338% | 22.52 | 0.9919 | green | 35.32 | 1.0000 | green |
| 2018 | development | 3,769 | 15 | 0.3980% | 21.16 | 0.9161 | green | 34.34 | 0.9999 | green |
| 2019 | development | 3,916 | 32 | 0.8172% | 27.27 | 0.1800 | green | 41.49 | 0.9352 | green |
| 2020 | development | 4,206 | 40 | 0.9510% | 46.71 | 0.8383 | green | 63.72 | 0.9993 | green |
| 2021 | out_of_time | 4,514 | 17 | 0.3766% | 28.88 | 0.9911 | green | 45.01 | 1.0000 | green |
| 2022 | out_of_time | 4,681 | 32 | 0.6836% | 20.79 | 0.0103 | amber | 36.60 | 0.7739 | green |
| 2023 | out_of_time | 4,683 | 27 | 0.5766% | 30.15 | 0.7108 | green | 46.91 | 0.9992 | green |
| 2024 | out_of_time | 4,704 | 30 | 0.6378% | 33.70 | 0.7331 | green | 50.87 | 0.9992 | green |

![Back-test traffic lights heatmap](outputs/sample/backtest_traffic_lights.png)

## 5. Stability (PSI)

| Distribution | Comparison | PSI | Threshold | Traffic light |
| --- | --- | ---: | --- | --- |
| Behavioural score (20-pt bands) | Train vs out-of-time | 0.0510 | < 0.10 green; 0.10-0.25 amber; > 0.25 red | green |
| Behavioural score (20-pt bands) | Train vs latest snapshot | 0.0397 | < 0.10 green; 0.10-0.25 amber; > 0.25 red | green |
| Master rating grades (1-15) | Train vs out-of-time | 0.0816 | < 0.10 green; 0.10-0.25 amber; > 0.25 red | green |
| Master rating grades (1-15) | Train vs latest snapshot | 0.5552 | < 0.10 green; 0.10-0.25 amber; > 0.25 red | red |

## 6. Margin of conservatism (`CRE36.67`, project conventions) & consumer columns

Categories A, B, and C are project conventions under `CRE36.67`. Final capital PD formula: `capital_pd = min(1.0, max(0.0005, grade_pd * (1 + A + B) + C))` with `margin = capital_pd - grade_pd`.

| Category | Component | Type | Value | Years | Rows | Rationale |
| --- | --- | --- | ---: | ---: | ---: | --- |
| A | data_deficiencies | relative | 5.00% | 21 | 59,469 | Project convention (CRE36.67 Category A): +5% relative when est-bal/missing-LTV > 1%, missing-macro > 1%, or kept-app restatements > 0% (no correction dates); observed dev est_bal=6,032, missing_ltv=7,351, missing_macro=0 (fallback=0); triggered by: est_bal/missing_ltv=12.36% (7,351/59,469 dev rows > 1%); restated_kept_app_fields<=0.0159% (9,163 loan-field events / 57,597,528 loans) |
| B | methodological_pooling | relative | 5.00% | 21 | 59,469 | Project convention (CRE36.67 Category B): +5% relative add-on for single pooled scorecard and calibration across 2000-2020 underwriting eras spanning pre-crisis, 2008 crisis, post-2008 tightening, and 2020 COVID relief |
| C | general_estimation_error | additive | 0.2934% | 21 | 42,251 | Project convention (CRE36.67 Category C): one-sided 95% t-interval upper bound (1.259155%) minus equal-year development train LRA (0.965760%) across 21 mature Decembers (<= 2020-12; sd=0.7795%, se=0.1701%, t_0.95=1.7247, 433 defaults / 42,251 rows; captures year-to-year cycle and within-year loan dependence) |

`pd_final` covers **186,099** performing rows: mean `pit_pd` = **0.6625%**, mean `ttc_pd` = **0.6811%**, mean `grade_pd` = **0.7401%**, mean `margin` = **0.3674%**, mean `capital_pd` = **1.1075%** (min = **0.3697%**, max = **23.1585%**).

### Downstream consumer columns (Modules 3–5)

- **Module 3 (LGD/EAD) & Module 5 (Basel IRB Capital)**: consume `pd_final.capital_pd` (`grade_pd` + `margin`, floored at `0.05%`, capped at `100%`), `pd_final.grade` (`1`–`15`), `pd_final.grade_pd`, and `pd_final.margin` for performing loans; and `rating_grades` (`grade = 'D'`, `PD = 1.0`) for defaulted/probation loans (`book_snapshots.default_status_adjusted IN ('in_default', 'in_probation')`).
- **Module 4 (IFRS 9 ECL)**: consumes `pd_final.pit_pd` (12-month current-economy PIT PD without Basel floors or margins) together with `pit_pd_model` (macroeconomic scenario coefficients and transformations for forward-looking probability-weighted ECL).
- **Grade assignment input**: `pd_final.ttc_pd` is the intermediate Step 2.4 borrower rank-order PD used to assign grades `1`–`15`.

## 7. Low-default grades (Pluto-Tasche 90% independent one-period benchmark)

These bounds treat pooled multi-year December snapshots as an independent one-period sample and are reported as a sensitivity benchmark alongside calibrated `grade_pd` and `capital_pd`.

| Grade | Pooled Dec rows | Defaults | Obs rate | Grade PD | Capital PD | Cum. rows (k..15) | Cum. defaults (k..15) | Pluto-Tasche 90% UB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6,912 | 3 | 0.0434% | 0.0694% | 0.3697% | 78,051 | 702 | 0.9443% |
| 2 | 15,301 | 8 | 0.0523% | 0.1002% | 0.4037% | 71,139 | 699 | 1.0317% |
| 3 | 8,687 | 8 | 0.0921% | 0.1441% | 0.4519% | 55,838 | 691 | 1.2996% |
| 4 | 11,024 | 16 | 0.1451% | 0.2290% | 0.5453% | 47,151 | 683 | 1.5216% |
| 11 | 393 | 16 | 4.0712% | 4.2646% | 4.9845% | 2,387 | 349 | 15.5902% |

## 8. Limitations

- **External data proxy (`CRE36.80–82`)**: Public Fannie Mae residential mortgage performance is used as a proxy for an internal bank portfolio; regulatory use requires documenting portfolio comparability with internal data as primary evidence.
- **Restated origination fields (`origination_restatements`)**: Kept application scorecard fields carry **9,163** post-delivery loan-field restatement events across **57,597,528** full-population loans without loan-level correction dates, so approval-time provenance cannot be proved from this extract alone.
- **Macroeconomic release-vintage approximation**: `economy_monthly` and `state_house_prices_monthly` are built from single-extract FRED/FHFA series with a 1-month publication lag (`t - 1m` in `loan_month_features`) rather than point-in-time initial-release vintage archives.
- **Pooled model across underwriting eras and out-of-time PIT shortfall**: One scorecard and calibration spans 2000–2020 cohorts (Category B MoC); mature out-of-time PIT PD underpredicts observed defaults by **-16.07%** overall (**-28.76%** in Decembers), while flat TTC `capital_pd` flags red during historical downturn years.
- **Incomplete 12-month follow-up window**: **56,373** performing rows after `2024-12` as of `data_cut_month = 2025-12` are scored in `pd_final` and excluded from all outcome evaluations.

## 9. Regulation cited

- **Basel Framework `CRE32.58`**: 0.05% PD floor for residential mortgage exposures.
- **Basel Framework `CRE36.67`**: Margin of conservatism for data deficiencies, methodological choices, and estimation error (Categories A/B/C are project conventions).
- **Basel Framework `CRE36.80–82`**: External data linkage and minimum 5-year historical observation period for retail PD long-run average estimation.
- **Basel Framework `CRE36.122–36.126`**: Ongoing model validation, discrimination, back-testing, stability, and governance escalation.
- **IFRS 9 `5.5.17`, `B5.5.37`, `B5.5.52`**: Unbiased probability-weighted forward-looking ECL measurement and 90-days-past-due default presumption.

## 10. Module 2 execution log (`run_log`)

| Step | Script | Checks passed / total | Warnings | Status |
| --- | --- | ---: | ---: | --- |
| 2.1 | `01_build_application_scorecard.py` | 17 / 17 | 1 | PASS (with warnings) |
| 2.2 | `02_build_behavioural_scorecard.py` | 23 / 23 | 0 | PASS |
| 2.3 | `03_build_point_in_time_pd.py` | 20 / 20 | 1 | PASS (with warnings) |
| 2.4 | `04_build_through_the_cycle_pd.py` | 13 / 13 | 0 | PASS |
| 2.5 | `05_check_calibration.py` | 21 / 21 | 2 | PASS (with warnings) |
| 2.6 | `06_build_master_rating_scale.py` | 17 / 17 | 1 | PASS (with warnings) |
| 2.7 | `07_validate_pd.py` | 17 / 17 | 8 | PASS (with warnings) |
