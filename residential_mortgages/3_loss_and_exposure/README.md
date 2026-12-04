# Module 3: Loss Given Default, Exposure at Default, and Expected Loss

Module 3 builds loss given default (LGD), exposure at default (EAD), downturn LGD, and expected loss models for US residential mortgages (Fannie Mae data, 2000–2025), assessed under the Basel Framework and IFRS 9:
- **Basel capital**: downturn LGD (`CRE36.83`) subject to the 5% residential mortgage LGD floor (`CRE32.59`), combined with capital PD (`pd_final.capital_pd`) and EAD to produce expected loss compared against provisions (`CRE35`).
- **IFRS 9 12-month ECL**: point-in-time LGD and EAD without regulatory floors, paired with Module 2 `pit_pd_model` / `pit_pd` and bridged to Basel expected loss.

## Inputs from Modules 1 and 2

- `model_sample_lgd`: Closed adjusted default episodes (`cured`, `cured after modification or deferral`, `paid off`, `credit exit` excluding sales in the last 6 months) with `train` / `test` / `out_of_time` splits.
- `model_sample_ead`: Default episodes with balance 12 months before default and split (for Step 3.2).
- `default_resolutions` and `default_episodes`: Resolution categories, end months, default triggers, and months behind at default (`version = 'adjusted'`).
- `credit_exit_losses` and `modification_losses`: Realised credit exit proceeds/costs/unpaid interest estimates and modification principal forgiveness / interest-free deferred balances.
- `ltv_at_default`, `loans_clean`, `state_house_prices_monthly`, `economy_monthly`: Known-at current LTV at default, contractual note rate, occupancy, loan purpose, term, first payment month, and lagged known-at state HPI.
- `loss_development`: Cumulative loss development triangle by default year and months since default.
- Module 2 inputs (for Steps 3.3–3.4): `pd_final`, `rating_grades` / `master_rating_scale`, `pit_pd_model`.

## Run order

Module runner: `residential_mortgages/3_loss_and_exposure/00_run_module_3.py`. All timestamps are recorded in Indian Standard Time (`Asia/Kolkata`, columns ending `_ist`).

| Step | Script | Status | What it does |
| --- | --- | --- | --- |
| 3.1 | `scripts/01_build_workout_lgd.py` | Built | Computes discounted economic workout LGD (`CRE36.76`), fits the two-stage cure/severity model, and completes open defaults via chain ladder |
| 3.2 | `scripts/02_build_exposure_at_default.py` | Built | Models EAD uplift per arrears segment (`0`, `1`, `2+`) on `model_sample_ead` + `workout_lgd` and scores `loan_ead` |
| 3.3 | `scripts/03_build_downturn_lgd.py` | Built | Calibrates downturn LGD (`CRE36.83`) and applies the 5% residential mortgage LGD floor (`CRE32.59`) |
| 3.4 | `scripts/04_build_expected_loss.py` | Built | Computes Basel expected loss (`CRE35`) and IFRS 9 12-month ECL bridge on the performing and defaulted (`D`) December books |

## How to run

```bash
.venv/bin/python residential_mortgages/3_loss_and_exposure/00_run_module_3.py --sample
.venv/bin/python residential_mortgages/3_loss_and_exposure/00_run_module_3.py
```

## Tables

| Name | What it holds | Built by |
| --- | --- | --- |
| `workout_lgd` | Per closed episode in `model_sample_lgd`: split, resolution, EAD, discounted recoveries and costs, clipped and unclipped realised LGD (`CRE36.76`), note-rate +5pp sensitivity, gain flag, missing-proceeds flag, and open flag | Step 3.1 |
| `lgd_model_terms` | Stage 1 (`P(cure)` Logit) and Stage 2 (`Severity \| no cure` Binomial GLM) selection ledger with coefficients, loan-clustered standard errors, p-values, kept flags, and drop reasons | Step 3.1 |
| `lgd_predictions` | Episode-level predicted `p_cure`, `severity_given_no_cure`, `mean_cure_lgd`, and combined `predicted_lgd` alongside realised LGD and 36-month maturity flag | Step 3.1 |
| `open_workout_development` | Default-year chain-ladder development factors (from development years only), CDFs, and expected ultimate loss rates (Chain-Ladder and Bornhuetter-Ferguson) for open workout cases | Step 3.1 |
| `ead_factors` | Per arrears segment (`0`, `1`, `2+` months behind 12 months before default): development train episode/loan counts, mean realised EAD ratio, 95% loan-bootstrap interval, capital uplift (`max(1, mean_ratio)`), standard deviation, and quantiles | Step 3.2 |
| `loan_ead` | Performing book snapshot EAD (`snapshot_month`, `loan_id`, `balance`, `segment`, `capital_ead`, `ifrs9_ead`) up to `data_cut_month` | Step 3.2 |
| `downturn_house_price_fall` | Peak-to-trough known-at HPI fall per state and `US` over `2000–2025` (`peak_period`, `trough_period`, `fall`, conservative `used = max(state, US)`, `national_fallback_applied`) | Step 3.3 |
| `lgd_components` | Development-train closed credit-exit medians (`forced_sale_discount`, `costs_over_ead`) by occupancy and pooled (`>= 30` exits per occupancy gate) plus the `5%` Basel LGD floor (`CRE32.59`) | Step 3.3 |
| `loan_lgd` | Performing December and latest-month component LGD (`capital_lgd`, unfloored `pit_lgd`, `downturn_lgd_before_floor`, `floored` flag, cure probabilities, property values, HPI falls, and EADs) | Step 3.3 |
| `expected_loss` | Per-loan December Basel regulatory EL and IFRS 9 12-month ECL proxy across performing (`1`–`15`) and defaulted (`D`) loans (`snapshot_month`, `loan_id`, `grade`, `is_defaulted`, `balance`, `note_rate`, `discount_factor`, `capital_pd`, `pit_pd`, `capital_lgd`, `pit_lgd`, `capital_ead`, `ifrs9_ead`, `regulatory_el`, `ifrs9_ecl_proxy`) | Step 3.4 |
| `el_ecl_bridge` | Ordered December waterfall reconciling Basel regulatory EL to IFRS 9 12-month ECL proxy (`PD: capital -> PIT`, `LGD: capital -> PIT`, `EAD: capital -> IFRS 9`, `Discounting 6m`) | Step 3.4 |
| `el_summary` | Portfolio (`grade = 'ALL'`) and grade-level (`1`–`15`, `D`) December summary of loan counts, EADs, regulatory EL, EL rate, IFRS 9 ECL proxy, ECL rate, and `ECL - EL` shortfall/excess (`CRE35.8–35.9 (verify)`) | Step 3.4 |

## Scripts

### Step 3.1 — Build workout LGD (`scripts/01_build_workout_lgd.py`)

Computes discounted economic loss (`CRE36.76`) on every episode in `model_sample_lgd`, completes unresolved episodes at the portfolio level via chain ladder on `loss_development`, fits the two-stage cure (`Logit`) and severity (`GLM Binomial`) models on development `train` episodes with loan-clustered standard errors, runs 7 independent verification and back-test checks inside one transaction, logs to `run_log`, and exports CSVs and `workout_lgd_by_year.png`.

```bash
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/01_build_workout_lgd.py --sample
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/01_build_workout_lgd.py
```

### Step 3.2 — Exposure at default (`scripts/02_build_exposure_at_default.py`)

Estimates the EAD ratio `(balance_at_default + unpaid_interest) / balance_12m_before` on development `train` episodes from `model_sample_ead` joined to `workout_lgd` and 12-month-prior arrears in `loan_months_clean`, models a constant uplift per segment (`0`, `1`, `2+` months behind) with 400-draw loan-clustered bootstrap 95% intervals, scores `capital_ead = balance * max(1, mean_ratio)` (never below drawn balance) and unfloored `ifrs9_ead = balance * mean_ratio` across all performing `book_snapshots` rows in SQL, runs 14 independent checks and mature segment back-tests (`WARN` outside 2%) inside one transaction, logs to `run_log`, and exports CSVs and `ead_ratio_distribution.png`.

```bash
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/02_build_exposure_at_default.py --sample
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/02_build_exposure_at_default.py
```

### Step 3.3 — Downturn and component LGD (`scripts/03_build_downturn_lgd.py`)

Derives per-state peak-to-trough known-at HPI falls (`downturn_house_price_fall`, conservatively floored at the national `US` fall), estimates development `train` closed credit-exit medians for forced-sale discount and costs over balance (`lgd_components`, pooled when any occupancy group has fewer than 30 exits), applies Step 3.1's Stage 1 cure model (`P(no cure)` at current LTV for PIT and at stressed LTV without temporary pandemic relief for Basel downturn) alongside Step 3.2's `loan_ead` across all December performing books and the latest snapshot month in DuckDB SQL (`loan_lgd`), enforces the 5% mortgage LGD floor (`CRE32.59`) on `capital_lgd` while keeping `pit_lgd` unfloored and unstressed, validates 10 checks (including second-way HPI self-join recompute, raw cash-flow component recompute, full-sample Python source recompute, and `CRE36.83` downturn vs long-run average and worst 3-year checks) inside one transaction, logs to `run_log`, and exports CSVs and `lgd_capital_vs_pit.png`.

```bash
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/03_build_downturn_lgd.py --sample
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/03_build_downturn_lgd.py
```

### Step 3.4 — Expected loss and IFRS 9 12-month ECL bridge (`scripts/04_build_expected_loss.py`)

Computes Basel regulatory expected loss (`capital_pd * capital_lgd * capital_ead`) across every performing December loan (`pd_final` × `loan_lgd` × `loan_ead`) and defaulted grade `D` loans (`PD = 1.0`, best-estimate `pit_lgd`, drawn balance EAD per `CRE35 (verify)`), computes an IFRS 9 12-month ECL proxy (`pit_pd * pit_lgd * ifrs9_ead` discounted 6 months at `note_rate / 1200`; staging and lifetime ECL are deferred to Module 4), decomposes the December difference `EL -> ECL` in the fixed order `PD -> LGD -> EAD -> Discounting` (`el_ecl_bridge`), compares ECL proxy minus EL as provision excess or shortfall (`CRE35.8–35.9 (verify)`), aggregates grade and portfolio summaries (`el_summary`), validates 9 independent SQL, Python, key-parity, and additivity checks inside one transaction, logs to `run_log`, and exports CSVs and `el_ecl_bridge.png`.

```bash
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/04_build_expected_loss.py --sample
.venv/bin/python residential_mortgages/3_loss_and_exposure/scripts/04_build_expected_loss.py
```

## Regulatory framework used

- **Economic loss (`CRE36.76`)**: Workout LGD reflects economic loss including material discount effects (contractual note rate from default month to disposition/cure month) and direct/indirect workout costs.
- **Downturn LGD (`CRE36.83`)**: Component downturn LGD applies each state's worst 2000–2025 peak-to-trough known-at HPI fall (floored at the national `US` fall) to both collateral recovery and `P(no cure)` without temporary pandemic relief, and is checked against both the long-run average realised LGD and the worst 3 consecutive default years.
- **LGD floor (`CRE32.59`)**: 5% LGD floor for residential mortgages (from `regulatory_parameters.toml`), applied to `capital_lgd` in Step 3.3 while `pit_lgd` stays unfloored for IFRS 9.
- **Expected loss vs provisions (`CRE35`, `CRE35.8–35.9 (verify)`) and IFRS 9 12-month ECL**: Performing loans carry `capital_pd * capital_lgd * capital_ead`; defaulted (`D`) loans carry `PD = 1.0` and best-estimate LGD (`pit_lgd`) × drawn balance (`CRE35 (verify)`). The IFRS 9 12-month ECL proxy uses unfloored point-in-time PD/LGD/EAD discounted half a year at the contractual note rate (simplification ahead of Module 4 staging and lifetime ECL), compared against regulatory EL per December (`CRE35.8–35.9 (verify)`).

## Results (sample database, data cut `2025-12`)

### Step 3.1 — Workout LGD

- **Regulatory reference**: Basel Framework `CRE36.76` (economic loss including material discount effects and direct/indirect workout costs).
- **Economic loss definitions**:
  - **EAD at default**: `balance_at_default + unpaid_interest`, using `credit_exit_losses.unpaid_interest_estimate` where present (all 230 credit exits) and `months_behind_at_default * note_rate / 1200 * balance_at_default` otherwise.
  - **Credit exits (230 episodes)**: `1 - PV(total_proceeds - total_costs) / EAD`, discounted from `default_month` to disposition/exit month over whole months at the contractual `note_rate` (`note_rate / 1200` monthly); **5** credit exits with `proceeds_missing = TRUE` (`net_sales_proceeds` blank) are kept in `workout_lgd` and excluded from model fitting (**WARN**). Note sales (`exit_code = '15'`) are included identically to other credit exits.
  - **Cures and payoffs (442 episodes)**: `cured` (171) and `paid off` (81) have `LGD = 0`; `cured after modification or deferral` (190) uses `(principal_forgiven + interest_free_balance * (1 - (1 + r_m)^(-T_rem))) / (1 + r_m)^months_to_cure / EAD`, yielding development train `mean_cure_lgd = 0.0041` (`0.41%`).
  - **Portfolio averages across `model_sample_lgd` (672 closed episodes)**: mean realised LGD (clipped `[0, 1]`) = **14.87%** (**16.51%** under `+5pp` discount-rate sensitivity, `+1.64pp` delta); **2** gain episodes (`realised_lgd_unclipped < 0`). Excluded from `model_sample_lgd`: **40** `unresolved` episodes, **22** `other exit`, and **1** recent sale (`<= 6m` before cut).
- **Open-case completion (`open_workout_development`)**: Development-period (`<= 2020`) annual cumulative chain-ladder factors run from `2.8945` (`dev_year 1->2`, `CDF = 5.5093`) down to `1.0000` by `dev_year 12+`. Across the **40** unresolved episodes (`$9.28M` open balance across 2019–2025), Bornhuetter-Ferguson completion (using closed development prior loss rate) gives an expected open-case ultimate loss rate of **20.4%**.
- **Two-stage model (fit on 435 development `train` episodes / 369 loans, `default_month <= 2021-11`, excluding missing proceeds)**:
  - **Stage 1 (`P(cure)` Logit, loan-clustered SEs)**: kept **2** drivers — `ltv_ratio` (`-2.7811`, `SE = 0.5053`, `p = 3.71e-08`) and `era_pandemic` (`+1.9416`, `SE = 0.6143`, `p = 0.0016`); `months_behind_at_default` dropped for non-convergence/separation, remaining candidates dropped for `p > 0.05`.
  - **Stage 2 (`Severity | no cure` Binomial GLM, 156 train credit exits)**: `ltv_ratio` dropped for wrong sign on the 156-row sample (`-0.5677`, `p = 0.217`), and `hpi_chg_12m` (`-1.5814`, `p = 0.141`), `occ_I` (`p = 0.395`), and `occ_S` (`p = 0.082`) dropped for `p > 0.05`, leaving intercept-only (`-0.2597`, `SE = 0.0936`, implied mean exit severity `43.54%`) (**WARN** on sample; full DB requires `>= 2` Stage 2 drivers).
- **Mature closed back-test (`default_month <= 2022-12`, 36-month workout window; 52 immature 2023–2025 OOT episodes excluded from judgement)**:
  - `test_mature` (`161` episodes / `143` loans): predicted **16.16%** vs realised **17.60%** (`diff = -1.44pp` `[-4.74pp, +2.34pp]`, `-8.2%` rel -> **PASS**), Spearman = **0.5055** `[0.3598, 0.6108]`, cure AUC = **0.7693** `[0.6924, 0.8389]` (**PASS**).
  - `out_of_time_mature` (`19` episodes / `19` loans): predicted **11.57%** vs realised **2.36%** (`diff = +9.21pp` `[+6.12pp, +11.81pp]`, `+390.2%` rel -> **WARN**), Spearman = **0.2336** `[-0.1730, 0.6347]`, cure AUC = **0.7353** `[0.3125, 1.0000]` (**PASS**).
- **Execution status vs model verdict**: Script execution passed **13 of 13** checks with **3** warnings (`missing_proceeds_excluded_from_fit`, `stage2_minimum_drivers` on small sample, `backtest_calibration_out_of_time_mature`). Separate model-assessment status: `stage1` cure discrimination is **green** (`AUC = 0.769` test / `0.735` mature OOT), while `stage2` severity heterogeneity and OOT calibration are **amber** on the 17k-loan sample pending full-database fitting.
- **Outputs**: `outputs/sample/workout_lgd_by_year.csv`, `outputs/sample/lgd_model_terms.csv`, `outputs/sample/lgd_backtest.csv`, `outputs/sample/open_workout_development.csv`, `outputs/sample/workout_lgd_by_year.png`.

### Step 3.2 — Exposure at default

- **Regulatory reference**: Mortgages have no undrawn facility limit, so there is no credit conversion factor; EAD equals drawn balance plus unpaid interest accrued by default (consistent with `CRE36.76` economic exposure/loss and Basel EAD floor at current balance `(verify)`), while IFRS 9 12-month EAD uses point-in-time expected exposure allowing amortisation without a balance floor.
- **Development train distribution (`409` closed episodes / `349` loans, `default_month <= 2021-11`; `60` `model_sample_ead` episodes absent from closed `workout_lgd` — `38` `still_in_default`, `22` `other_exit` — excluded)**:
  - **Overall**: mean = **1.0236**, median = **1.0050** (P05–P95 `[0.952, 1.136]`).
  - **Segment `0` behind (`315` rows / `287` loans)**: mean = **1.0240** (`95%` loan-bootstrap CI `[1.0177, 1.0318]`), `capital_uplift` = **1.0240**, P05 = `0.9594`, median = `1.0051`, P95 = `1.1357`.
  - **Segment `1` behind (`59` rows / `56` loans)**: mean = **1.0122** (`95%` loan-bootstrap CI `[0.9949, 1.0312]`), `capital_uplift` = **1.0122**, P05 = `0.9195`, median = `1.0031`, P95 = `1.1190`.
  - **Segment `2+` behind (`35` rows / `33` loans)**: mean = **1.0389** (`95%` loan-bootstrap CI `[1.0185, 1.0609]`), `capital_uplift` = **1.0389**, P05 = `0.9652`, median = `1.0262`, P95 = `1.1829`.
- **Performing book (`loan_ead`, `186,099` rows matching performing `book_snapshots` two-ways)**: total drawn balance = **$37,134,525,670**, total `capital_ead` = **$38,024,371,417** (`+2.40%` uplift; Segment `0`: `183,907` rows, Segment `1`: `1,768` rows, Segment `2+`: `424` rows), total `ifrs9_ead` = **$38,024,371,417** (equal to `capital_ead` on sample because all three segment means exceed `1.0`; amortisation remains unfloored whenever a full-DB segment mean is below `1.0`).
- **Mature closed back-test (`default_month <= 2022-12`, 36-month maturity; `51` immature 2023–2025 closed OOT episodes excluded from judgement, mean ratio `0.9846`)**:
  - `test_mature` (`157` episodes / `139` loans): overall predicted **1.0232** vs realised **1.0290** (`-0.56%` rel -> **PASS**); Segment `0` `1.0240` vs `1.0321` (`-0.79%`), Segment `1` `1.0122` vs `1.0121` (`+0.01%`), Segment `2+` `1.0389` vs `1.0326` (`+0.61%`) — all **PASS** within 2%.
  - `out_of_time_mature` (`18` episodes / `18` loans): overall predicted **1.0247** vs realised **1.0200** (`+0.46%` rel -> **PASS**); Segment `0` `1.0240` vs `1.0152` (`+0.87%`), Segment `1` `1.0122` vs `1.0186` (`-0.62%`), Segment `2+` `1.0389` vs `1.0335` (`+0.53%`) — all **PASS** within 2%.
- **Execution status vs model verdict**: Script execution passed **14 of 14** checks with **0** warnings (`ead_factors` recomputed independently from Module 1 raw tables within `4.34e-16` max rel diff; `loan_ead` recomputed within `0.00e+00` in Python and `8.51e-15` in SQL). Separate model-assessment status: **green** across all three segments in both mature test and mature out-of-time back-tests (all within `±1%`, inside the `±2%` gate).
- **Outputs**: `outputs/sample/ead_factors.csv`, `outputs/sample/ead_backtest.csv`, `outputs/sample/ead_ratio_distribution.png`.

### Step 3.3 — Downturn and component LGD

- **Regulatory reference**: Basel Framework `CRE36.83` (downturn LGD reflecting severe economic conditions) and `CRE32.59` (`5%` residential mortgage LGD floor from `regulatory_parameters.toml`); IFRS 9 12-month LGD uses current known-at property values without downturn stress or regulatory floors.
- **Peak-to-trough known-at HPI falls (`downturn_house_price_fall`, 52 places over `2000–2025`)**: National `US` fall = **20.94%** (`2007-05` to `2011-08`), state falls range from **3.17%** (`SD`) to **59.36%** (`NV`, `2006-05` to `2012-02`); **33** states with falls below `20.94%` (and territories `'PR'`, `'VI'`) take the `20.94%` national floor (`used = max(state_fall, US_fall)`).
- **Development component medians (`lgd_components`, closed `train` credit exits)**: `forced_sale_discount` = **41.94%** (`149` property-sale exits) and `costs_over_ead` = **10.59%** (`156` exits); both fall back to **pooled** on the sample because `investor` (`13`) and `second home` (`3`) have fewer than `30` exits (`>= 30` per occupancy uses occupancy medians on full).
- **Cure-model assumption (`P(no cure)`)**: Performing loans do not have an observed default LTV; `pit_lgd` evaluates Step 3.1's Stage 1 cure model at current `current_ltv_known` and snapshot era (assuming a default occurring today cures at its current-LTV odds), whereas `downturn_lgd_before_floor` evaluates `P(no cure)` at stressed LTV `current_ltv_known / (1 - downturn_hpi_fall)` with `era_pandemic = 0` so temporary 2020–2021 COVID moratoria relief does not depress Basel downturn LGD.
- **Performing December books + latest snapshot (`loan_lgd`, `82,774` rows across `26` snapshots up to `2025-12-01`)**:
  - **Portfolio means**: `downturn_lgd_before_floor` = **17.90%**, `capital_lgd` = **19.40%** (**34.2%** / `28,281` rows floored at `5%`), `pit_lgd` = **5.63%**.
  - **Latest book (`2025-12-01`, `4,684` loans)**: `downturn_lgd_before_floor` = **10.94%**, `capital_lgd` = **13.47%** (**56.0%** floored at `5%`), `pit_lgd` = **3.09%** (reflecting lower `41.3%` current LTVs after post-2012 house price appreciation).
- **Downturn benchmark checks (`CRE36.83`)**: Portfolio mean `downturn_lgd_before_floor` (**17.90%**) exceeds the mature closed `workout_lgd` long-run average (**15.91%**, **PASS**), and is below the worst 3 consecutive default years' realised LGD (**2007–2009**, `n = 158`, **24.21%** -> **WARN**; during 2008–2011 snapshots, `capital_lgd` reached `23.4%–28.2%`, while post-2012 home-price appreciation lowered current LTVs across recent Decembers).
- **Execution status vs model verdict**: Script execution passed **10 of 10** checks with **1** warning (`downturn_lgd_vs_worst_3yr_realised`; `82,774`-row Python source recompute max diff `1.67e-16`, SQL snapshot recompute max rel diff `6.54e-14`, HPI self-join max rel diff `0.00e+00`). Separate model-assessment status: **amber** on the portfolio-wide comparison to `2007–2009` because recent low-LTV books pull the all-December average below the `24.21%` crisis peak, while passing the long-run average floor (`17.90% >= 15.91%`).
- **Outputs**: `outputs/sample/downturn_house_price_fall.csv`, `outputs/sample/downturn_lgd_by_year.csv`, `outputs/sample/lgd_capital_vs_pit.png`.

### Step 3.4 — Expected loss and IFRS 9 12-month ECL bridge

- **Regulatory reference**: Basel Framework `CRE35` / `CRE35.8–35.9 (verify)` (expected loss vs eligible provisions shortfall/excess, and best-estimate LGD with `PD = 1.0` for defaulted grade `D` loans), `CRE36.83` (downturn LGD), `CRE32.59` (5% LGD floor), and IFRS 9 12-month ECL proxy using unfloored point-in-time inputs discounted half a year at `note_rate / 1200` (staging and lifetime ECL are Module 4).
- **December population (`expected_loss`, `83,985` rows across `26` Decembers `2000-12` to `2025-12`)**: **82,774** performing rows (`1`–`15`, exact two-way match to `pd_final`, `loan_lgd`, and `loan_ead`) plus **1,211** defaulted/probation rows (`grade = 'D'`, exact match to `rating_grades` and `book_snapshots`).
- **Cumulative 26-December totals**: `capital_ead` = **$15,247,851,123**, `ifrs9_ead` = **$15,247,851,123**, `regulatory_el` = **$83,218,486** (`$53,542,566` performing + `$29,675,920` grade `D`), `ifrs9_ecl_proxy` = **$44,614,228** (`$15,700,606` performing + `$28,913,622` grade `D`), cumulative `ECL - EL` = **-$38,604,259** (shortfall).
- **Latest December (`2025-12-01`, `4,724` loans: `4,684` performing + `40` grade `D`)**:
  - `regulatory_el` = **$3,900,836** (`0.3712%` of `$1,050,788,623` `capital_ead`; `$3,156,136` performing + `$744,700` grade `D`).
  - `ifrs9_ecl_proxy` = **$1,413,249** (`0.1345%` of `$1,050,788,623` `ifrs9_ead`; `$690,651` performing + `$722,597` grade `D`).
  - **Ordered bridge (`EL -> ECL`)**:
    1. `PD (capital -> PIT)`: **-$855,117** (`-21.9%` of regulatory EL)
    2. `LGD (capital -> PIT)`: **-$1,589,306** (`-40.7%`)
    3. `EAD (capital -> IFRS 9)`: **$0** (`0.0%`, equal on sample because all three EAD segment means exceed `1.0`)
    4. `Discounting (6m note rate)`: **-$43,165** (`-1.1%`)
    - Sum of steps = **-$2,487,588**, reconciling `regulatory_el` (`$3,900,836`) to `ifrs9_ecl_proxy` (`$1,413,249`) with residual `<= 1.58e-08` across all 26 Decembers.
- **EL vs provisions (`CRE35.8–35.9 (verify)`)**: `ECL proxy - EL` is negative (**shortfall**) in every December (`-$2,487,588` or `-63.8%` in `2025-12-01`; narrowest in `2008-12` at `-$534,628` when PIT PD/LGD surged during the housing crash). The shortfall arises because Basel regulatory EL applies through-the-cycle grade PD with Margin of Conservatism, downturn HPI-stressed LGD with the 5% mortgage floor, and no discounting, whereas the IFRS 9 proxy uses lower point-in-time post-appreciation PD/LGD without regulatory floors plus 6-month discounting (and excludes Stage 2/3 lifetime ECL, which Module 4 adds).
- **Execution status vs model verdict**: Script execution passed **9 of 9** checks with **0** warnings (`expected_loss_sql_recompute` max rel diff `3.40e-15`, `expected_loss_python_recompute` over all `83,985` rows max abs diff `1.46e-11`, `el_summary_grade_totals_match_portfolio` max rel diff `1.63e-14`). No new statistical model is fitted in Step 3.4; reconciliation status is **green** with Module 4 lifetime staging noted as the structural driver of the `ECL - EL` gap.
- **Outputs**: `outputs/sample/expected_loss_by_december.csv`, `outputs/sample/el_ecl_bridge.csv`, `outputs/sample/el_ecl_bridge.png`.
