# Module 6: Stress Testing

Module 6 projects credit losses, the IFRS 9 allowance, RWA and the CET1 ratio of the mortgage book over five years under a severe recession of the project's own design. It then searches for the most plausible scenario that would take CET1 below its 4.5% minimum (reverse stress test). The scenario comes from US history in the data; no supervisory scenario is copied. The balance sheet, income and costs are illustrative and stated in `stress_common.py`. Framework: BCBS stress testing principles (2018, verify), CET1 minimum 4.5% (RBC20, verify) and conservation buffer 2.5% (RBC30, verify).

## Inputs from Modules 1-5

- `portfolio_rates_quarterly`, `economy_monthly`, `model_sample_pd` (Module 1/2): quarterly book default, cure, loss and prepayment rates; known-at economy; the last development (`train`) snapshot.
- `grade_backtest` (Module 2): annual defaults by grade with grade PDs, for the Vasicek factor.
- `workout_lgd` (Module 3): realised LGD by default year, for the LGD link.
- Later steps: `airb_rwa`, `ecl_by_loan`, `ifrs9_stages` (Modules 4-5) for the starting point of the projection.

## Run order

Module runner: `residential_mortgages/6_stress_testing/00_run_module_6.py` (`--from <step>` resumes part-way). All timestamps are in Indian Standard Time (`Asia/Kolkata`, columns ending `_ist`).

| Step | Script | Status | What it does |
| --- | --- | --- | --- |
| 6.1 | `scripts/01_build_satellite_models.py` | Built | Links from the economy to the default rate (quarterly ARDL), a Vasicek systematic factor per year as a challenger, and an LGD link to house prices |
| 6.2 | `scripts/02_project_five_year_stress.py` | Built | Five-year baseline and severe projection of losses, IFRS 9 allowance, A-IRB RWA and the CET1 ratio, by grade, with year-by-year CET1 reconciliation |
| 6.3 | `scripts/03_run_reverse_stress.py` | Built | Smallest scaling of the severe shock that takes the CET1 ratio below 4.5% within five years, in two scenario families, with a plausibility distance |

## How to run

```bash
.venv/bin/python residential_mortgages/6_stress_testing/00_run_module_6.py --sample   # sample database
.venv/bin/python residential_mortgages/6_stress_testing/00_run_module_6.py            # full database (run by hand)
```

## Tables

| Name | What it holds | Built by |
| --- | --- | --- |
| `stress_quarterly_data` | Per quarter (book level): performing loans, defaults, default, cure, loss and prepayment rates, empirical logit default rate, known-at unemployment, national house price index, fed funds and mortgage rate (quarter averages), their 4-quarter changes, and `split` (`thin` below 1,000 performing loans, `development` up to the last train snapshot, `test` after) | Step 6.1 |
| `stationarity_tests` | ADF statistic, p-value and verdict for each series in levels and first differences on the development quarters | Step 6.1 |
| `satellite_models` | Per model (`ardl_logit_default_rate`, `vasicek_z_single`, `lgd_link`) and term: lag, coefficient, HAC standard error, p-value, kept | Step 6.1 |
| `satellite_fit` | Per quarter: actual and fitted default rate (one quarter ahead in development, dynamic projection in test), split | Step 6.1 |
| `vasicek_factors` | Per December year: loans, defaults, default rate, development TTC PD, Z from the book rate, Z by maximum likelihood across grades, the economy over the next 12 months, fitted Z, split | Step 6.1 |
| `lgd_satellite` | Per default year: resolved episodes, EAD, EAD-weighted realised LGD, national house price growth that year, fitted LGD, split | Step 6.1 |

| `stress_scenarios` | Per scenario (`baseline`, `severe`) and quarter ahead (1-20): unemployment, house price index, 4-quarter house price growth and unemployment change, fed funds | Step 6.2 |
| `stress_projection` | Per scenario and quarter: unemployment, house price growth, quarterly and annual book default rate, default multiplier against the cut, challenger (Vasicek) annual default rate, loss LGD, EAD, losses, Stage 2 share, allowance, impairment charge, PPNR, pre-tax profit, tax, A-IRB RWA, opening and closing CET1, CET1 ratio | Step 6.2 |
| `stress_reconciliation` | Per scenario and quarter: opening CET1 + PPNR - impairment charge - tax = closing CET1, and the difference | Step 6.2 |
| `reverse_stress_search` | Per family and k on the grid 0-3 (step 0.1): minimum CET1 ratio over 20 quarters, its quarter, Mahalanobis distance, worst 4-quarter unemployment rise and house price growth, peak unemployment, house price trough against the cut | Step 6.3 |
| `reverse_stress_result` | Per family: whether CET1 breaks 4.5%, the smallest breaking k (bisection), minimum CET1 and its quarter, distance, peak unemployment, worst 4-quarter changes, house price trough, note | Step 6.3 |

## Shared helpers (`stress_common.py`)

- Constant block: CET1 minimum and buffer, opening CET1 ratio (12% of A-IRB RWA, illustrative), tax rate 21%, net interest margin (illustrative), horizon 20 quarters, the thin-quarter threshold, ADF significance, maximum lag.
- Vasicek conditional PD `p(Z) = N[(G(PD) - sqrt(R) Z) / sqrt(1 - R)]` and its inversion `Z = (G(PD) - sqrt(1 - R) G(DR)) / sqrt(R)`, plus maximum-likelihood Z across grades (binomial).
- ADF wrapper (statsmodels, constant, lag by AIC) and the empirical logit `log((d + 0.5) / (n - d + 0.5))`, which stays finite in quarters with no defaults.
- Projection engine (`scenario_paths`, `driver_frame`, `project`), shared by 6.2 and 6.3 so the reverse stress test reruns exactly the 6.2 model.
- Self-tests:
  - conditional PD at Z = 0 equals the PD only when R = 0;
  - inversion round trip within `1.1e-15`;
  - hand case PD 1%, Z = -2 -> `4.6177%`;
  - multi-grade Z recovered at -1;
  - ADF accepts seeded white noise and rejects a random walk.

## Scripts

### Step 6.1 — Satellite models (`scripts/01_build_satellite_models.py`)

1. **Quarterly data**: book-level rates from `portfolio_rates_quarterly` (occupancy splits have too few defaults on the sample: investor `31` in 25 years) and the economy from `economy_monthly` known-at values averaged to quarters. The 30-year mortgage rate is stored but not a candidate driver: it is blank in recent quarters, so it could not be projected from the cut.
2. **Stationarity**: ADF on every series in levels and first differences (development quarters). Drivers enter in change form (4-quarter changes, 4-quarter growth). The ARDL is in levels of the logit default rate with its own lag and is accepted only if its residuals are stationary.
3. **ARDL**: logit default rate on its own lag and each driver (unemployment change, house price growth, fed funds change), each absent or at lag 0-4 (216 models). All are fitted by OLS on the same development quarters; the chosen model has the lowest BIC among those whose driver coefficients carry the required sign (unemployment up -> defaults up; house prices up -> defaults down; rates up -> defaults up). HAC standard errors use 4 lags. Out of time, the model is run dynamically on its own predictions from the first test quarter.
4. **Vasicek state inversion (challenger)**: for each December year, Z from the book default rate over the next 12 months against the development TTC rate (R = `0.15`), and by maximum likelihood across grades against each grade PD. Z is regressed on the unemployment change and house price growth over the same 12 months (development years, signs enforced by dropping a wrong-signed term).
5. **LGD link**: EAD-weighted realised workout LGD (resolved episodes) by default year against national house price growth that year, weighted by episodes, development years only.

9 checks:
- the shared self-tests;
- ARDL coefficients recomputed with numpy least squares;
- kept terms carry the required signs;
- out-of-time RMSE (WARN above 50% of the development mean rate);
- ARDL residuals stationary;
- no gaps in the quarters;
- Vasicek factors reproduce every year's default rate.

```bash
.venv/bin/python residential_mortgages/6_stress_testing/scripts/01_build_satellite_models.py --sample
.venv/bin/python residential_mortgages/6_stress_testing/scripts/01_build_satellite_models.py
```

### Step 6.2 — Five-year severe projection (`scripts/02_project_five_year_stress.py`)

1. **Scenarios (20 quarters after the cut)**:
   - Severe: the project's own scenario from US history in the data. It starts at the national house price peak (`2007Q2`, found in the data), and the changes over the following 20 quarters are applied to today's levels: unemployment rises by the same points (from `4.5%` to `9.9%`); house prices follow the same path (peak-to-trough about `-21%`, annual growth down to `-10%`).
   - Baseline: unemployment and fed funds flat at the latest values; house prices grow at the development long-run rate.
2. **Projection, by grade** (performing book at the cut, Module 5 A-IRB inputs):
   - **Default rate**: the 6.1 ARDL run dynamically. Each grade's point-in-time PD is scaled by the multiplier `M = book default rate / ARDL value at the cut`.
   - **Loss LGD**: the grade's point-in-time LGD plus the LGD link's shift, `-1.04 x` the change in house price growth. It is floored at Module 3's lowest point-in-time LGD; there is no capital floor.
   - **EAD**: static balance sheet. Run-off (amortisation, prepayment, defaults) is replaced by new lending of the same mix, so EAD by grade stays at its starting value and a prepayment stress has no effect.
   - **Losses**: EAD x quarterly default probability x loss LGD.
3. **IFRS 9 allowance**: performing book x [(1 - Stage 2 share) x Stage 1 coverage + Stage 2 share x Stage 2 coverage], plus a Stage 3 balance moving with `M` x Stage 3 coverage. Stage 2 share and coverage by stage move with the annual default rate along slopes fitted on Module 4's December history (development years), anchored at today's values, so quarter 0 equals the Module 4 allowance. Impairment charge = losses + change in allowance.
4. **A-IRB RWA**: per grade, `RWA_0 x K(stressed capital PD, downturn LGD) / K(starting PD, LGD)` with the Module 5 function, plus the defaulted RWA held at its starting value. The stressed capital PD is `capital PD x M^0.38`. The capital PD moves with an elasticity of `0.38` to the point-in-time PD across development Decembers (hybrid rating philosophy), so it is not scaled one-for-one. Downturn LGD already reflects a downturn and is held.
5. **CET1**: opening CET1 = `12%` of A-IRB RWA (illustrative); each quarter adds PPNR (`0.75%` a year of the performing book: margin 1.25% less costs 0.50%, illustrative), less the impairment charge, less tax at `21%` on positive profit (no tax credit on losses). No dividends.

6 checks:
- the shared self-tests;
- CET1 reconciliation year by year (opening + PPNR - charges - tax = closing) and exact carry between quarters;
- baseline losses below severe in every year;
- RWA of the most stressed quarter recomputed with scipy;
- quarter 0 reproduces the Module 5 RWA and Module 4 allowance (within 1%);
- RWA positive and every rate, LGD, loss and allowance in range.

```bash
.venv/bin/python residential_mortgages/6_stress_testing/scripts/02_project_five_year_stress.py --sample
.venv/bin/python residential_mortgages/6_stress_testing/scripts/02_project_five_year_stress.py
```

### Step 6.3 — Reverse stress test (`scripts/03_run_reverse_stress.py`)

It searches for the most plausible scenario that takes the CET1 ratio below `4.5%` within 20 quarters, rerunning the 6.2 engine from the same starting point. There are two families of scenarios. In the joint family, the 6.2 severe shock is scaled by k: the unemployment rise times k and the house price log-change times k. In the house-prices-only family, only house prices are scaled and unemployment stays on the 6.2 severe path. k runs from 0 to 3 in steps of 0.1. Inside the first step that breaks, bisection finds the smallest k to within `0.001`, with the minimum CET1 within `0.01` points of 4.5%. Plausibility is the Mahalanobis distance of the scenario's worst 4-quarter shock (largest unemployment rise, deepest house price growth) from the joint distribution of 4-quarter changes in the development quarters; the most plausible break has the smallest distance. If even k = 3 does not break, this is reported as a WARN, not a failure. 6 checks: the shared self-tests; minimum CET1 non-increasing in k on the grid; each solution within tolerance; k = 1 equal to the 6.2 severe run quarter by quarter.

```bash
.venv/bin/python residential_mortgages/6_stress_testing/scripts/03_run_reverse_stress.py --sample
.venv/bin/python residential_mortgages/6_stress_testing/scripts/03_run_reverse_stress.py
```

## Results (sample database, data cut `2025-12`)

### Step 6.1 — Satellite models

- **Data**: `104` consecutive quarters (`2000Q1`-`2025Q4`): `8` thin (under 1,000 performing loans), `76` development (to `2020Q4`), `20` test.
- **Stationarity**: in levels on 76 development quarters, ADF does not reject a unit root for the logit default rate (p `0.32`), unemployment, its 4-quarter change or house price growth. All are stationary in first differences; the fed funds series is stationary in levels. The test has little power on a short, noisy sample. The ARDL residuals are clearly stationary (ADF `-8.56`, p `9e-14`), so the levels relationship is not spurious.
- **ARDL chosen** (BIC, signs enforced): `logit DR_t = -5.20 + 0.161 logit DR_(t-1) - 9.49 x house price growth_(t-3)`. The house price term has HAC p `2e-8`; unemployment and fed funds do not enter on the sample. In-sample R2 `0.43`. A 10-point fall in annual house price growth raises the log-odds by `0.95` three quarters later, about `2.6x` the default rate.
- **Out of time (2021-2025, dynamic)**: RMSE `0.052%` against a development mean quarterly rate of `0.173%` (30%); within the 50% limit.
- **Vasicek factors**: Z ranges from `-1.65` (2008) to `+0.60` (2000) at a development TTC PD of `1.00%`. The book and multi-grade versions agree in direction. Link: `Z = -0.49 + 5.25 x house price growth (next 12 months) - 0.004 x unemployment change`. The unemployment term has the right sign but is not significant (p `0.97`).
- **LGD link**: `LGD = 18.0% - 1.04 x house price growth in the default year` (p `2e-11`): a 10% fall in house prices adds about 10 points of LGD. Realised LGD in 2021-2025 is near zero after the house price boom, below the fitted values.
- **Execution status**: **9 of 9** checks passed, **0** warnings. Model verdict: **amber**. On the sample, unemployment does not enter the default model; the severe scenario therefore works through house prices, and sample default counts per quarter are small (0-14).
- **Outputs**: `outputs/sample/satellite_models.csv`, `outputs/sample/satellite_fit.csv`, `outputs/sample/vasicek_factors.csv`, `outputs/sample/satellite_fit.png`.

### Step 6.2 — Five-year severe projection

- **Start (December 2025)**: A-IRB RWA **$290.7m** and allowance **$2.65m**, both exactly as in Modules 5 and 4; opening CET1 **$34.9m** (12%).
- **Severe**:
  - The annual book default rate peaks at **2.46%** in quarter 10 (`5.0x` the cut level); the Vasicek challenger peaks at `1.83%`.
  - Loss LGD peaks at `20.7%`.
  - Five-year losses are **$20.1m** (`1.9%` of the book) and impairment charges **$25.5m**; the allowance peaks at **$16.7m** in quarter 10.
  - A-IRB RWA peaks at **$409.6m** (`+41%`).
  - The CET1 ratio falls to **6.85%** in quarter 10: below the 7% minimum plus buffer, above the 4.5% minimum. It ends at `11.8%` as defaults ease and PPNR rebuilds capital.
- **Baseline**: losses `$3.5m` over five years, peak default rate `0.66%`, CET1 rising to `21%` (no dividends, static balance sheet).
- **Execution status**: **8 of 8** checks passed, **0** warnings. Model verdict: **amber**. The default path runs through house prices only (unemployment did not enter the sample ARDL), the allowance link is a reduced form of Module 4, and the balance sheet and income are illustrative. On the sample, the binding constraint is the capital buffer, not the minimum.
- **Outputs**: `outputs/sample/stress_projection.csv`, `outputs/sample/cet1_path.png`.

### Step 6.3 — Reverse stress test

- **Break**: CET1 falls below 4.5% at **k = 1.202** times the 2007-2011 shock, with the minimum (`4.49%`) in quarter 10. At that k, house prices fall **25%** from the cut to the trough.
- **Most plausible**: house prices alone (distance **3.32**, with unemployment on the 6.2 path peaking at `9.9%`) rather than the joint scaling (distance `3.60`, unemployment peaking at `11.0%`). Both families break at the same k because unemployment does not enter the sample default model; only the house price shock moves CET1. The breaking scenario is a house price fall about a fifth deeper than 2007-2011, beyond anything in the data but not extreme.
- **Shape**: minimum CET1 stays at the quarter-1 level (`12.1%`) up to k = 0.3, falls through the 7% buffer level near k = 1 and reaches 0% at about k = 1.5.
- **Execution status**: **7 of 7** checks passed, **0** warnings. k = 1 reproduces the 6.2 severe CET1 path exactly. Model verdict: inherits 6.2 (**amber**); the sensitivity to unemployment will only show on the full data if unemployment enters the ARDL there.
- **Outputs**: `outputs/sample/reverse_stress_search.csv`, `outputs/sample/reverse_stress.png`.
