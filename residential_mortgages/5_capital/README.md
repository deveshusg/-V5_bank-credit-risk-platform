# Module 5: Regulatory and Economic Capital

Module 5 computes credit risk-weighted assets (RWA) for the US residential mortgage book (Fannie Mae data, 2000-2025) under three Basel approaches side by side: standardised, foundation IRB (as a benchmark) and advanced IRB. It then applies the output floor and compares regulatory capital with economic capital and RAROC. Capital is computed on every December snapshot of the book, performing and defaulted, in USD. Only the Basel framework is used (no country rules).

## Inputs from Modules 1-4

- `book_snapshots`, `capital_ltv_bands`, `implied_correlation`, `economy_monthly` (Module 1): December books with balance, occupancy, downward-only current LTV and default status; LTV band mix; the asset correlation implied by default-rate history; the fed funds rate.
- `pd_final`, `master_rating_scale` (Module 2): capital PD and rating grade per performing loan.
- `loan_lgd`, `loan_ead`, `expected_loss` (Module 3): downturn and point-in-time LGD, capital EAD, regulatory expected loss.
- `ifrs9_stages`, `ecl_by_loan` (Module 4): stage and IFRS 9 allowance per loan, used as specific provisions (Stage 3) and as eligible provisions in the EL comparison.

## Run order

Module runner: `residential_mortgages/5_capital/00_run_module_5.py` (`--from <step>` resumes part-way). All timestamps are in Indian Standard Time (`Asia/Kolkata`, columns ending `_ist`).

| Step | Script | Status | What it does |
| --- | --- | --- | --- |
| 5.1 | `scripts/01_build_standardised_rwa.py` | Built | Standardised risk weight and RWA per loan and December (whole-loan LTV tables, defaulted exposures net of specific provisions), summaries and minimum capital |
| 5.2 | `scripts/02_build_foundation_irb_rwa.py` | Built | Foundation IRB benchmark: the bank's capital PD with the supervisory LGD for residential collateral, drawn balance as EAD, retail mortgage formula |
| 5.3 | `scripts/03_build_advanced_irb_rwa.py` | Built | Advanced IRB RWA with the bank's capital PD, downturn LGD and EAD (defaulted loans: LGD in-default minus best-estimate EL); regulatory EL against IFRS 9 provisions |
| 5.4 | `scripts/04_compare_approaches_and_output_floor.py` | Built | Total RWA and capital under the three approaches per December, the 72.5% output floor, and RWA density by occupancy group, LTV band and grade |
| 5.5 | `scripts/05_build_economic_capital.py` | Built | One-factor Gaussian copula loss distribution per December, economic capital against A-IRB capital, and RAROC by grade group and occupancy |

## How to run

```bash
.venv/bin/python residential_mortgages/5_capital/00_run_module_5.py --sample   # sample database
.venv/bin/python residential_mortgages/5_capital/00_run_module_5.py            # full database (run by hand)
```

## Tables

| Name | What it holds | Built by |
| --- | --- | --- |
| `standardised_rwa` | Per December `(snapshot_month, loan_id)`: `occupancy_group`, `income_producing`, `ltv` (downward-only current LTV, %), `ltv_band`, `defaulted`, `balance`, `specific_provision` (Module 4 allowance, Stage 3 only), `exposure`, `risk_weight`, `rwa` | Step 5.1 |
| `standardised_rwa_summary` | Per December, occupancy group and LTV band: loans, defaulted loans, exposure, RWA, average risk weight | Step 5.1 |
| `firb_rwa` | Per December `(snapshot_month, loan_id)`: `grade` (`D` for defaulted), `defaulted`, `pd` (capital PD floored at 0.05%; 1 if defaulted), `ead` (drawn balance), `collateral_value`, `supervisory_lgd`, `k`, `rwa`, `expected_loss` | Step 5.2 |
| `firb_rwa_summary` | Per December and grade: loans, EAD, EAD-weighted PD and LGD*, RWA, average risk weight, expected loss | Step 5.2 |
| `airb_rwa` | Per December `(snapshot_month, loan_id)`: `defaulted`, `grade`, `pd` (capital PD floored at 0.05%; 1 if defaulted), `lgd` (downturn capital LGD floored at 5%; LGD in-default if defaulted), `lgd_best_estimate` (defaulted only), `ead` (capital EAD), `r`, `k`, `rwa`, `expected_loss` | Step 5.3 |
| `airb_rwa_summary` | Per December and grade: grade PD, loans, EAD, EAD-weighted PD and LGD, RWA, average risk weight, expected loss | Step 5.3 |
| `el_provision_comparison` | Per December: EL and eligible provisions split performing / defaulted, shortfall, excess, credit RWA, Tier 2 cap (0.6% of credit RWA), Tier 2 addition, CET1 deduction | Step 5.3 |
| `rwa_comparison` | Per December and approach (`standardised`, `foundation_irb_benchmark`, `advanced_irb`, `advanced_irb_with_output_floor`): RWA, drawn balance, RWA density, total capital minimum (8%), CET1 with buffer (7%) | Step 5.4 |
| `output_floor` | Per December: standardised and A-IRB RWA, floor amount (72.5% x standardised), floored RWA, `binding`, floor add-on, A-IRB / standardised, transitional factor (2023-2027 phase-in) and transitional floored RWA | Step 5.4 |
| `rwa_density_by_segment` | Per December, dimension (`occupancy group`, `LTV band`, `grade`) and segment: loans, balance, RWA and density under each approach, A-IRB / standardised | Step 5.4 |
| `economic_capital` | Per December and correlation case (base = implied, `0.15` sensitivity): `rho`, EL, simulated mean loss, 99.9% loss, economic capital (99.9% loss - EL), closed-form Vasicek 99.9% loss, A-IRB capital (K x EAD, performing), EC / A-IRB | Step 5.5 |
| `loss_distribution` | Latest December, per correlation case: loss at quantiles `0.5`-`0.9995` and the mean (quantile NULL) | Step 5.5 |
| `raroc_by_segment` | Latest December, per grade group (1-5, 6-10, 11-15) and occupancy group: loans, balance, interest income, funding and operating cost, EL, risk-adjusted return, allocated EC, RAROC, above the 10% hurdle | Step 5.5 |
| `capital_requirement` | Per December and approach: RWA, CET1 minimum 4.5%, Tier 1 6%, total capital 8%, conservation buffer 2.5%, CET1 plus buffer; each step replaces only its own approach rows | Step 5.1 (later steps add approaches) |

## Shared helpers (`capital_common.py`)

- One constant block with every risk weight, ratio, floor and factor and its Basel paragraph. The PD floor (`0.05%`, CRE32.58), mortgage LGD floor (`5%`, CRE32.59) and asset correlation (`0.15`, CRE31.14) are read from `regulatory_parameters.toml`.
- Retail residential mortgage capital function `K = LGD x N[(1 - R)^-0.5 x G(PD) + (R / (1 - R))^0.5 x G(0.999)] - PD x LGD` (CRE31.14; no maturity adjustment, no 1.06 factor), in Python (scipy) and as a SQL expression.
- DuckDB has no normal distribution functions. `G(p)` uses Wichura's AS241 (PPND16) rational approximation; `N(x)` uses Hart's double-precision algorithm as given by West (2005). Against scipy, `G` agrees within `1.8e-15` on a grid from `1e-12` to `1 - 1e-9`. `N` agrees within `1.1e-16` absolute everywhere and within `5e-11` relative for `-6 <= x < 0`. Past `x = -6` the relative error grows to about `1e-8`, but capital never goes there: at the PD floor the argument is about `-2.3`.
- Standardised LTV band and risk weight as SQL `CASE` expressions with a Python twin.
- Self-tests: the normal functions against scipy, a hand-worked K (PD 1%, LGD 20%: K = `0.020053`, risk weight `25.07%`), and seven hand cases of the standardised risk weight.

## Scripts

### Step 5.1 — Standardised approach RWA (`scripts/01_build_standardised_rwa.py`)

For every loan in every December book up to the data cut, it assigns the standardised risk weight for general residential real estate under the whole-loan approach and computes RWA = exposure x risk weight. Results go to `standardised_rwa` and its summary. It adds the standardised rows of `capital_requirement`. All writes and 9 checks run in one transaction:
- the 3 shared self-tests;
- 15 typed-in loans worked by hand;
- keys both ways with the December book;
- every row's risk weight and RWA recomputed in Python (hash-random 100,000 on the full data);
- the summary recomputed from source rows;
- LTV band shares against Module 1's `capital_ltv_bands`;
- minimum capital recomputed.

```bash
.venv/bin/python residential_mortgages/5_capital/scripts/01_build_standardised_rwa.py --sample
.venv/bin/python residential_mortgages/5_capital/scripts/01_build_standardised_rwa.py
```

### Step 5.2 — Foundation IRB benchmark (`scripts/02_build_foundation_irb_rwa.py`)

Basel allows only the advanced approach for retail exposures (CRE30-CRE32 (verify)). Foundation IRB is built here only as a benchmark, by user decision of 2026-12-02. For every December loan it takes the bank's capital PD (Module 2 `pd_final`, floored at `0.05%`), the supervisory LGD for a loan secured by residential real estate, and the drawn balance as EAD. It applies the retail mortgage function (R = `0.15`, no maturity adjustment), so the only difference from advanced IRB is the supervisory LGD and EAD. The corporate formula (PD-dependent correlation, maturity `2.5` years) is shown only as a sensitivity in `firb_corporate_formula_sensitivity.csv`. 9 checks: the shared self-tests, one performing and one defaulted loan worked by hand, keys both ways with the December book and `pd_final`, PD floor and LGD bounds, every K, LGD* and RWA recomputed with scipy (hash-random 100,000 on the full data), summary and capital recomputed.

```bash
.venv/bin/python residential_mortgages/5_capital/scripts/02_build_foundation_irb_rwa.py --sample
.venv/bin/python residential_mortgages/5_capital/scripts/02_build_foundation_irb_rwa.py
```

### Step 5.3 — Advanced IRB RWA (`scripts/03_build_advanced_irb_rwa.py`)

For every December loan it applies the retail residential mortgage function (R = `0.15`, CRE31.14; no maturity adjustment, no 1.06 factor) to the bank's own estimates. PD is the capital PD (`pd_final`, floored at `0.05%`, CRE32.58). LGD is the Module 3 downturn capital LGD (`loan_lgd`, floored at `5%`, CRE32.59). EAD is the Module 3 capital EAD (`loan_ead`). For defaulted loans, `K = max(0, LGD in-default - best-estimate EL)` (verify CRE31 / CRE36.87-36.89). Regulatory EL is `PD x LGD x EAD`, or `best-estimate LGD x EAD` when defaulted, and matches Module 3's `expected_loss` loan by loan. EL is then compared with the Module 4 IFRS 9 allowance as eligible provisions (CRE35 (verify)). 12 checks:
- the shared self-tests;
- one performing and one defaulted loan worked by hand;
- keys both ways with the December book, `pd_final`, `loan_lgd` and `loan_ead`;
- PD and LGD floors and bounds;
- every K, in-default LGD and RWA recomputed in Python with scipy;
- EL against Module 3;
- RWA strictly rising with PD (0.05%-25%) and with LGD on a 40 x 18 grid;
- the summary recomputed;
- the EL-provision comparison recomputed in pandas;
- capital recomputed.

```bash
.venv/bin/python residential_mortgages/5_capital/scripts/03_build_advanced_irb_rwa.py --sample
.venv/bin/python residential_mortgages/5_capital/scripts/03_build_advanced_irb_rwa.py
```

### Step 5.4 — Comparison of approaches and output floor (`scripts/04_compare_approaches_and_output_floor.py`)

It joins the three loan-level RWA tables one-to-one. Per December it computes the output floor at portfolio level: `floored RWA = max(A-IRB RWA, 72.5% x standardised RWA)` (RBC20.11). The transitional factor (50% in 2023 rising to 72.5% from 2028, RBC90 (verify)) is shown alongside. It then compares RWA density (RWA / drawn balance, one denominator for all approaches) by occupancy group, LTV band and grade. 5 checks: the three tables cover the same loans; totals tie to the 5.1-5.3 summaries and `capital_requirement`; floored RWA >= A-IRB and >= 72.5% standardised, with the add-on; hand-worked floor arithmetic (typed cases and the latest December); segment totals add to the portfolio.

```bash
.venv/bin/python residential_mortgages/5_capital/scripts/04_compare_approaches_and_output_floor.py --sample
.venv/bin/python residential_mortgages/5_capital/scripts/04_compare_approaches_and_output_floor.py
```

### Step 5.5 — Economic capital and RAROC (`scripts/05_build_economic_capital.py`)

For each December it simulates the loss of the performing book with a one-factor Gaussian copula (Vasicek). It uses `200,000` draws of the systematic factor with a fixed seed, and the same draws for every December and correlation. Inputs are aggregated by grade: loans, sum of LGD x EAD, and the loss-weighted PD, so grade EL = PD x sum(LGD x EAD) exactly. The inputs are A-IRB's (capital PD, downturn LGD, capital EAD), so economic and regulatory capital differ only in correlation and granularity. Defaults in a grade are binomial at the conditional PD, which adds the idiosyncratic (granularity) risk of a finite book; each default loses the grade's average LGD x EAD. The base correlation is Module 1's implied asset correlation net of sampling noise, with `0.15` as a sensitivity. EC = 99.9% loss - EL. RAROC = (interest - funding - operating cost - EL) / allocated EC:
- interest is note rate x balance;
- funding is the latest known fed funds rate + `1.0%`;
- operating cost is `0.25%` of balance;
- the hurdle is `10%`; all of these are illustrative constants.

EC is allocated by Euler contributions in the one-factor limit. A loan's contribution is `LGD x EAD x (p(Z at 99.9%) - PD)`, which is the IRB K at the EC correlation. These are scaled so the allocations add to the simulated EC.

8 checks:
- the shared self-tests;
- the simulated 99.9% loss with idiosyncratic risk off against the Vasicek closed form, within +-3 standard errors of the simulated factor quantile;
- simulated mean loss against sum PD x LGD x EAD within `0.5%` in every run;
- EL and A-IRB capital tied to 5.3;
- allocations adding to the total EC;
- one segment's RAROC worked by hand.

```bash
.venv/bin/python residential_mortgages/5_capital/scripts/05_build_economic_capital.py --sample
.venv/bin/python residential_mortgages/5_capital/scripts/05_build_economic_capital.py
```

## Regulation and modelling choices

- **Exposure (standardised)**: drawn balance. Fully drawn amortising mortgages have no undrawn commitments, so no credit conversion factor applies. Defaulted exposures are net of specific provisions (CRE20.89 (verify)). The specific provision is the Module 4 allowance of the Stage 3 loan; Stage 1 and 2 allowances are treated as general provisions and not netted.
- **LTV (CRE20.74 (verify))**: Basel uses the loan amount over the property value at origination, unless the value has since been revised down. Module 1's downward-only current LTV (`current_ltv_downward`) is exactly this: current balance over the lower of the origination value and the indexed value. No book row lacks an LTV.
- **Occupancy group**: owner-occupied (principal residence and second home) uses the general residential table (CRE20.82 (verify)): `20 / 25 / 30 / 40 / 50 / 70%` for LTV `<=50 / 50-60 / 60-80 / 80-90 / 90-100 / >100%`. Investor loans proxy exposures whose repayment depends materially on the property's cash flows (CRE20.85 (verify)): `30 / 35 / 45 / 60 / 75 / 105%`. This is the same split as Module 1's `capital_ltv_bands`. Band upper bounds are inclusive.
- **Eligibility (CRE20.71-20.73 (verify))**: every loan is treated as meeting the criteria for the real estate tables (finished property, legal enforceability, prudent valuation, underwriting); loans that fail them are out of scope. The loan-splitting alternative (CRE20.83 (verify)) is not used.
- **Defaulted exposures (CRE20.89-20.90 (verify))**: owner-occupied defaulted loans take `100%` net of specific provisions. Defaulted investor loans take `150%` when specific provisions are below `20%` of the outstanding amount and `100%` otherwise.
- **Foundation IRB supervisory LGD (CRE32.6, CRE32.9-32.12 (verify))**: `LGD* = 40% x E_U / E + 20% x E_S / E` with `E_S = min(C x (1 - 40%), E)`, so a loan is fully secured at 20% up to an LTV of `60%` and LGD* rises toward 40% above it. Collateral C = balance / downward-only current LTV, the same prudent value as the standardised LTV. No exposure haircut applies to a loan.
- **Defaulted loans under F-IRB**: PD `1`. With a supervisory LGD there is no separate best-estimate EL, so `K = max(0, LGD - EL best estimate) = 0` and the loss is carried by EL (`1 x LGD* x EAD`) in the EL-provision comparison (verify CRE31). RWA for defaulted loans is therefore `0` under this benchmark.
- **Advanced IRB, defaulted loans (verify CRE31, CRE36.87-36.89)**: the best-estimate EL is Module 3's point-in-time LGD (`expected_loss.pit_lgd`). Module 3 gives no downturn LGD for loans already in default. LGD in-default is therefore the same component LGD (probability of no cure x loss on sale net of costs, from Module 4's `forward_lgd_inputs`) with the property value cut by the state downturn house price fall that Module 3 used (`downturn_house_price_fall.used`, national where the state fall is small). This is the possible adverse change during the recovery period. It is floored at `5%` and is never below the best estimate.
- **EL against provisions (CRE35 (verify))**: eligible provisions are the Module 4 allowance (Stage 1-2 against performing EL, Stage 3 against defaulted EL). An excess of provisions on defaulted loans may not cover a shortfall on performing loans. A net shortfall is deducted from CET1. A net excess counts in Tier 2 up to `0.6%` of credit RWA (A-IRB RWA here).
- **Minimum capital (RBC20.1-20.2 and RBC30 (verify))**: CET1 `4.5%`, Tier 1 `6%`, total capital `8%` of RWA; capital conservation buffer `2.5%` in CET1, shown in `capital_requirement` and not in RWA.

## Results (sample database, data cut `2025-12`)

### Step 5.1 — Standardised approach RWA

- **Coverage**: `83,985` loan-December rows over `26` Decembers (`2000-12` to `2025-12`), one per December book row. Total exposure `$14.87bn`, RWA `$4.77bn`.
- **December 2025**: `4,724` loans, exposure **$1,025.7m**, RWA **$318.8m**, average risk weight **31.1%**. Owner-occupied: `$968.7m` at `30.5%`; investor: `$57.0m` at `40.3%`. The `40` defaulted loans have `$9.47m` gross, `$0.74m` specific provisions and RWA `$9.1m`. The largest band is `60-80%` LTV with `38%` of exposure.
- **Minimum capital, December 2025**: total capital (8%) **$25.5m**; CET1 including the conservation buffer (7%) **$22.3m**.
- **Through time**: the average risk weight is lowest before the crisis (`29.7%` in `2006-12`) and highest after it (`36.7%` in `2010-12`), when house price falls pushed loans into higher LTV bands.
- **Execution status**: **9 of 9** checks passed, **0** warnings. All `83,985` risk weights recomputed in Python with no difference; LTV band shares match Module 1 within `2.2e-16`. Model verdict: not applicable (rule-based). The standardised table values and paragraphs are marked (verify) until checked against the Basel text.
- **Outputs**: `outputs/sample/standardised_rwa_summary.csv`, `outputs/sample/standardised_rw_by_ltv.png`.

### Step 5.2 — Foundation IRB benchmark

- **December 2025**: `4,724` loans, EAD **$1,026.4m**, RWA **$287.2m**, average risk weight **28.0%** (standardised `31.1%`). EAD-weighted LGD* `22.5%`; `46%` of loans are fully secured at 20%. EL **$5.38m**.
- **By grade (December 2025)**: the risk weight rises from `13%` (grade 1-2, PD about `0.4%`) to `50%` (grade 8, `2.1%`) and `136%` (grade 14-15, `20-23%`); defaulted loans (`40`, `$9.5m`) carry `0` RWA and their loss sits in EL.
- **Through time**: average risk weight peaks at `35.0%` in `2008-12` and is lowest at `21.8%` in `2022-12`, following the capital PD and LTVs.
- **Corporate formula sensitivity**: the corporate formula with maturity `2.5` years gives `1.56x` the RWA of the retail mortgage function at December 2025, mostly from the maturity adjustment and the higher correlation at low PDs.
- **Execution status**: **9 of 9** checks passed, **0** warnings; all `83,985` K values recomputed with scipy with no difference above `1e-9` relative. Model verdict: benchmark only; not a permitted approach for retail.
- **Outputs**: `outputs/sample/firb_rwa_summary.csv`, `outputs/sample/firb_corporate_formula_sensitivity.csv`.

### Step 5.3 — Advanced IRB RWA

- **December 2025**: `4,724` loans, EAD **$1,050.8m** (capital EAD, above the drawn balance), RWA **$290.7m**, average risk weight **27.7%**. For comparison: F-IRB `28.0%`, standardised `31.1%`. The `40` defaulted loans hold `$9.5m` EAD and `$9.9m` RWA (risk weight `105%`; mean LGD in-default `11.8%` against best estimate `4.6%`).
- **By grade (December 2025)**: risk weight `4-14%` for grades 1-5 (`63%` of EAD), `25%` grade 6, `46-69%` grades 7-9 and `119%` grade 10. Grades 9 and 10 share the same grade PD (`3.16%`), but grade 10's downturn LGD is `46%` against `24%`. Grades 11-15 are thin (`13-49` loans each). 7 of 15 grades (1-6 and 11), holding `72%` of performing EAD, sit below the standardised average.
- **Through time**: average risk weight `56.3%` at `2011-12` (high PDs and downturn LGDs after the crisis) against `19.7%` at `2022-12`. A-IRB is far more cyclical than standardised (`29.7%`-`36.7%`).
- **EL against provisions**: shortfall in `22` of `26` Decembers. At December 2025, EL **$3.90m** against provisions **$2.65m** gives a **$1.25m** CET1 deduction. EL uses through-the-cycle PD and downturn LGD, while IFRS 9 is point in time. Provisions exceed EL only in the crisis years 2008-2010 (excess `$2.1m` in 2008, of which `$1.3m` counts in Tier 2 under the 0.6% cap).
- **Execution status**: **12 of 12** checks passed, **0** warnings. All `83,985` K values recomputed with scipy (no difference above `1e-9` relative), and EL matches Module 3 exactly. Model verdict: inherits the Module 2 PD and Module 3 LGD verdicts. The in-default LGD for defaulted loans is a proxy, stated above.
- **Outputs**: `outputs/sample/airb_rwa_summary.csv`, `outputs/sample/el_provision_comparison.csv`, `outputs/sample/airb_rw_by_grade.png`.

### Step 5.4 — Comparison of approaches and output floor

- **December 2025**: standardised **$318.8m**, F-IRB benchmark **$287.2m**, A-IRB **$290.7m** (`91%` of standardised). The floor of `$231.1m` does not bind; total capital at 8% is `$23.3m` under A-IRB against `$25.5m` standardised. Under the 2025 transitional factor (`60%`) the floor binds even less.
- **Floor binding**: in `2` of `26` Decembers, `2021-12` (A-IRB `72%` of standardised, add-on `$1.4m`) and `2022-12` (`64%`, add-on `$26.2m`). Then house price growth had cut downturn LGDs while the standardised LTV stays at the origination value (downward-only). A-IRB ranges from `64%` (2022) to `160%` (2011) of standardised. The model approach is the more cyclical one: well above standardised after the crisis, close to the floor at the peak of house prices.
- **Where models lower capital (December 2025)**: by LTV band, A-IRB is `26%` of standardised at LTV `<=50%` and `39%` at `50-60%`. It is above standardised from `80%` (`131%` at `80-90%`, `193%` at `90-100%`). The standardised tables are flatter in LTV than the downturn LGD. Investor loans: A-IRB density `17.7%` against `40.3%` standardised. Their capital PDs and LGDs are lower on this sample (lower LTVs), while the standardised approach charges the income-producing table regardless. The `>100%` LTV band (2 defaulted loans) has `0` F-IRB density because F-IRB puts defaulted loss in EL, not RWA.
- **Execution status**: **5 of 5** checks passed, **0** warnings. Model verdict: not applicable (comparison).
- **Outputs**: `outputs/sample/rwa_comparison.csv`, `outputs/sample/output_floor.csv`, `outputs/sample/rwa_density_by_segment.csv`, `outputs/sample/rwa_by_approach.png`.

### Step 5.5 — Economic capital and RAROC

- **December 2025, base correlation `0.0446`**: EL **$3.16m**, 99.9% loss **$11.50m**, economic capital **$8.34m**, which is **37%** of A-IRB capital (`$22.46m`, performing). At the Basel `0.15`, EC is `$22.76m`, `101%` of A-IRB: the IRB formula is reproduced once the correlation matches, and granularity adds about `1%`.
- **Through time**: EC / A-IRB stays between `35%` and `43%` at the implied correlation, and between `100%` and `107%` at `0.15`. The gap to regulatory capital is the correlation. The default-rate history of this book implies much less systematic risk than the `0.15` Basel sets for all mortgages; Basel's value also covers model risk and portfolios less diversified than a national Fannie Mae book.
- **RAROC (December 2025)**: every segment is below the `10%` hurdle and all but one are negative. The book's coupons (`3.5%` average on grades 1-5 owner-occupied, `5.2%` on grades 6-10) sit below the funding rate of `4.72%` (fed funds `3.72%` + `1.0%`): legacy low-rate fixed mortgages funded at today's short rate lose money before credit losses. The small allocated EC magnifies the ratios (for example `-661%` for grades 1-5 owner-occupied). Funding at the overnight rate overstates the cost for 30-year fixed loans; a matched-maturity transfer price would be more appropriate, but the data has no term rates. Only investor grades 6-10 (`5.6%` coupon) earn a positive return (`46%`).
- **Execution status**: **8 of 8** checks passed, **0** warnings. The simulated 99.9% loss without idiosyncratic risk (`$11.20m`) sits within the +-3 standard-error band around the closed form (`$11.18m`), and simulated EL is within `0.22%` of sum PD x LGD x EAD in all `52` runs. Model verdict: **amber** for EC (correlation from 25 annual default rates, wide uncertainty) and **red** for RAROC as a pricing signal until a term funding curve is available.
- **Outputs**: `outputs/sample/economic_capital.csv`, `outputs/sample/raroc_by_segment.csv`, `outputs/sample/loss_distribution.png`.
