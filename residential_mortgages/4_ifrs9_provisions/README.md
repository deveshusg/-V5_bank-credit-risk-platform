# Module 4: IFRS 9 Expected Credit Loss Provisions

Module 4 computes IFRS 9 staged, forward-looking, probability-weighted expected credit loss (ECL) provisions and their monthly movement waterfall for US residential mortgages (Fannie Mae data, 2000–2025). Stage 1 exposures receive 12-month ECL (`5.5.5`) and Stage 2 and Stage 3 exposures receive lifetime ECL (`5.5.3`), discounted at the contractual note rate as the effective interest rate (EIR) proxy without Basel regulatory PD/LGD floors or downturn adjustments (`5.5.17`).

## Inputs from Modules 1, 2, and 3

- `book_snapshots`: Open loans at every December (`2000-12` to `2023-12`) and the trailing 24 monthly snapshots (`2024-01` to `2025-12`), with `balance`, `note_rate`, `remaining_term`, `months_on_book`, `months_behind`, `default_status_adjusted`, `forbearance_plan`, and `outcome_12m`.
- `loan_month_features`: One-month-lagged behavioural indicators (`ever_forbearance_12m`, `payment_deferral_12m`, `ever_modified`, `months_since_last_arrears`) and known-at macro features.
- `default_episodes`: Adjusted default episodes (`version = 'adjusted'`) providing `cure_month` and `end_reason = 'cured'` for Stage 3 cure probation.
- `pit_pd` and `pit_pd_model` (Module 2): Loan-level 12-month point-in-time PD (`pit_pd`) and macro-linked logistic parameters (`state_hpi_change_12m`).
- `monthly_hazards`, `competing_risk_curves`, `prepayment_speeds`, `economy_monthly`, `state_house_prices_monthly`, `model_sample_pd` (Module 1): Used in Steps 4.2–4.5 for hazard term structures, competing-risk prepayments, macro scenarios, and mature back-testing.
- `loan_lgd`, `loan_ead`, `workout_lgd`, `expected_loss` (Module 3): Used in Steps 4.3–4.5 for forward-looking PIT LGD/EAD and regulatory EL vs IFRS 9 ECL reconciliation.

## Run order

Module runner: `residential_mortgages/4_ifrs9_provisions/00_run_module_4.py`. All timestamps are recorded in Indian Standard Time (`Asia/Kolkata`, columns ending `_ist`).

| Step | Script | Status | What it does |
| --- | --- | --- | --- |
| 4.1 | `scripts/01_build_staging.py` | Built | Assigns IFRS 9 Stage 1/2/3, reason codes, and probation across all `book_snapshots`, builds stage summaries and annual/monthly transitions, and checks SICR diagnostics |
| 4.2 | `scripts/02_build_lifetime_pd.py` | Built | Fits development-period default and prepayment hazards by months on book, scales each loan's default hazard to its 12-month PIT PD, and projects competing-risk 12-month and lifetime PDs |
| 4.3 | `scripts/03_build_forward_lgd_ead.py` | Built | Builds the three weighted national scenarios (house prices, unemployment) and, per staged loan, the inputs of the forward point-in-time LGD and scheduled amortising EAD that 4.4 projects |
| 4.4 | `scripts/04_build_scenario_ecl.py` | Built | Probability-weighted loss allowance per loan and snapshot: 12-month ECL for Stage 1, lifetime ECL for Stages 2 and 3, discounted at the note rate, with scenario and stage summaries |
| 4.5 | `scripts/05_build_movement_waterfall.py` | Built | Splits the movement of the loss allowance between consecutive month-ends and consecutive Decembers into new loans, derecognitions, write-offs, stage transfers, unwind of discount and changes in risk parameters, by stage |

## How to run

```bash
.venv/bin/python residential_mortgages/4_ifrs9_provisions/00_run_module_4.py --sample   # sample database
.venv/bin/python residential_mortgages/4_ifrs9_provisions/00_run_module_4.py            # full database (run by hand)
```

## Tables

| Name | What it holds | Built by |
| --- | --- | --- |
| `ifrs9_stages` | Per `(snapshot_month, loan_id)` in `book_snapshots` up to `data_cut_month`: `stage` (`1`, `2`, `3`), canonical `stage_reason`, boolean flags (`reason_quantitative`, `reason_qualitative`, `reason_backstop`, `reason_default`, `reason_probation`), `pd_now`, `pd_orig` (first `pit_pd` snapshot for the loan), `pd_reference` (`pd_orig` aged to today's months on book), `pd_ratio` and `pd_increase` (both against `pd_reference`), and `balance` | Step 4.1 |
| `sicr_seasoning_profile` | Per months on book `0`-`12`: performing rows, mean log-odds of `pit_pd`, and `seasoning_logit` (shift from age `0`, never falling with age; ages under `100` rows carry the previous value) | Step 4.1 |
| `stage_summary` | Per `(snapshot_month, stage)` (`1`, `2`, `3` zero-filled): `loans`, `balance`, `loan_share`, and `balance_share` | Step 4.1 |
| `stage_transition` | Stage migration counts, `from_balance`, `to_balance`, and `from_stage_share` across both `cadence = 'monthly'` (consecutive 1-month snapshots) and `cadence = 'annual'` (consecutive December snapshots), with `from_stage = 'new'` for originations/entries and `to_stage = 'exited'` for derecognitions | Step 4.1 |

| `lifetime_pd_curve` | Per hazard `segment` and `months_on_book` (`0`-`720`): development at-risk loans, first defaults, full payoffs, raw rates, the +-6-month window at-risk count, `carried_forward` flag, and smoothed `default_hazard` / `prepayment_hazard` | Step 4.2 |
| `loan_pd_multiplier` | Per performing (Stage 1/2) `(snapshot_month, loan_id)`: `segment`, `months_on_book`, `pit_pd_12m`, `baseline_12m_pd` at the loan's age, solved `multiplier`, `multiplier_capped`, `newton_steps`, `final_residual` | Step 4.2 |
| `lifetime_pd` | Per staged `(snapshot_month, loan_id)` (same keys as `ifrs9_stages`): `stage`, `segment`, `months_on_book`, `expected_life_months` (and `life_from_original_term`), `pit_pd_12m`, `calibrated_12m_pd`, `pd_12m`, `cumulative_pd_24m`, `cumulative_pd_36m`, `lifetime_pd`, `lifetime_prepayment`, `smallest_marginal_pd`; Stage 3 = PD `1` | Step 4.2 |
| `ecl_scenarios` | Per `scenario` (`base`, `upside`, `downside`) and `months_ahead` (`0`-`360`): national `hpi_factor` vs the data cut, `unemployment_change` and `unemployment_level`, and `weight` (`0.50` / `0.25` / `0.25`) | Step 4.3 |
| `forward_lgd_inputs` | Per staged `(snapshot_month, loan_id)`: `stage`, `property_value_now` (known-at indexed value), `p_no_cure` (Module 3 cure model, point in time), `forced_sale_discount`, `costs_over_ead` (`lgd_components`), `ead_now`, and `pit_lgd_now` (no floor) | Step 4.3 |
| `forward_ead_inputs` | Per staged `(snapshot_month, loan_id)`: `stage`, `balance`, `note_rate`, `remaining_term` (`term_from_original` when the servicer's remaining term is blank), and `ead_ratio` (IFRS 9 EAD / balance from `loan_ead`; `1` for Stage 3) | Step 4.3 |
| `ecl_by_loan` | Per staged `(snapshot_month, loan_id)`: `stage`, `gross_carrying_amount`, `ead_now`, scenario 12-month PDs (`pd_12m_base/upside/downside`), 12-month and lifetime ECL per scenario, the stage-appropriate `ecl_base` / `ecl_upside` / `ecl_downside`, `ecl_weighted` (the allowance), weighted 12-month and lifetime ECL, and `nonlinearity` (= weighted - base) | Step 4.4 |
| `ecl_summary` | Per `(snapshot_month, stage)`: loans, gross carrying amount, weighted ECL, and coverage ratio (ECL / gross carrying amount) | Step 4.4 |
| `ecl_scenario_summary` | Per `(snapshot_month, scenario)` (`base`, `upside`, `downside`, `weighted`): weight, total ECL and ECL by stage, each scenario taken alone | Step 4.4 |
| `allowance_movement` | Per `(cadence, opening_month, closing_month, stage)` (`1`, `2`, `3`, `total`) and `cause` (in waterfall order `cause_order`): `amount` and `loans` | Step 4.5 |
| `allowance_movement_summary` | Per pair and stage: opening allowance, total movement, closing allowance (both from `ecl_by_loan`) and `residual` (= 0 when the waterfall reconciles) | Step 4.5 |

## Scripts

### Step 4.1 — IFRS 9 Staging (`scripts/01_build_staging.py`)

Stages every loan in every snapshot of `book_snapshots` up to `data_cut_month` (`stage_ifrs9_stages` and `stage_stage_transition` staged per snapshot/pair in autocommit mode before promoting and validating inside one DuckDB transaction), builds `stage_summary`, runs 16 validation checks (7 `ecl_common` known-answer self-tests, two-way key parity with `book_snapshots`, bounds and reason-code consistency, Stage 3 default and 30+ DPD backstop invariants, zero quantitative SICR on first performing snapshot (where the aged reference equals the origination PD), seasoning profile recomputed in SQL, full second-way SQL recompute across all 48 snapshots, 5,000-row Python `ecl_common.classify_ifrs9_stage` spot recompute, scale-aware `stage_summary` recompute, and `stage_transition` reconciliation to opening/closing summaries and retained intersections) plus 2 non-fatal diagnostics, logs to `run_log`, and exports CSVs (including `sicr_seasoning_profile.csv`) and `stage_mix_by_month.png`.

```bash
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/01_build_staging.py --sample
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/01_build_staging.py
```

### Step 4.2 — Lifetime PD term structure (`scripts/02_build_lifetime_pd.py`)

Builds, one acquisition quarter at a time, each loan's first exit (first adjusted default, full payoff or censoring) using only calendar months up to the last development (`train`) snapshot in `model_sample_pd`, counts at-risk loans, defaults and payoffs by months on book (`lifetime_pd_curve`), smooths them with a centred +-6-month window (ratio of summed events to summed at-risk; where the window holds fewer than `2,000` loan-months the last reliable value is carried forward; default hazard floored at `1e-6`), split by occupancy group only when both `principal residence` and `investor or second home` have at least `300` development defaults (else `pooled`). For every Stage 1/2 loan of every snapshot it solves, by Newton steps in SQL, the one multiplier `m` on the default hazard that makes the competing-risk 12-month PD equal the loan's `pit_pd` exactly (`loan_pd_multiplier`), then projects month by month `h_d = min(m x baseline, 0.999 x (1 - h_p))`, `S(t) = prod(1 - h_d - h_p)`, marginal default `S(t-1) x h_d(t)` up to the expected life, one snapshot at a time (`lifetime_pd`). Stage 3 loans carry PD `1`. 4.4 recomputes the monthly path from these tables.

```bash
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/02_build_lifetime_pd.py --sample
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/02_build_lifetime_pd.py
```

### Step 4.3 — Forward-looking LGD and EAD (`scripts/03_build_forward_lgd_ead.py`)

Builds three national scenarios from `economy_monthly` for months `0`-`360` after the data cut (`ecl_scenarios`). For every staged loan of every snapshot it stores the inputs of the forward LGD (`forward_lgd_inputs`): Module 3's point-in-time component LGD recomputed for all `48` snapshots and for Stage 3 (Module 3's `loan_lgd` covers performing December books only). It also stores the inputs of the forward EAD (`forward_ead_inputs`). It does not store a row per future month. The shared SQL expressions in `ecl_common.py` give the path that 4.4 uses: `forward_lgd_sql` gives `LGD_t = P(no cure) x max(0, 1 - value_now x hpi_factor_t x (1 - forced-sale discount) / EAD_t + costs/EAD)` clipped to `[0, 1]`, with no floor and no downturn. `scheduled_balance_sql` gives the annuity balance at the note rate over the remaining term, which falls to `0` at maturity; `EAD_t = scheduled balance_t x ead_ratio`. Prepayment is left to the 4.2 survival.

```bash
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/03_build_forward_lgd_ead.py --sample
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/03_build_forward_lgd_ead.py
```

### Step 4.4 — Scenario-weighted ECL (`scripts/04_build_scenario_ecl.py`)

For each scenario it shifts every performing loan's 12-month PIT PD on the log-odds scale. The shift is the Module 2 PIT model's kept economic coefficients times the scenario's 12-month change minus the base change, so the base PD equals the PIT PD. It then re-solves the 4.2 multiplier for upside and downside with the shared Newton solver in `ecl_common.py`. One snapshot at a time (staged in autocommit), it joins each loan to months `1`..expected life with the three scenarios as columns. Each month contributes `S(t-1) x h_d(t) x LGD_t x EAD at the start of month t x (1 + r/12)^-t`, using the 4.3 expressions for `LGD_t` and the scheduled balance. Stage 1 takes the sum to `min(12, life)`, Stage 2 the sum to the life; Stage 3 = PIT LGD now x EAD now, with PD `1` and no further discounting (the loss is already incurred). The allowance is the 50/25/25 weighted sum. The final tables and all checks are built in one transaction.

```bash
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/04_build_scenario_ecl.py --sample
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/04_build_scenario_ecl.py
```

### Step 4.5 — Allowance movement waterfall (`scripts/05_build_movement_waterfall.py`)

For each pair of consecutive month-ends (last 24 months) and consecutive Decembers, staged one pair at a time, it classifies every loan as new (closing book only), derecognised (opening book only), or in both books. Derecognised loans are split by `workout_cash_flows` exit code: `01` is paid off; `02`, `03`, `09` and `15` are credit exits, shown as write-offs of the allowance used; anything else is an other exit. The causes are applied in a fixed order, so they add exactly to closing minus opening, per stage and in total. Unwind of discount = opening ECL x note rate / 12 x months between the snapshots. It is an approximation, shown separately and taken out of the risk-parameter change. A stage transfer takes the loan's opening ECL out of its old stage and puts its ECL re-measured on opening inputs at the new stage's horizon into the new stage (12-month for Stage 1, lifetime for Stage 2, PIT LGD x EAD for Stage 3). The rest is changes in risk parameters. Recoveries after write-off are out of scope.

```bash
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/05_build_movement_waterfall.py --sample
.venv/bin/python residential_mortgages/4_ifrs9_provisions/scripts/05_build_movement_waterfall.py
```

## IFRS 9 staging rules and regulatory framework

- **Scope & measurement basis (`5.5.3`, `5.5.5`, `5.5.17`)**: Stage 1 receives 12-month ECL (`5.5.5`); Stages 2 and 3 receive lifetime ECL (`5.5.3`). All staging inputs are point-in-time without Basel floors or downturn overlays (`5.5.17`), and discounting uses the contractual `note_rate` as the EIR proxy.
- **Low credit risk exemption**: **Not used.** All performing exposures are evaluated against the full quantitative, qualitative, backstop, and probation SICR rules.
- **Stage 3 — Credit-impaired (`Appendix A`)**: Any loan in default under the adjusted definition (`book_snapshots.default_status_adjusted IN ('in_default', 'in_probation')`, i.e., 3+ months behind, restructured into default, or in an active default episode not yet cured). Interest recognition on the net carrying amount is noted (interest income is not modelled here).
- **Stage 2 — Significant increase in credit risk (`5.5.3`)**: Performing loans meeting any of:
  1. **Quantitative (12-month PD proxy, `(verify B5.5.13)`)**: `pit_pd` at the snapshot (`pd_now`) compared with the loan's origination PD aged to its current months on book (`pd_reference`), triggered when **both** `pd_now / pd_reference >= 2.0` **and** `pd_now - pd_reference >= 0.005` (`0.5` percentage points). The origination PD is the loan's first `pit_pd` snapshot (`pd_orig`). Because the PIT PD of a performing loan rises over its first year on book (on the sample, mean log-odds rises by `0.96` from month `0` to month `10`, about `2.6x` the PD), comparing with the raw first PD would move young loans to Stage 2 from age alone. IFRS 9 asks for the change in default risk against what was expected at initial recognition for the same point in the loan's life (`B5.5.11` (verify)), so `pd_reference = expit(logit(pd_orig) + seasoning(age now) - seasoning(age at first snapshot))`, with ages capped at `12` months and `seasoning` the book-wide `sicr_seasoning_profile`. Loans first seen at `12`+ months on book get no adjustment. Sensitivity is reported for ratio thresholds `1.5`, `2.0`, and `3.0`.
  2. **Qualitative**: On a forbearance, trial, or repayment plan (`book_snapshots.forbearance_plan <> 'none'`), forbearance or payment deferral within the prior 12 months (`loan_month_features.ever_forbearance_12m`, `payment_deferral_12m`), modification flag (`loan_month_features.ever_modified`, carried once turned on after a restructuring default; a deliberate, more prudent choice than the 12-month window: once a loan is modified it stays Stage 2 for as long as it performs, and on the sample `966` Stage 2 rows whose only reason is qualitative carry this flag), or `1+` month behind now (watch list).
  3. **Backstop (`5.5.11`)**: `30+` days past due (`months_behind >= 1` under monthly reporting) is always Stage 2 unless Stage 3.
- **Probation rule**:
  - *Post-default cure probation*: A loan leaving Stage 3 (`default_episodes.version = 'adjusted'`, `end_reason = 'cured'`) stays in Stage 2 at `cure_month` and for `3` months after `cure_month` (`0 <= snapshot_month - cure_month <= 3`).
  - *Post-qualitative/backstop probation*: A loan leaving Stage 2 qualitative or backstop status stays in Stage 2 until `3` consecutive clean months are completed (`months_since_last_arrears IN (1, 2)` when `months_behind = 0` across all snapshots including December-only history, plus a 2-month lookback across consecutive monthly snapshots in `book_snapshots`).
- **Stage 1**: All remaining performing loans without any active SICR trigger or probation.
- **Lifetime PD (step 4.2, `B5.5.43`-`B5.5.44`)**: Stage 1 uses the first 12 months of the term structure, Stages 2 and 3 the whole expected life. Expected life = remaining contractual term (`book_snapshots.remaining_term`, capped at `360` months; when blank, as for some modified loans, original term less months on book, at least `12`); mortgages here are not revolving, so the behavioural-life rule for revolving facilities does not apply (`B5.5.40` (verify)). Prepayment is by age only: `prepayment_speeds` gives rate-incentive bands only pooled over all calendar months including post-development ones, so it is not used for the projection. The multiplier anchors the level to the point-in-time PD; the age shape comes from development history and is not conditioned on the economy (scenarios come in 4.4).
- **Forward-looking scenarios (step 4.3, `5.5.17`)**: three probability-weighted scenarios (base `50%`, upside `25%`, downside `25%`; weights from a constant block). House prices: base = development long-run growth (geometric average of the national SA index from `2000-01` to the last `train` snapshot). The downside follows the observed national path for the `60` months after the `2006-2007` peak; the upside adds one standard deviation of annual (December-to-December) growth for the first `24` months. After that, every scenario grows at the base rate, so the level gap persists. Unemployment: base flat at the latest known-at rate at the data cut. The downside adds the observed rise from the `2007` low for `60` months; the upside is `-0.5` points. Both then return linearly to base over `24` months. The paths are national and apply to every loan's property value (no state paths). LGD and EAD are point in time, with no floor and no downturn adjustment; the note rate stands in for the effective interest rate.
- **Scenario-weighted ECL (step 4.4, `5.5.3`, `5.5.5`, `5.5.17`)**: 12-month ECL for Stage 1 and lifetime ECL for Stages 2 and 3, probability-weighted over the three 4.3 scenarios and discounted at the note rate as the effective-interest-rate proxy. The scenario paths start at the data cut; for earlier snapshots the same paths are applied relative to that snapshot. This is a simplification: a historical allowance would have used the scenarios available at that date.

## Results (sample database, data cut `2025-12`)

### Step 4.1 — Staging

- **Population (`ifrs9_stages`)**: **188,076** loan-snapshot rows across **48** snapshots (`2000-12-01` to `2025-12-01`; `$37,508,048,992` total balance), matching `book_snapshots` 1-to-1 with 0 missing or extra keys.
- **Pooled stage distribution (all 48 snapshots)**:
  - **Stage 1**: **169,330** rows (`90.03%` of rows, `$33,637,411,382` / `89.68%` of balance).
  - **Stage 2**: **16,769** rows (`8.92%` of rows, `$3,497,114,287` / `9.32%` of balance) — active reason flags (non-exclusive): quantitative `13,015` (`9,096` quantitative-only), qualitative `6,335`, 30+ DPD backstop `2,192`, probation `1,507` (`204` probation-only).
  - **Stage 3**: **1,977** rows (`1.05%` of rows, `$373,523,322` / `1.00%` of balance).
- **Latest snapshot (`2025-12-01`, `4,724` loans, `$1,026,440,511`)**:
  - **Stage 1**: **4,165** loans (`$877,075,329`, `85.45%` balance share).
  - **Stage 2**: **519** loans (`$139,899,866`, `13.63%` balance share).
  - **Stage 3**: **40** loans (`$9,465,316`, `0.92%` balance share).
  - Historical Stage 2 + Stage 3 balance share peaked at **47.3%** (`45.6%` Stage 2 + `1.7%` Stage 3) in `2008-12` and was **9.1%** in `2020-12`.
- **Seasoning-adjusted reference (`sicr_seasoning_profile.csv`)**: the aged reference is `1.19x` the origination PD at month `1`, `1.95x` at month `4`, and `2.56x` from month `10` (for a 1% PD). Against the raw first PD, Stage 2 at `2025-12` falls from `715` loans (`20.2%` of balance) to `519` (`13.6%`), and new loans of 2025 in Stage 2 fall from `136` to `72`. The `68` new loans still flagged on the quantitative test alone have a median PD of `1.53%` against a reference of `0.56%`. On mature snapshots, loans under 12 months on book flagged on the quantitative test alone default at `2.57%` over the next 12 months, against `0.37%` for young Stage 1 loans.
- **Stage transitions (`stage_transition`, `584` rows across `49` pairs = `25` annual + `24` monthly)**:
  - Latest monthly (`2025-11` -> `2025-12`): Stage 1 retention `97.91%` (`4,119` loans), `1.38%` (`58`) to Stage 2, `0.71%` (`30`) exited; Stage 2 retention `95.43%` (`459`), `3.53%` (`17`) cured to Stage 1, `1.04%` (`5`) defaulted to Stage 3; Stage 3 `5.41%` (`2`) moved to Stage 2 cure probation, `94.59%` (`35`) stayed Stage 3; `29` new loans entered in Stage 1.
  - Latest annual (`2024-12` -> `2025-12`): Stage 1 retention `90.48%` (`3,887`), `3.19%` (`137`) to Stage 2, `0.14%` (`6`) to Stage 3, `6.19%` (`266`) exited; Stage 2 retention `73.59%` (`301`), `15.89%` (`65`) to Stage 1, `3.42%` (`14`) to Stage 3, `7.09%` (`29`) exited; `284` new loans (`212` Stage 1, `72` Stage 2).
- **Quantitative ratio threshold sensitivity (`stage2_threshold_sensitivity.csv`, holding `+0.5pp` fixed)**:
  - Ratio `1.5`: Stage 2 share = **9.61%** loans / **10.25%** balance across all snapshots (`12.21%` / `15.71%` at `2025-12`), mature Stage 2 default rate `5.55%`.
  - Ratio `2.0` (baseline): Stage 2 share = **8.92%** loans / **9.32%** balance (`10.99%` / `13.63%` at `2025-12`), mature Stage 2 default rate `5.82%`.
  - Ratio `3.0`: Stage 2 share = **7.27%** loans / **7.23%** balance (`8.38%` / `9.70%` at `2025-12`), mature Stage 2 default rate `6.68%`.
- **SICR diagnostics**:
  - *Backstop-does-the-work check*: **265 / 3,253** (`8.15%`) of loans ever entering Stage 2 (and `265 / 2,928` = `9.05%` of quantitative Stage 2 loans) reached 30+ DPD strictly before the quantitative SICR rule flagged them (`512` at or before; `658 / 16,769` Stage 2 rows flagged by backstop without quantitative trigger). Quantitative PD deterioration catches most deteriorating borrowers before 30+ DPD.
  - *Mature 12-month default rate separation (`<= 2024-12-01`)*: Stage 1 = **0.246%** (`290 / 118,054`) vs Stage 2 = **5.822%** (`675 / 11,594`), a **23.70x** separation (well above the `3x` benchmark).
- **Execution status vs staging verdict**: Script execution passed **18 of 18** checks with **0** warnings (`run_log` step `4.1`). Separate staging assessment status: **green**: quantitative SICR leads the 30+ DPD backstop (`8.15%` prior-delinquency share), Stage 2 defaults at `23.7x` Stage 1 on mature snapshots, and loan age alone no longer moves a loan to Stage 2.
- **Outputs**: `outputs/sample/stage_summary.csv`, `outputs/sample/stage_transition.csv`, `outputs/sample/stage2_threshold_sensitivity.csv`, `outputs/sample/sicr_seasoning_profile.csv`, `outputs/sample/stage_mix_by_month.png`.

### Step 4.2 — Lifetime PD term structure

- **Hazards**: fitted on calendar months up to `2020-12-01` (last `train` snapshot), **pooled** on the sample (an occupancy group has fewer than `300` development defaults); `505` first defaults and `9,717` full payoffs; months on book from `184` onward carry the last reliable hazard (thin tail).
- **Scaling**: all `186,099` Stage 1/2 rows solved; the 12-month PD from the term structure equals `pit_pd` within `2.8e-16` (no capped multipliers, at most `7` Newton steps). Median multiplier `0.23` (1st-99th percentile `0.036`-`10.0`): the development baseline, which includes the 2007-2011 crisis, sits above today's point-in-time PDs for most loans.
- **Latest book (`2025-12-01`)**: Stage 1 (`4,165` loans) mean 12-month PD **0.359%**, lifetime PD **2.09%**; Stage 2 (`519`) **3.19%** and **13.59%**; Stage 3 (`40`) PD `1`. Mean expected life `234` / `271` months; most loans are expected to prepay first (lifetime full-prepayment probability `92%` / `84%`).
- **Back-test (mature development December cohorts, `2000-12` to `2020-12`)**: pooled predicted vs realised cumulative default **1.77% vs 1.86%** at 24 months and **2.35% vs 2.54%** at 36 months (both inside the loan-clustered 95% interval). By cohort, `18` of `44` cohort-horizon rows miss by more than 25% relative, `12` of them outside the interval: the term structure under-predicts the 2006-2007 cohorts (the crisis deepened after the 12-month PIT anchor) and 2018-2019 (pandemic), and over-predicts 2001-2003. This is expected for a 12-month-anchored, economy-blind age shape; scenario conditioning is in 4.4.
- **Execution status vs model verdict**: script execution passed **13 of 13** checks (including the shared self-tests) with **1** warning (`lifetime_pd_backtest_mature_development_cohorts`); hazard counts recomputed a second way by expanding every loan's at-risk months (exact match), `2,000` hash-random paths recomputed in Python within `2.2e-15`. Separate model-assessment status: **amber**: accurate on average, but it misses turning points cohort by cohort.
- **Outputs**: `outputs/sample/lifetime_pd_curve.csv`, `outputs/sample/lifetime_pd_backtest.csv`, `outputs/sample/lifetime_pd_curves.png`.

### Step 4.3 — Forward-looking LGD and EAD

- **Scenarios**: base house price growth **3.97%** a year (`2000-01` to `2020-12`); upside **+5.59%** a year for 24 months (standard deviation of `20` annual growths); downside from the **`2007-04`** national peak, a fall of **21%** at the trough (month `49`), with unemployment rising from **4.5%** today to a peak of **10.1%** (from the `2007-03` low).
- **Inputs**: `188,076` staged rows in each input table (keys match `ifrs9_stages` both ways); mean point-in-time LGD now **4.10%** for Stages 1-2 and **9.23%** for Stage 3.
- **Month-12 LGD by scenario** (`187,215` loans with at least 12 months left): mean downside **4.83%**, base **3.46%**, upside **2.90%**. Every loan's downside >= base >= upside.
- **Execution status**: **15 of 15** checks passed, **0** warnings. These cover the annuity known answer (`$100,000`, 30 years, 6%: `$98,771.99` after 12 payments) and the scenario table recomputed in SQL from `economy_monthly` (exact). Month-0 forward LGD equals Module 3's `loan_lgd.pit_lgd` for all `82,774` December rows under each scenario (max difference `2.2e-16`). LGD stays in `[0, 1]` and EAD non-negative over `3.6` million loan-scenario check months, and the scheduled balance never rises and ends at `0`. Model verdict: not assessed separately here; the scenario ECL and its sensitivity are judged in 4.4.
- **Outputs**: `outputs/sample/ecl_scenarios.csv`, `outputs/sample/scenario_paths.png`.

### Step 4.4 — Scenario-weighted ECL

- **Scenario PDs**: only `state_hpi_change_12m` is kept in the PIT model (`-5.7735`), so the log-odds shift is **-0.32** (upside) and **+0.66** (downside); base = PIT PD. All `558,297` loan-scenario multipliers solved (none capped, max residual `8e-14`).
- **Latest book (`2025-12-01`)**: Stage 1 `4,165` loans, gross carrying amount `$877.08m`, ECL **$347,521** (coverage **0.040%**); Stage 2 `519` loans, `$139.90m`, **$1,554,773** (**1.11%**); Stage 3 `40` loans, `$9.47m`, **$744,700** (**7.87%**). Total allowance **$2,646,994**.
- **By scenario (latest)**: base **$2.18m**, upside **$1.61m**, downside **$4.61m**; the weighted allowance is **$464,878 (+21%) above base alone** (non-linearity: the downside raises losses more than the upside lowers them), and no loan has a negative effect.
- **Through time**: coverage peaks in 2008-2011 (Stage 1 `0.24%` in 2008, Stage 2 `3.1%` in 2009, Stage 3 `24.3%` in 2011) and is lowest at December 2021 (Stage 1 `0.002%`, Stage 2 `0.13%`, Stage 3 `0.7%`), when 15-20% house price growth cut current LTVs and so LGDs close to zero.
- **Against Module 3**: the latest December's Stage 1 ECL is **$347,521** vs Module 3's 12-month ECL proxy **$310,046** for the same loans (`+12.1%`, inside the `50%` gate). The base scenario alone gives `$286,093`. The proxy is one-period PD x LGD x EAD discounted 6 months; 4.4 spreads default over 12 months with amortising EAD, monthly discounting and scenario LGDs.
- **Execution status**: **17 of 17** checks passed, **0** warnings. Every staged row has one ECL row, each ECL lies in `[0, EAD]`, Stage 1 = 12-month and Stage 2 = lifetime, and lifetime >= 12-month for every loan. Scenario totals are ordered downside >= base >= upside in all `48` snapshots. All `186,099` performing loans were recomputed month by month in Python (max relative difference `4.6e-12`), and both summaries were recomputed from `ifrs9_stages` and `book_snapshots`. Model verdict: **amber**. The level is reasonable against Module 3, but the scenario effect runs only through house prices: the unemployment term was dropped from the PIT model, so the unemployment paths do not move the PD.
- **Outputs**: `outputs/sample/ecl_summary.csv`, `outputs/sample/ecl_scenario_summary.csv`, `outputs/sample/ecl_coverage_by_stage.png`.

### Step 4.5 — Allowance movement waterfall

- **Pairs**: `24` monthly and `25` annual; every pair reconciles per stage and in total (max residual `$1e-8`), and loan counts tie to `ifrs9_stages` (both books + derecognised = opening, both books + new = closing).
- **`2024-12` to `2025-12`** (total allowance **$1.83m -> $2.65m**): new loans **+$803k** (`284` loans, of which `72` in Stage 2 contribute `$721k`), paid off **-$157k** (`297`), write-off **-$5k** (`1`), transfers to Stage 1 **-$91k**, to Stage 2 **+$71k**, to Stage 3 **+$313k**, unwind **+$99k**, changes in risk parameters **-$220k**.
- **Latest month (`2025-11` -> `2025-12`)**: **$2.45m -> $2.65m**, mainly transfers to Stage 2 (**+$114k**) and Stage 3 (**+$59k**) and risk parameters (**+$59k**), less transfers to Stage 1 (**-$52k**).
- **New business**: 2025's new loans are still the largest increase in the year, now because `72` of them deteriorated beyond what their age explains (see 4.1); before the seasoning adjustment it was `136` loans and `$995k`. Model verdict: **green** for the waterfall mechanics; the allowance level carries the 4.4 amber.
- **Execution status**: **3 of 3** checks passed, **0** warnings; all `7,203` sample stage transfers were recomputed a second way in pandas from `ifrs9_stages`, `ecl_by_loan` and `forward_lgd_inputs` (exact match).
- **Outputs**: `outputs/sample/allowance_movement.csv`, `outputs/sample/allowance_waterfall.png`.
