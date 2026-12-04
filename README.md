# Bank Credit Risk Platform — US Residential Mortgages

[![Python](https://img.shields.io/badge/Python-3.14.4-3776AB?logo=python&logoColor=white)](requirements.txt)
[![DuckDB](https://img.shields.io/badge/DuckDB-2.0.0-FFF000?logo=duckdb&logoColor=black)](requirements.txt)
[![Parquet](https://img.shields.io/badge/Storage-Parquet-2a78d6)](settings.toml)
[![IFRS 9](https://img.shields.io/badge/Accounting-IFRS%209%20(IASB)-0A66C2)](regulatory_parameters.toml)
[![Basel IRB](https://img.shields.io/badge/Capital-Basel%20Framework%20IRB-1B4F72)](regulatory_parameters.toml)
[![Status](https://img.shields.io/badge/Status-Module%201%3A%2037%2F37%20passed-2E86C1)](residential_mortgages/1_data/module_report_sample.md)

An end-to-end bank credit risk platform for US residential mortgages (Fannie Mae Single-Family Loan Performance, 2000-2025), being built to cover the lifecycle from raw loan-level ingestion to **PD**, **LGD**, **EAD**, **IFRS 9 expected credit loss**, **Basel IRB regulatory capital**, **stress testing**, and **model risk management**.

> **Status:** 37 / 37 scripts written, 37 run and passed on the sample database in Module 1 (Data). Every script checks its own results each time it runs; scripts not yet run on the sample show "Yet to be run". Full-database runs are executed by the analyst. Last refreshed: **2026-12-02 22:56 IST** (Sample database + full-data placeholders).

## What this repo is and who it is for

This repository is a credit risk modelling and analytics platform being built on 26 years of public US residential mortgage loan performance data. All calculations will follow international **IFRS 9 (IASB)** accounting standards and the **Basel Framework** (CRE / RBC) without jurisdiction-specific overrides.

It is intended for **banking leadership, credit risk modellers, model validators, finance and regulatory reporting teams**:

| Bank function / audience | What they will use from this platform | Status |
| --- | --- | --- |
| **Credit Risk Modelling** | Will use the reconciled loan-month feature base, leakage-audited feature waterfall, application and behavioural PD scorecards, workout and component LGD, and EAD models | Module 1 built (sample run); Modules 2–3 planned |
| **IFRS 9 Finance & Provisioning** | Will use Significant Increase in Credit Risk (SICR) staging logic, lifetime competing-risk PD term structures, forward-looking scenario-weighted ECL, and monthly allowance movement waterfalls | Planned (Module 4) |
| **Regulatory Capital & Treasury** | Will use RWA under the Standardised approach, Foundation IRB and Advanced IRB side by side, 72.5% output floor impact, expected loss shortfall against provisions, and RAROC by segment | Planned (Module 5) |
| **Stress Testing & ICAAP** | Will use macro satellite models (ARDL / Vasicek), 5-year severe recession P&L and CET1 trajectories, and reverse stress testing to the 4.5% CET1 minimum | Planned (Module 6) |
| **Model Risk & Internal Audit** | Will use IST execution logs (`run_log`), independent step reviews, model inventory, conceptual soundness records, back-testing traffic lights, and PSI stability baselines | In progress (logs & reviews); Planned (Module 7) |

### How the platform fits together

Module 1 builds one checked source of truth; Modules 2-3 estimate the risk parameters; Modules 4-5 turn them into provisions and capital; Module 6 stresses them; Module 7 governs every model (Module 1 built; Modules 2-7 planned).

```mermaid
flowchart LR
    RAW["Raw Files (Fannie Mae Parquet, FRED, FHFA HPI)"] --> M1["Module 1: Data & Controls (DuckDB)"]
    M1 --> CLEAN["Clean Tables, Default Episodes, Book Snapshots, Model Samples"]
    CLEAN --> M2["Module 2: PD (Application, Behavioural, PIT, TTC)"]
    CLEAN --> M3["Module 3: LGD & EAD (Workout, Component, Unpaid Interest)"]
    M2 --> M4["Module 4: IFRS 9 Provisions (Staging, Lifetime ECL, Waterfall)"]
    M3 --> M4
    M2 --> M5["Module 5: Basel Capital (Standardised, F-IRB, A-IRB, RAROC)"]
    M3 --> M5
    M1 --> M6["Module 6: Stress Testing (Satellites, 5-Yr CET1, Reverse Stress)"]
    M4 --> M6
    M5 --> M6
    M2 --> M7["Module 7: Model Risk (Inventory, Validation, Monitoring)"]
    M3 --> M7
    M4 --> M7
    M5 --> M7
    M6 --> M7
```

---

## Table of contents

1. [At a glance](#at-a-glance)
2. [How it works](#how-it-works)
3. [Module roadmap](#module-roadmap)
4. [Module 1: Data in detail](#module-1-data-in-detail)
5. [Expected outputs per module](#expected-outputs-per-module)
6. [Results so far](#results-so-far)
7. [Regulatory framework](#regulatory-framework)
8. [Data](#data)
9. [Repository structure and naming](#repository-structure-and-naming)
10. [Quick start](#quick-start)
11. [Quality and controls](#quality-and-controls)
12. [Roadmap and later extensions](#roadmap-and-later-extensions)
13. [Disclaimer and contact](#disclaimer-and-contact)

---

## At a glance

### Portfolio scale and coverage

| Metric | Sample database | Full database | Notes |
| --- | --- | --- | --- |
| Mortgage loans | 17,275 | Yet to be run (full data) | Stratified 0.03% sample vs full Fannie Mae book |
| Monthly performance rows | 994,063 | Yet to be run (full data) | Sample filtered to `data_cut_month` (`2025-12`); full total as loaded in `load_log` |
| Original principal balance (UPB) | $3.78B ($3,783,343,000) | Yet to be run (full data) | At loan origination |
| Acquisition quarters | 104 (2000Q1–2025Q4) | Yet to be run (full data) | Quarterly acquisition cohorts |
| Observation years | 26 (2000–2025) | Yet to be run (full data) | Bounded by `data_cut_month` (`2025-12`) |
| State HPI series (FHFA) | 52 | Yet to be run (full data) | Distinct state codes in `state_house_prices` |
| Property states & territories (sample loans) | 53 | N/A (loan-level table not scanned) | Distinct `property_state` in sample `loans` |
| Macroeconomic months | 430 (1991-01 to 2026-10) | Yet to be run (full data) | Fed funds, unemployment, national & state HPI |
| Sample representativeness (max PSI) | 0.0028 | N/A | Population Stability Index across key risk drivers (`< 0.10` PASS) |

---

## How it works

### End-to-end architecture and data flow

The diagram under [What this repo is and who it is for](#what-this-repo-is-and-who-it-is-for) shows the target architecture across all seven modules. Data flows left to right: Module 1 builds one checked source of truth, Modules 2-3 estimate the risk parameters, Modules 4-5 turn them into provisions and capital, Module 6 stresses them, and Module 7 governs every model.

### Design principles

- **One source of truth in DuckDB:** Large loan and performance tables stay inside DuckDB (`data/mortgages.duckdb` and `data/mortgages_sample.duckdb`); scripts emit only compact CSV summaries and 300-DPI charts.
- **Automated checks in every script:** Built scripts run data writes and `PASS / WARN / FAIL` assertions inside a single atomic transaction (`Checks` in [shared.py](residential_mortgages/shared.py)) and commit only if every check passes.
- **Sample-first, analyst-controlled full runs:** Scripts that read loan data support `--sample` for verification on a representative sample (`17,275` loans, 0.03% of the full book) before the analyst runs the full book by hand.
- **Relative paths and central configuration:** All paths, DuckDB resource bounds, and cutoff dates live in [settings.toml](settings.toml); regulatory floors and citations live in [regulatory_parameters.toml](regulatory_parameters.toml).
- **Data-cut boundary:** Loan-month queries respect `data_cut_month` (`2025-12`) so post-cutoff performance never enters historical metrics or outcome windows.
- **IFRS 9 and Basel only:** General international standards apply throughout, with every regulatory paragraph tracked and confirmed prior to model implementation.
- **Independent review and known-answer tests:** Each completed build step undergoes an independent technical review, with known-answer tests where a step defines them (e.g., default definition in Step 1.15).

---

## Module roadmap

| Module | Business question it will answer | Key outputs | Regulation | Status |
| --- | --- | --- | --- | --- |
| **1. Data** | Is the portfolio history complete, leakage-free, reconciled, and ready for modelling? | Reconciled DuckDB tables, economic lags, default episodes, current LTV, snapshots, feature base, model samples | CRE36.68-69, CRE36.73, CRE36.82, CRE20.74-75, IFRS 9 B5.5.37 | Complete |
| **2. Probability of Default** | What is each borrower's 12-month and through-the-cycle default probability? | Application & behavioural scorecards, PIT & TTC PD, 15-grade master rating scale, validation report | CRE32.58, CRE36.67, CRE36.82, CRE36.122-127 | Built (sample run) |
| **3. Loss & Exposure** | How much is exposed at default and how much is lost after cures and collateral recovery? | Workout & component downturn LGD, EAD with unpaid interest, EL-to-ECL bridge | CRE36.76, CRE36.83, CRE32.59, CRE35.8-35.9 (verify) | Built (sample run) |
| **4. IFRS 9 Provisions** | What lifetime expected credit loss must be held across stages and economic scenarios? | Stage 1/2/3 allocation, competing-risk lifetime PD, 50/25/25 scenario ECL, movement waterfall | IFRS 9 B5.5.43, B5.5.44; 5.4.1(b), 5.5.3, 5.5.5, 5.5.9, 5.5.11, 5.5.17, Appendix A (verify) | Built (sample run) |
| **5. Basel Capital** | How much regulatory and economic capital does the mortgage book require? | Standardised, Foundation IRB and Advanced IRB RWA, 72.5% output floor, buffers, RAROC against 10% hurdle | CRE20.71-20.87 (verify), CRE31.3, CRE31.14, CRE32.58-32.59, RBC90.1, RBC30 (verify) | Built (sample run) |
| **6. Stress Testing** | How do losses and CET1 behave under a severe recession, and what breaks the bank? | Macro satellite models, 5-year severe recession P&L / CET1 path, reverse stress shock | RBC20 (verify), BCBS Stress Testing Principles 2018 (verify) | Built (sample run) |
| **7. Model Risk** | Are all models documented, independently validated, and monitored on an ongoing basis? | Model inventory, conceptual soundness notes, back-tests, traffic-light monitoring | CRE36.122-127 | Built (sample run) |

---

## Module 1: Data in detail

Module 1 ([residential_mortgages/1_data/README.md](residential_mortgages/1_data/README.md)) is organised into five sequential stages and 37 numbered scripts (run in order by `00_run_module_1.py`). Current progress: **37 / 37 scripts written, 37 run and passed on the sample database**.

### Stage overview

| Stage folder | Steps | Purpose |
| --- | --- | --- |
| `a_load_and_reconcile` | 1.01 – 1.04b | Set up DuckDB schema, reconcile to load log, build lagged macro series, verify sample/subset, build provisional early screen |
| `b_data_review` | 1.05 – 1.12b | Data dictionary, quality & history checks, univariate/bivariate screens, era/geography stability, leakage audit, feature catalogue |
| `c_clean_data_and_defaults` | 1.13 – 1.20 | Clean typed tables, monthly roll-forward bridges, default episodes & cures, roll rates, emergence, vintage curves, current LTV, book snapshots |
| `d_portfolio_analytics` | 1.21 – 1.30 | Population waterfall, loan-month features, segmentation, default losses, forbearance, macro links, cycle, mix, representativeness, survivorship |
| `e_model_inputs` | 1.22b, 1.31 – 1.33 | Feature waterfall (+ walkthrough notebook), deterministic PD/LGD/EAD model samples, Module 1 findings, consolidated module report |

### Complete 37-script run order

| # | Step | Script | Stage folder | What it does | Status | Sample result | Full-run status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | 1.01 | `01_set_up_database.py` | `a_load_and_reconcile` | Renames legacy tables, rebuilds `loan_months` view, validates schema and control counts | Built and passed | 6/6 checks passed, 0 warnings | Not refreshed (run update_readme.py --include-full) |
| 02 | 1.02 | `02_reconcile_to_load_log.py` | `a_load_and_reconcile` | Reconciles loans, monthly rows, and original UPB against `load_log` (and published totals when provided) | Built, warnings | 5/5 checks passed, 1 warning | Not refreshed (run update_readme.py --include-full) |
| 03 | 1.03 | `03_build_economic_data.py` | `a_load_and_reconcile` | Rebuilds national and state macroeconomic series from 1991 with publication-lagged known-at values | Built and passed | 7/7 checks passed, 0 warnings | Not refreshed (run update_readme.py --include-full) |
| 04 | 1.04 | `04_check_samples.py` | `a_load_and_reconcile` | Verifies the sample database and 10% development subset against the full database | Built and passed | 24/24 checks passed, 0 warnings | Sample-only check |
| 05 | 1.04b | `05_build_provisional_outcome.py` | `a_load_and_reconcile` | Builds provisional 24-month early screening outcomes (`bad`, `good`, `excluded`, `not_yet_observed`) | Built, warnings | 4/4 checks passed, 1 warning | Yet to be run (full data) |
| 06 | 1.05 | `06_build_data_dictionary.py` | `b_data_review` | Builds field layout, data dictionary, grain checks, and restatement summary | Built and passed | 8/8 checks passed, 0 warnings | Yet to be run (full data) |
| 07 | 1.06 | `07_check_data_quality.py` | `b_data_review` | Check missingness by vintage, blank-vs-filled bad rates, duplicates, and key integrity | Built, warnings | 21/21 checks passed, 9 warnings | Yet to be run (full data) |
| 08 | 1.07 | `08_check_monthly_history.py` | `b_data_review` | Check monthly history gaps, post-exit rows, silent stops, seasoned loans, and servicer changes | Built and passed | 6/6 checks passed, 0 warnings | Yet to be run (full data) |
| 09 | 1.08 | `09_profile_fields.py` | `b_data_review` | Profile distributions, percentiles, round-value spikes, outliers, and impossible values | Built, warnings | 7/7 checks passed, 1 warning | Yet to be run (full data) |
| 10 | 1.09 | `10_screen_field_pairs.py` | `b_data_review` | Screen origination fields via information value, correlations, Cramer's V, and VIF | Built, warnings | 10/10 checks passed, 4 warnings | Yet to be run (full data) |
| 11 | 1.10 | `11_profile_by_vintage_and_state.py` | `b_data_review` | Profile portfolio stability across eras, states, and active loan-months | Built and passed | 9/9 checks passed, 0 warnings | Yet to be run (full data) |
| 12 | 1.11a | `12_concentration_sellers_and_areas.py` | `b_data_review` | Analyse seller and servicer concentration and MSA/ZIP3 pooling thresholds | Built, warnings | 7/7 checks passed, 1 warning | Yet to be run (full data) |
| 13 | 1.11b | `13_check_risk_story.py` | `b_data_review` | Check risk monotonicity by purpose within score bands and occupancy within LTV bands | Built and passed | 8/8 checks passed, 0 warnings | Yet to be run (full data) |
| 14 | 1.12a | `14_audit_leakage.py` | `b_data_review` | Audit field timing classes (`origination`, `lag_1m`, `quarantined`) and prior screens | Built, warnings | 3/3 checks passed, 1 warning | Yet to be run (full data) |
| 15 | 1.12b | `15_build_feature_catalogue.py` | `b_data_review` | Build the approved feature register joining dictionary, leakage, and screening outputs | Built and passed | 4/4 checks passed, 0 warnings | Yet to be run (full data) |
| 16 | 1.13 | `16_build_clean_tables.py` | `c_clean_data_and_defaults` | Build narrow typed clean loan and monthly tables, workout cash flows, and estimated early balances | Built and passed | 6/6 checks passed, 0 warnings | Yet to be run (full data) |
| 17 | 1.14 | `17_build_roll_forward.py` | `c_clean_data_and_defaults` | Build monthly loan-count and balance roll-forward bridges and re-aging flags | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 18 | 1.15 | `18_build_default_episodes.py` | `c_clean_data_and_defaults` | Identify default episodes, cures, probation, re-defaults, and COVID deferral sensitivity | Built and passed | 15/15 checks passed, 0 warnings | Yet to be run (full data) |
| 19 | 1.16 | `19_build_roll_rates.py` | `c_clean_data_and_defaults` | Compute monthly delinquency transition matrices, 6–36 month projections, and 30-day evidence | Built and passed | 4/4 checks passed, 0 warnings | Yet to be run (full data) |
| 20 | 1.17 | `20_build_emergence_and_thresholds.py` | `c_clean_data_and_defaults` | Measure months from first missed payment to default and 60/90/120-day threshold sensitivity | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 21 | 1.18 | `21_build_vintage_curves.py` | `c_clean_data_and_defaults` | Build cumulative default, prepayment (SMM/CPR), and competing-risk curves by vintage | Built and passed | 5/5 checks passed, 0 warnings | Yet to be run (full data) |
| 22 | 1.19 | `22_build_current_ltv.py` | `c_clean_data_and_defaults` | Calculate indexed and downward-only current LTV, negative equity, and peak-to-trough HPI | Built and passed | 5/5 checks passed, 0 warnings | Yet to be run (full data) |
| 23 | 1.20 | `23_build_book_snapshots.py` | `c_clean_data_and_defaults` | Build December and trailing 24-month book snapshots, 12-month outcomes, and downturn checks | Built and passed | 4/4 checks passed, 0 warnings | Yet to be run (full data) |
| 24 | 1.21 | `24_build_population_waterfall.py` | `d_portfolio_analytics` | Build the population waterfall and compare excluded loans and sample vs full | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 25 | 1.22 | `25_build_loan_month_features.py` | `d_portfolio_analytics` | Build monthly origination, lagged behavioural, and macroeconomic features with IV and stability | Built and passed | 4/4 checks passed, 0 warnings | Yet to be run (full data) |
| 26 | 1.23 | `26_build_segmentation_tests.py` | `d_portfolio_analytics` | Test segmentation splits, risk pockets, informative missingness, and segment sufficiency | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 27 | 1.24 | `27_build_default_outcomes.py` | `d_portfolio_analytics` | Analyse default resolutions, loss components, unpaid interest, forced-sale discounts, and loss triangles | Built, warnings | 3/3 checks passed, 1 warning | Yet to be run (full data) |
| 28 | 1.25 | `28_build_forbearance.py` | `d_portfolio_analytics` | Analyse modifications, deferrals, COVID relief, and post-relief re-default behaviour | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 29 | 1.26 | `29_build_economy_links.py` | `d_portfolio_analytics` | Link quarterly default, cure, prepayment, and loss rates to lagged macroeconomic series | Built and passed | 4/4 checks passed, 0 warnings | Yet to be run (full data) |
| 30 | 1.27 | `30_build_cycle_analysis.py` | `d_portfolio_analytics` | Measure downturn duration and recovery, seasonality, and age-period-cohort effects | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 31 | 1.28 | `31_build_portfolio_mix.py` | `d_portfolio_analytics` | Summarise book composition, risk grids, concentration, early payment default, and occupancy flags | Built and passed | 4/4 checks passed, 0 warnings | Yet to be run (full data) |
| 32 | 1.29 | `32_build_representativeness.py` | `d_portfolio_analytics` | Compare the current book against history, date lending shifts, and set monitoring baselines | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 33 | 1.30 | `33_build_survivorship.py` | `d_portfolio_analytics` | Assess survivorship bias from seasoned late-acquired loans and the 2000 panel start | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 34 | 1.22b | `34_build_feature_waterfall.py` (`+ 34_feature_waterfall.ipynb`) | `e_model_inputs` | Trace the waterfall from glossary fields to the final feature sets and walkthrough notebook | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 35 | 1.31 | `35_build_model_samples.py` | `e_model_inputs` | Build deterministic train, test, and out-of-time model samples for PD, LGD, and EAD | Built and passed | 4/4 checks passed, 0 warnings | Yet to be run (full data) |
| 36 | 1.32 | `36_write_findings.py` | `e_model_inputs` | Rerun key screens on real defaults and write Module 1 findings and downstream hand-off | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |
| 37 | 1.33 | `37_write_module_report.py` | `e_model_inputs` | Generate the consolidated Module 1 summary report from validated database tables | Built and passed | 3/3 checks passed, 0 warnings | Yet to be run (full data) |

<details>
<summary>Planned Module 1 scripts (0 remaining)</summary>

| # | Step | Script | Stage folder | What it will do | Status | Sample result | Full-run status |
| --- | --- | --- | --- | --- | --- | --- | --- |

</details>

---

## Expected outputs per module

As Modules 1 through 7 are built, this table will populate with headline metrics across the sample and full portfolios (entries marked `Yet to be built` correspond to unbuilt steps):

| Module | Headline metric / deliverable | Sample | Full database |
| --- | --- | --- | --- |
| **1. Data** | Provisional 24-month bad rate (Step 1.04b early screen; replaced by Step 1.15) | 1.31% (218 / 16,660 mature) | Yet to be run (full data) |
| **1. Data** | Default episodes identified (Step 1.15) | 735 (COVID adjusted) | Yet to be run (full data) |
| **1. Data** | Cure rate across default episodes (Step 1.15) | 49.1% of episodes cured | Yet to be run (full data) |
| **1. Data** | Long-run 12-month default rate (Step 1.20) | 0.90% | Yet to be run (full data) |
| **2. PD** | Out-of-time PD Gini (application & behavioural) | Yet to be built | Yet to be run (full data) |
| **2. PD** | Out-of-time Kolmogorov-Smirnov (KS) | Yet to be built | Yet to be run (full data) |
| **2. PD** | Master rating scale (15 grades, central tendency) | Yet to be built | Yet to be run (full data) |
| **2. PD** | Through-the-cycle long-run PD anchor | Yet to be built | Yet to be run (full data) |
| **3. LGD & EAD** | Downturn LGD (with 5% regulatory floor) | Yet to be built | Yet to be run (full data) |
| **3. LGD & EAD** | EAD unpaid-interest uplift at default | Yet to be built | Yet to be run (full data) |
| **3. LGD & EAD** | Expected loss vs IFRS 9 ECL bridge | Yet to be built | Yet to be run (full data) |
| **4. IFRS 9** | Total IFRS 9 ECL allowance | Yet to be built | Yet to be run (full data) |
| **4. IFRS 9** | ECL by stage (Stage 1 / Stage 2 / Stage 3) | Yet to be built | Yet to be run (full data) |
| **4. IFRS 9** | Probability-weighted ECL (50% base / 25% upside / 25% downside) | Yet to be built | Yet to be run (full data) |
| **4. IFRS 9** | Opening-to-closing allowance movement waterfall tie-out | Yet to be built | Yet to be run (full data) |
| **5. Basel Capital** | RWA under Standardised vs Foundation IRB vs Advanced IRB | Yet to be built | Yet to be run (full data) |
| **5. Basel Capital** | Output floor impact (72.5% phase-in) | Yet to be built | Yet to be run (full data) |
| **5. Basel Capital** | Portfolio RAROC vs 10% hurdle | Yet to be built | Yet to be run (full data) |
| **6. Stress Testing** | Minimum CET1 ratio under 5-year severe recession | Yet to be built | Yet to be run (full data) |
| **6. Stress Testing** | Reverse stress breaking-point shock (CET1 < 4.5%) | Yet to be built | Yet to be run (full data) |
| **7. Model Risk** | Registered models in inventory | Yet to be built | Yet to be run (full data) |
| **7. Model Risk** | Open validation findings | Yet to be built | Yet to be run (full data) |
| **7. Model Risk** | Ongoing monitoring traffic lights (Green / Amber / Red) | Yet to be built | Yet to be run (full data) |

---

## Results so far

### The one-year default rate through the cycle

This is the number every later module is anchored to: the share of performing loans that default within the next 12 months, for every December book since 2000. Its long-run average calibrates the through-the-cycle PD (Module 2); the peak years define the downturn for LGD (Module 3) and the severe scenario in stress testing (Module 6).

![12-month default rate, 2000-2025](residential_mortgages/1_data/c_clean_data_and_defaults/outputs/sample/default_rate_history.png)

### Step by step

All Module 1 steps are built and pass their checks on the sample database (per-step numbers in the [Module 1 report](residential_mortgages/1_data/module_report_sample.md)). The first steps in more detail:

- **Database setup and schema validation (Step 1.01):** `17,275` loans and `994,063` loan-months covering `104 (2000Q1–2025Q4)` with `$3.78B ($3,783,343,000)` in original UPB; legacy tables renamed to plain analyst names and `loan_months` view repointed to relative Parquet paths.
- **Load-log reconciliation (Step 1.02):** `104` acquisition quarters reconciled against `load_log`. Its only warning is `"published totals file not provided"` (Fannie Mae published quarter totals have not yet been supplied).
- **Macroeconomic series & publication lags (Step 1.03):** Rebuilt `430 (1991-01 to 2026-10)` monthly macro rows and `7,384` quarterly state HPI rows across `52 (51 jurisdictions + US fallback)` (`1991Q1–2026Q2`), with known-at lagged columns preventing look-ahead bias. Over `2000-2025`, national FHFA HPI ranged from `136.75` to `439.39`, unemployment peaked at `14.8%` (`2020-04`), and the fed funds rate ranged over `0.05%–6.54%`.
- **Sample & 10% subset verification (Step 1.04):** Automated representativeness and integrity checks passed (`70 PASS rows (0 FAIL)`, `0` origination or monthly-history mismatches against the full dataset); maximum Population Stability Index across credit score, LTV, DTI, note rate, UPB, occupancy, loan purpose, and state is `0.0028`.
- **Provisional 24-month early screen (Step 1.04b):** Among the `17,275` sample loans, `218` reached provisional bad within 24 months, `16,442` stayed good, `21` were excluded, and `594` have not yet completed their 24-month window (`1.31% (218 / 16,660 mature)` mature bad rate; peak mature acquisition cohort `2008` at `6.36%`). This provisional screen is used solely for Steps 1.06–1.11 and will be replaced by the regulatory default definition in Step 1.15.
- **Data dictionary and grain checks (Step 1.05):** Maintained the `118`-field Fannie Mae glossary layout reference (`residential_mortgages/1_data/b_data_review/fannie_mae_layout.csv`) and built `data_dictionary` across `78` columns (`35` in `loans`, `43` in `loan_months`) with decade fill rates, bounds, and grain checks.

![Monthly loan field fill rates by decade](residential_mortgages/1_data/b_data_review/outputs/sample/monthly_fill_rate_by_decade.png)

### Module 1 Data - economic backdrop

![US house prices and unemployment, 2000-2025](residential_mortgages/1_data/a_load_and_reconcile/outputs/sample/house_prices_and_unemployment.png)

House prices drive property values, current LTV and loss given default; unemployment drives defaults. Both feed the IFRS 9 scenarios (Module 4) and the stress tests (Module 6).

---

## Regulatory framework

### Core regulatory parameters (`regulatory_parameters.toml`)

| Parameter | Value | Source | Paragraph | Notes |
| --- | --- | --- | --- | --- |
| Default Days Past Due | 90 days (3 months) | Basel Framework and IFRS 9 | CRE36.68 and B5.5.37 | Basel CRE36.68: more than 90 days past due on a material obligation, or unlikely to pay. IFRS 9 B5.5.37: default presumed no later than 90 days past due (rebuttable). Fannie Mae reports whole months behind; 3 months behind is used as the 90-day point. |
| PD Floor | 0.05% (0.0005) | Basel Framework | CRE32.58 | — |
| Mortgage LGD Floor | 5.00% (0.05) | Basel Framework | CRE32.59 | — |
| Mortgage Asset Correlation | 0.15 | Basel Framework | CRE31.14 | — |
| Unlikely To Pay | distressed restructuring | Basel Framework | CRE36.69 | Elements taken as indications of unlikeliness to pay include a distressed restructuring that is likely to result in a diminished obligation. Used here: modification flag turning from N to Y. Wording to be verified against the source at the Module 1 audit. |
| Cure |  | Basel Framework | CRE36.73 | Basel sets no probation length; 3 clean months after an arrears default and 12 after a restructuring are a project choice. Paragraph to be verified at the Module 1 audit. |
| Covid Moratoria |  | BCBS, Measures to reflect the impact of Covid-19 (April 2020) | days past due counting may be suspended during payment moratoria | Adjusted default version: months in a forbearance plan inside the relief window do not count toward the arrears trigger. Window end is a project choice. To be verified at the Module 1 audit. |

### Module-to-regulation mapping

Paragraphs marked **verify** are scheduled for formal regulatory text verification before the corresponding calculation is finalised.

| Module | Primary regulatory references | Plan status |
| --- | --- | --- |
| **1. Data** | Basel CRE36.68-69 (default definition), CRE36.73 (cure), CRE36.82 (retail history), CRE20.74-75 (property valuation); IFRS 9 B5.5.37 (90-day rebuttable presumption) | Checked in plan |
| **2. Probability of Default** | Basel CRE32.58 (0.05% PD floor), CRE36.67 (margin of conservatism), CRE36.82 (long-run average), CRE36.122-127 (IRB validation) | Checked in plan |
| **3. Loss & Exposure** | Basel CRE36.76 (economic loss & discounting), CRE36.83 (downturn LGD), CRE32.59 (5% residential mortgage LGD floor) | Checked in plan |
| **3. Loss & Exposure** | Basel CRE35.8-35.9 (EL vs provisions shortfall) | verify |
| **4. IFRS 9 Provisions** | IFRS 9 B5.5.43 (12-month vs lifetime ECL), B5.5.44 (discounting at the effective interest rate) | Checked in plan |
| **4. IFRS 9 Provisions** | IFRS 9 5.4.1(b), 5.5.3, 5.5.5, 5.5.9, 5.5.11, 5.5.17 (forward-looking scenarios), Appendix A | verify |
| **5. Basel Capital** | Basel CRE31.3, CRE31.14 (retail mortgage risk-weight function, 0.15 correlation), CRE32.58-32.59 (PD/LGD floors), RBC90.1 (72.5% output floor with phase-in) | Checked in plan |
| **5. Basel Capital** | Basel CRE20.71-20.87 (standardised residential LTV risk weights), RBC30 (capital buffers) | verify |
| **6. Stress Testing** | Basel RBC20 (4.5% CET1 minimum), BCBS Stress Testing Principles 2018 | verify |
| **7. Model Risk** | Basel CRE36.122-127 (IRB model validation and ongoing monitoring) | Checked in plan |

---

## Data

### Sources and coverage

- **Loan origination & monthly performance:** Fannie Mae Single-Family Loan Performance dataset covering **2000Q1 to 2025Q4** (104 quarterly acquisition cohorts, bounded by `data_cut_month = 2025-12`).
- **Macroeconomic series:** Federal Reserve Economic Data (FRED) monthly `FEDFUNDS` and `UNRATE`, plus Federal Housing Finance Agency (FHFA) Purchase-Only House Price Index (`hpi_master.csv`) at national monthly and 52 (51 jurisdictions + US fallback) quarterly levels from 1991 onwards.

### What is excluded from git and how to obtain it

All raw data files and DuckDB database binaries sit under `data/`, which is excluded from version control via `.gitignore`:

- `data/mortgages.duckdb`: full DuckDB database (loan origination table, metadata, and `loan_months` view over Parquet).
- `data/mortgages_sample.duckdb`: self-contained 0.03% stratified sample DuckDB database (`17,275` loans, `994,063` loan-months).
- `data/raw/parquet/`: 104 quarterly Parquet files (`2000Q1`–`2025Q4`).
- `data/raw/macro/` and `data/raw/references/`: downloaded FRED/FHFA CSV files and the Fannie Mae glossary/reference documents.

To replicate locally, register and download the Fannie Mae Single-Family Loan Performance dataset from Fannie Mae Data Dynamics, download `FEDFUNDS`, `UNRATE` (FRED), and `hpi_master.csv` (FHFA) into `data/raw/macro/`, convert quarterly CSVs to `data/raw/parquet/`, and configure paths in [settings.toml](settings.toml).

### Data cut and yearly refresh plan (out of scope now)

Loan-month queries respect `data_cut_month` in [settings.toml](settings.toml) (`2025-12` currently). Under the planned refresh workflow (out of scope for the initial build):

1. Set a development cut (e.g., `2020-12`) so later years serve as a true out-of-time test.
2. Advance the cut one year at a time via a scheduled refresh (`run_refresh.py --cut YYYY-12`), reconciling only newly arrived loan-months and checking for historical restatements.
3. Run Module 7 monitoring first (stability, PD/LGD back-tests, traffic lights): Green triggers an ECL and capital rerun (Modules 4–5); Amber or Red triggers recalibration (Modules 2–3).

---

## Repository structure and naming

```text
.
├── README.md                                  # Generated from docs/readme_template.md by update_readme.py
├── update_readme.py                           # Refreshes README.md from DuckDB summary tables & TOML configs
├── settings.toml                              # Paths, quarter span, data_cut_month, DuckDB limits
├── regulatory_parameters.toml                 # Basel & IFRS 9 regulatory floors, correlation, DPD threshold
├── requirements.txt                           # Pinned Python dependencies
├── docs/
│   └── readme_template.md                     # Tokenised portfolio README template
└── residential_mortgages/
    ├── shared.py                              # Shared config, DuckDB connect(), Checks, record_run() in IST
    ├── 1_data/
    │   ├── README.md                          # Module 1 table contract, run order, and script commands
    │   ├── a_load_and_reconcile/              # Steps 1.01 – 1.04b (scripts/ and outputs/<sample|full>/)
    │   ├── b_data_review/                     # Step 1.05 built; Steps 1.06 – 1.12b planned
    │   ├── c_clean_data_and_defaults/         # Steps 1.13 – 1.20 (planned)
    │   ├── d_portfolio_analytics/             # Steps 1.21 – 1.30 (planned)
    │   └── e_model_inputs/                    # Steps 1.22b, 1.31 – 1.33 (planned)
    ├── 2_probability_of_default/              # Planned
    ├── 3_loss_and_exposure/                   # Planned
    ├── 4_ifrs9_provisions/                    # Planned
    ├── 5_capital/                             # Planned
    ├── 6_stress_testing/                      # Planned
    └── 7_model_risk/                          # Planned
```

- **Script numbering:** Every Module 1 script and notebook begins with a two-digit run-order prefix (`01_` through `37_`, with module runner `00_run_module_1.py`).
- **Plain credit risk names:** DuckDB tables and columns use terminology standard to credit analysts (`loans`, `loan_months`, `delinquency_months`, `zero_balance_code`, `exit_reason`, `default_episodes`).
- **Indian Standard Time (`_ist`):** Every execution timestamp and report timestamp is recorded in `Asia/Kolkata` (`started_at_ist`, `finished_at_ist`, `recorded_at_ist`).

---

## Quick start

### 1. Create the virtual environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Run built Module 1 steps on the sample database

```bash
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/01_set_up_database.py --sample
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/02_reconcile_to_load_log.py --sample
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/03_build_economic_data.py --sample
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/04_check_samples.py
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/05_build_provisional_outcome.py --sample
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/06_build_data_dictionary.py --sample
```

### 3. Run on the full database (analyst-executed)

Full-database runs are executed directly by the analyst after sample checks pass (omit `--sample`; Step 1.04 runs against the sample database with the full database attached read-only):

```bash
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/01_set_up_database.py
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/02_reconcile_to_load_log.py
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/03_build_economic_data.py
.venv/bin/python residential_mortgages/1_data/a_load_and_reconcile/scripts/05_build_provisional_outcome.py
.venv/bin/python residential_mortgages/1_data/b_data_review/scripts/06_build_data_dictionary.py
```

### 4. Refresh this README

```bash
# Refresh sample numbers and leave full-data placeholders
.venv/bin/python update_readme.py

# Include small summary tables from the full database (read-only)
.venv/bin/python update_readme.py --include-full
```

---

## Quality and controls

- **`PASS / WARN / FAIL` gate:** Each built script evaluates explicit data-quality, control-total, and business-logic checks using `Checks` in [shared.py](residential_mortgages/shared.py). Any `FAIL` aborts the transaction and exits non-zero.
- **IST audit log (`run_log`):** Each run records step ID, script name, database mode (`sample` or `full`), `data_cut_month`, `started_at_ist`, `finished_at_ist`, `checks_passed`, `checks_total`, `warnings`, and DuckDB version.
- **Independent review of every step:** Each completed step undergoes an independent technical review before the next step begins.
- **Known-answer tests:** Known-answer tests are included where a step defines them (e.g., Step 1.15 will validate default, cure, probation, and re-default episodes against hand-constructed synthetic test loans alongside sample checks).
- **Full-data safeguard:** Automated build runs operate strictly on `--sample` and never open `data/mortgages.duckdb` for writing; full-database execution remains under analyst control.

---

## Roadmap and later extensions

- **Immediate sequence:** Complete Module 1 stages `b` through `e` (Steps 1.06–1.33), followed sequentially by Modules 2 through 7.
- **Interactive dashboard (planned):** Streamlit dashboard approved, built after the Module 1 audit — a lightweight local app reading `data/mortgages.duckdb` and `data/mortgages_sample.duckdb` in read-only mode to inspect vintage curves, transition matrices, IFRS 9 allowance movements, capital ratios, and monitoring traffic lights.
- **Later extensions (post-core platform):** Multi-factor economic capital simulation (regional property correlation and income shocks), upward property valuation modelling with valuation confidence scores, and machine-learning challenger scorecards.

---

## Disclaimer and contact

- **Disclaimer:** This platform uses publicly available Fannie Mae Single-Family Loan Performance data and macroeconomic series solely for methodological demonstration and credit risk engineering illustration. All models, parameters, stress paths, and illustrative capital figures do not represent any bank's internal model, portfolio, or regulatory filing.
- **Author / Contact:** `[Author Name]` · `[Role / Title]` · `[GitHub / LinkedIn / Email]`
