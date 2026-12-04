# Bank Credit Risk Platform — US Residential Mortgages

[![Python](https://img.shields.io/badge/Python-{{badge.python}}-3776AB?logo=python&logoColor=white)](requirements.txt)
[![DuckDB](https://img.shields.io/badge/DuckDB-{{badge.duckdb}}-FFF000?logo=duckdb&logoColor=black)](requirements.txt)
[![Parquet](https://img.shields.io/badge/Storage-Parquet-2a78d6)](settings.toml)
[![IFRS 9](https://img.shields.io/badge/Accounting-IFRS%209%20(IASB)-0A66C2)](regulatory_parameters.toml)
[![Basel IRB](https://img.shields.io/badge/Capital-Basel%20Framework%20IRB-1B4F72)](regulatory_parameters.toml)
[![Status](https://img.shields.io/badge/Status-{{badge.status}}-2E86C1)](residential_mortgages/1_data/module_report_sample.md)

An end-to-end bank credit risk platform for US residential mortgages (Fannie Mae Single-Family Loan Performance, {{config.year_span}}), being built to cover the lifecycle from raw loan-level ingestion to **PD**, **LGD**, **EAD**, **IFRS 9 expected credit loss**, **Basel IRB regulatory capital**, **stress testing**, and **model risk management**.

> **Status:** {{module.1.progress}} in Module 1 (Data). Every script checks its own results each time it runs; scripts not yet run on the sample show "Yet to be run". Full-database runs are executed by the analyst. Last refreshed: **{{meta.refreshed_at_ist}}** ({{meta.mode}}).

## What this repo is and who it is for

This repository is a credit risk modelling and analytics platform being built on {{config.years_count}} years of public US residential mortgage loan performance data. All calculations will follow international **IFRS 9 (IASB)** accounting standards and the **Basel Framework** (CRE / RBC) without jurisdiction-specific overrides.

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
| Mortgage loans | {{sample.loans}} | {{full.loans}} | Stratified {{sample.sample_pct}} sample vs full Fannie Mae book |
| Monthly performance rows | {{sample.loan_months}} | {{full.loan_months}} | Sample filtered to `data_cut_month` (`{{config.data_cut_month}}`); full total as loaded in `load_log` |
| Original principal balance (UPB) | {{sample.orig_upb}} | {{full.orig_upb}} | At loan origination |
| Acquisition quarters | {{sample.quarters}} | {{full.quarters}} | Quarterly acquisition cohorts |
| Observation years | {{sample.years}} | {{full.years}} | Bounded by `data_cut_month` (`{{config.data_cut_month}}`) |
| State HPI series (FHFA) | {{sample.hpi_states}} | {{full.hpi_states}} | Distinct state codes in `state_house_prices` |
| Property states & territories (sample loans) | {{sample.loan_states}} | N/A (loan-level table not scanned) | Distinct `property_state` in sample `loans` |
| Macroeconomic months | {{sample.economy_months}} | {{full.economy_months}} | Fed funds, unemployment, national & state HPI |
| Sample representativeness (max PSI) | {{sample.max_psi}} | N/A | Population Stability Index across key risk drivers (`< 0.10` PASS) |

---

## How it works

### End-to-end architecture and data flow

The diagram under [What this repo is and who it is for](#what-this-repo-is-and-who-it-is-for) shows the target architecture across all seven modules. Data flows left to right: Module 1 builds one checked source of truth, Modules 2-3 estimate the risk parameters, Modules 4-5 turn them into provisions and capital, Module 6 stresses them, and Module 7 governs every model.

### Design principles

- **One source of truth in DuckDB:** Large loan and performance tables stay inside DuckDB (`data/mortgages.duckdb` and `data/mortgages_sample.duckdb`); scripts emit only compact CSV summaries and 300-DPI charts.
- **Automated checks in every script:** Built scripts run data writes and `PASS / WARN / FAIL` assertions inside a single atomic transaction (`Checks` in [shared.py](residential_mortgages/shared.py)) and commit only if every check passes.
- **Sample-first, analyst-controlled full runs:** Scripts that read loan data support `--sample` for verification on a representative sample (`{{sample.loans}}` loans, {{sample.sample_pct}} of the full book) before the analyst runs the full book by hand.
- **Relative paths and central configuration:** All paths, DuckDB resource bounds, and cutoff dates live in [settings.toml](settings.toml); regulatory floors and citations live in [regulatory_parameters.toml](regulatory_parameters.toml).
- **Data-cut boundary:** Loan-month queries respect `data_cut_month` (`{{config.data_cut_month}}`) so post-cutoff performance never enters historical metrics or outcome windows.
- **IFRS 9 and Basel only:** General international standards apply throughout, with every regulatory paragraph tracked and confirmed prior to model implementation.
- **Independent review and known-answer tests:** Each completed build step undergoes an independent technical review, with known-answer tests where a step defines them (e.g., default definition in Step 1.15).

---

## Module roadmap

| Module | Business question it will answer | Key outputs | Regulation | Status |
| --- | --- | --- | --- | --- |
| **1. Data** | Is the portfolio history complete, leakage-free, reconciled, and ready for modelling? | Reconciled DuckDB tables, economic lags, default episodes, current LTV, snapshots, feature base, model samples | CRE36.68-69, CRE36.73, CRE36.82, CRE20.74-75, IFRS 9 B5.5.37 | {{module.1.status}} |
| **2. Probability of Default** | What is each borrower's 12-month and through-the-cycle default probability? | Application & behavioural scorecards, PIT & TTC PD, 15-grade master rating scale, validation report | CRE32.58, CRE36.67, CRE36.82, CRE36.122-127 | {{module.2.status}} |
| **3. Loss & Exposure** | How much is exposed at default and how much is lost after cures and collateral recovery? | Workout & component downturn LGD, EAD with unpaid interest, EL-to-ECL bridge | CRE36.76, CRE36.83, CRE32.59, CRE35.8-35.9 (verify) | {{module.3.status}} |
| **4. IFRS 9 Provisions** | What lifetime expected credit loss must be held across stages and economic scenarios? | Stage 1/2/3 allocation, competing-risk lifetime PD, 50/25/25 scenario ECL, movement waterfall | IFRS 9 B5.5.43, B5.5.44; 5.4.1(b), 5.5.3, 5.5.5, 5.5.9, 5.5.11, 5.5.17, Appendix A (verify) | {{module.4.status}} |
| **5. Basel Capital** | How much regulatory and economic capital does the mortgage book require? | Standardised, Foundation IRB and Advanced IRB RWA, 72.5% output floor, buffers, RAROC against 10% hurdle | CRE20.71-20.87 (verify), CRE31.3, CRE31.14, CRE32.58-32.59, RBC90.1, RBC30 (verify) | {{module.5.status}} |
| **6. Stress Testing** | How do losses and CET1 behave under a severe recession, and what breaks the bank? | Macro satellite models, 5-year severe recession P&L / CET1 path, reverse stress shock | RBC20 (verify), BCBS Stress Testing Principles 2018 (verify) | {{module.6.status}} |
| **7. Model Risk** | Are all models documented, independently validated, and monitored on an ongoing basis? | Model inventory, conceptual soundness notes, back-tests, traffic-light monitoring | CRE36.122-127 | {{module.7.status}} |

---

## Module 1: Data in detail

Module 1 ([residential_mortgages/1_data/README.md](residential_mortgages/1_data/README.md)) is organised into five sequential stages and {{module.1.total_scripts}} numbered scripts (run in order by `00_run_module_1.py`). Current progress: **{{module.1.progress}}**.

### Stage overview

| Stage folder | Steps | Purpose |
| --- | --- | --- |
| `a_load_and_reconcile` | 1.01 – 1.04b | Set up DuckDB schema, reconcile to load log, build lagged macro series, verify sample/subset, build provisional early screen |
| `b_data_review` | 1.05 – 1.12b | Data dictionary, quality & history checks, univariate/bivariate screens, era/geography stability, leakage audit, feature catalogue |
| `c_clean_data_and_defaults` | 1.13 – 1.20 | Clean typed tables, monthly roll-forward bridges, default episodes & cures, roll rates, emergence, vintage curves, current LTV, book snapshots |
| `d_portfolio_analytics` | 1.21 – 1.30 | Population waterfall, loan-month features, segmentation, default losses, forbearance, macro links, cycle, mix, representativeness, survivorship |
| `e_model_inputs` | 1.22b, 1.31 – 1.33 | Feature waterfall (+ walkthrough notebook), deterministic PD/LGD/EAD model samples, Module 1 findings, consolidated module report |

### Complete {{module.1.total_scripts}}-script run order

{{module.1.run_order_built_table}}

{{module.1.run_order_planned_details}}

---

## Expected outputs per module

As Modules 1 through 7 are built, this table will populate with headline metrics across the sample and full portfolios (entries marked `Yet to be built` correspond to unbuilt steps):

| Module | Headline metric / deliverable | Sample | Full database |
| --- | --- | --- | --- |
| **1. Data** | Provisional 24-month bad rate (Step 1.04b early screen; replaced by Step 1.15) | {{sample.provisional_bad_rate_mature}} | {{full.provisional_bad_rate_mature}} |
| **1. Data** | Default episodes identified (Step 1.15) | {{sample.default_episodes}} | {{full.default_episodes}} |
| **1. Data** | Cure rate across default episodes (Step 1.15) | {{sample.cure_rate}} | {{full.cure_rate}} |
| **1. Data** | Long-run 12-month default rate (Step 1.20) | {{sample.default_rate_12m}} | {{full.default_rate_12m}} |
| **2. PD** | Out-of-time PD Gini (application & behavioural) | {{sample.pd_oot_gini}} | {{full.pd_oot_gini}} |
| **2. PD** | Out-of-time Kolmogorov-Smirnov (KS) | {{sample.pd_oot_ks}} | {{full.pd_oot_ks}} |
| **2. PD** | Master rating scale (15 grades, central tendency) | {{sample.pd_rating_grades}} | {{full.pd_rating_grades}} |
| **2. PD** | Through-the-cycle long-run PD anchor | {{sample.pd_ttc_rate}} | {{full.pd_ttc_rate}} |
| **3. LGD & EAD** | Downturn LGD (with 5% regulatory floor) | {{sample.downturn_lgd}} | {{full.downturn_lgd}} |
| **3. LGD & EAD** | EAD unpaid-interest uplift at default | {{sample.ead_uplift}} | {{full.ead_uplift}} |
| **3. LGD & EAD** | Expected loss vs IFRS 9 ECL bridge | {{sample.el_vs_ecl_bridge}} | {{full.el_vs_ecl_bridge}} |
| **4. IFRS 9** | Total IFRS 9 ECL allowance | {{sample.total_ecl}} | {{full.total_ecl}} |
| **4. IFRS 9** | ECL by stage (Stage 1 / Stage 2 / Stage 3) | {{sample.ecl_by_stage}} | {{full.ecl_by_stage}} |
| **4. IFRS 9** | Probability-weighted ECL (50% base / 25% upside / 25% downside) | {{sample.ecl_weighted}} | {{full.ecl_weighted}} |
| **4. IFRS 9** | Opening-to-closing allowance movement waterfall tie-out | {{sample.ecl_waterfall_tie}} | {{full.ecl_waterfall_tie}} |
| **5. Basel Capital** | RWA under Standardised vs Foundation IRB vs Advanced IRB | {{sample.irb_vs_std_rwa}} | {{full.irb_vs_std_rwa}} |
| **5. Basel Capital** | Output floor impact (72.5% phase-in) | {{sample.output_floor_impact}} | {{full.output_floor_impact}} |
| **5. Basel Capital** | Portfolio RAROC vs 10% hurdle | {{sample.portfolio_raroc}} | {{full.portfolio_raroc}} |
| **6. Stress Testing** | Minimum CET1 ratio under 5-year severe recession | {{sample.stressed_cet1_min}} | {{full.stressed_cet1_min}} |
| **6. Stress Testing** | Reverse stress breaking-point shock (CET1 < 4.5%) | {{sample.reverse_stress_shock}} | {{full.reverse_stress_shock}} |
| **7. Model Risk** | Registered models in inventory | {{sample.mrm_models_registered}} | {{full.mrm_models_registered}} |
| **7. Model Risk** | Open validation findings | {{sample.mrm_findings}} | {{full.mrm_findings}} |
| **7. Model Risk** | Ongoing monitoring traffic lights (Green / Amber / Red) | {{sample.mrm_traffic_lights}} | {{full.mrm_traffic_lights}} |

---

## Results so far

### The one-year default rate through the cycle

This is the number every later module is anchored to: the share of performing loans that default within the next 12 months, for every December book since 2000. Its long-run average calibrates the through-the-cycle PD (Module 2); the peak years define the downturn for LGD (Module 3) and the severe scenario in stress testing (Module 6).

{{top.visual}}

### Step by step

All Module 1 steps are built and pass their checks on the sample database (per-step numbers in the [Module 1 report](residential_mortgages/1_data/module_report_sample.md)). The first steps in more detail:

- **Database setup and schema validation (Step 1.01):** `{{sample.loans}}` loans and `{{sample.loan_months}}` loan-months covering `{{sample.quarters}}` with `{{sample.orig_upb}}` in original UPB; legacy tables renamed to plain analyst names and `loan_months` view repointed to relative Parquet paths.
- **Load-log reconciliation (Step 1.02):** `{{sample.reconcile_quarters_checked}}` acquisition quarters reconciled against `load_log`. Its only warning is `"published totals file not provided"` (Fannie Mae published quarter totals have not yet been supplied).
- **Macroeconomic series & publication lags (Step 1.03):** Rebuilt `{{sample.economy_months}}` monthly macro rows and `{{sample.state_hpi_rows}}` quarterly state HPI rows across `{{sample.state_hpi_series}}` (`{{sample.state_hpi_span}}`), with known-at lagged columns preventing look-ahead bias. Over `{{config.year_span}}`, national FHFA HPI ranged from `{{sample.hpi_min_2000_2025}}` to `{{sample.hpi_max_2000_2025}}`, unemployment peaked at `{{sample.unemp_peak}}` (`{{sample.unemp_peak_date}}`), and the fed funds rate ranged over `{{sample.fedfunds_range}}`.
- **Sample & 10% subset verification (Step 1.04):** Automated representativeness and integrity checks passed (`{{sample.sample_checks_passed}}`, `{{sample.sample_checks_mismatches}}` origination or monthly-history mismatches against the full dataset); maximum Population Stability Index across credit score, LTV, DTI, note rate, UPB, occupancy, loan purpose, and state is `{{sample.max_psi}}`.
- **Provisional 24-month early screen (Step 1.04b):** Among the `{{sample.loans}}` sample loans, `{{sample.prov_bad}}` reached provisional bad within 24 months, `{{sample.prov_good}}` stayed good, `{{sample.prov_excluded}}` were excluded, and `{{sample.prov_not_yet_observed}}` have not yet completed their 24-month window (`{{sample.provisional_bad_rate_mature}}` mature bad rate; peak mature acquisition cohort `{{sample.prov_peak_year}}` at `{{sample.prov_peak_year_rate}}`). This provisional screen is used solely for Steps 1.06–1.11 and will be replaced by the regulatory default definition in Step 1.15.
- **Data dictionary and grain checks (Step 1.05):** Maintained the `{{sample.glossary_fields}}`-field Fannie Mae glossary layout reference (`residential_mortgages/1_data/b_data_review/fannie_mae_layout.csv`) and built `data_dictionary` across `{{sample.dict_fields}}` columns (`{{sample.dict_loans_fields}}` in `loans`, `{{sample.dict_loan_months_fields}}` in `loan_months`) with decade fill rates, bounds, and grain checks.

![Monthly loan field fill rates by decade](residential_mortgages/1_data/b_data_review/outputs/sample/monthly_fill_rate_by_decade.png)

### Module 1 Data - economic backdrop

![US house prices and unemployment, {{config.year_span}}](residential_mortgages/1_data/a_load_and_reconcile/outputs/sample/house_prices_and_unemployment.png)

House prices drive property values, current LTV and loss given default; unemployment drives defaults. Both feed the IFRS 9 scenarios (Module 4) and the stress tests (Module 6).

---

## Regulatory framework

### Core regulatory parameters (`regulatory_parameters.toml`)

{{reg.table}}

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

- **Loan origination & monthly performance:** Fannie Mae Single-Family Loan Performance dataset covering **{{config.first_quarter}} to {{config.last_quarter}}** ({{config.quarters_count}} quarterly acquisition cohorts, bounded by `data_cut_month = {{config.data_cut_month}}`).
- **Macroeconomic series:** Federal Reserve Economic Data (FRED) monthly `FEDFUNDS` and `UNRATE`, plus Federal Housing Finance Agency (FHFA) Purchase-Only House Price Index (`hpi_master.csv`) at national monthly and {{sample.state_hpi_series}} quarterly levels from {{sample.state_hpi_start_year}} onwards.

### What is excluded from git and how to obtain it

All raw data files and DuckDB database binaries sit under `data/`, which is excluded from version control via `.gitignore`:

- `data/mortgages.duckdb`: full DuckDB database (loan origination table, metadata, and `loan_months` view over Parquet).
- `data/mortgages_sample.duckdb`: self-contained {{sample.sample_pct}} stratified sample DuckDB database (`{{sample.loans}}` loans, `{{sample.loan_months}}` loan-months).
- `data/raw/parquet/`: {{config.quarters_count}} quarterly Parquet files (`{{config.first_quarter}}`–`{{config.last_quarter}}`).
- `data/raw/macro/` and `data/raw/references/`: downloaded FRED/FHFA CSV files and the Fannie Mae glossary/reference documents.

To replicate locally, register and download the Fannie Mae Single-Family Loan Performance dataset from Fannie Mae Data Dynamics, download `FEDFUNDS`, `UNRATE` (FRED), and `hpi_master.csv` (FHFA) into `data/raw/macro/`, convert quarterly CSVs to `data/raw/parquet/`, and configure paths in [settings.toml](settings.toml).

### Data cut and yearly refresh plan (out of scope now)

Loan-month queries respect `data_cut_month` in [settings.toml](settings.toml) (`{{config.data_cut_month}}` currently). Under the planned refresh workflow (out of scope for the initial build):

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
