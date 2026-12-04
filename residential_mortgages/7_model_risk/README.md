# Module 7: Model Risk Management

Module 7 keeps the register of every model built in Modules 2-6 and documents, validates and monitors them. It reads results only from the tables and READMEs of Modules 1-6 and never refits a model; anything recomputed differently is labelled benchmarking. Every finding has an id, a severity (high / medium / low), evidence (table, column, value), an owner role and a remediation. The documents are Markdown files under `outputs/<sample|full>/`, written from the tables so they refresh on every run. Regulation: IRB validation CRE36.122-36.127 (checked); everything else (verify).

## Inputs

- `run_log` and every model table of Modules 2-6 (listed per model in `model_inventory.input_tables` / `output_tables`).
- The module READMEs for purpose, regulatory basis, assumptions and alternatives (from step 7.2).

## Run order

Module runner: `residential_mortgages/7_model_risk/00_run_module_7.py` (`--from <step>` resumes part-way). All timestamps are in Indian Standard Time (`Asia/Kolkata`, columns ending `_ist`).

| Step | Script | Status | What it does |
| --- | --- | --- | --- |
| 7.1 | `scripts/01_build_model_inventory.py` | Built | Model register across Modules 2-6 with risk tier, owner, run status and the model-to-model dependency graph |
| 7.2 | `scripts/02_write_conceptual_soundness.py` | Built | One conceptual soundness document per tier 1-2 model and the findings log |
| 7.3 | `scripts/03_write_validation_reports.py` | Built | Validation report per tier 1-2 model with outcomes, benchmarking, traffic lights and rating |
| 7.4 | `scripts/04_build_monitoring_dashboard.py` | Built | Ongoing monitoring metrics over time with traffic lights |

## How to run

```bash
.venv/bin/python residential_mortgages/7_model_risk/00_run_module_7.py --sample   # sample database
.venv/bin/python residential_mortgages/7_model_risk/00_run_module_7.py            # full database (run by hand)
```

## Tables

| Name | What it holds | Built by |
| --- | --- | --- |
| `model_inventory` | One row per model: id, name, module, steps, scripts, output and input tables, uses, kind (estimate / calculator / benchmark / descriptive), method, risk tier and the tier rule, owner and validator roles, last run (IST), sample and full run status (from this database's `run_log`), open findings (filled by 7.3 in `model_inventory_status`) | Step 7.1 |
| `model_dependencies` | One row per model-to-model edge: from model, to model, the table that links them | Step 7.1 |
| `conceptual_soundness` | Per tier 1-2 model and section (purpose, regulatory basis, method, data and population, key assumptions, limitations, alternatives considered, conclusion): status complete / gap and note | Step 7.2 |
| `model_findings` | Findings log: id, model, source step, severity, text, evidence table, column and value, evidence source (README line or table), owner role, remediation, status | Step 7.2 (7.3 appends) |
| `validation_results` | Per tier 1-2 model and test: metric rule, value, threshold, light (`n/a` for benchmarks, `grey` when no outcome metric is stored), source and source table | Step 7.3 |
| `validation_ratings` | Per tier 1-2 model: open findings by severity and the overall rating with its rule | Step 7.3 |
| `model_inventory_status` | `model_inventory` with the open findings count and rating (7.1's table is not edited) | Step 7.3 |
| `monitoring_metrics` | Per model, dimension (stability, discrimination, calibration, back-test, level), series, metric rule and snapshot (or default year): value and light | Step 7.4 |
| `monitoring_summary` | Per model and series: latest snapshot, value and light, trend against the three previous points, number of points and red points | Step 7.4 |

## Shared helpers (`model_risk_common.py`)

- Traffic-light rules in one block with sources: Gini (green >= 0.50, red < 0.35), PSI (green <= 0.10, red >= 0.25), binomial p-value (green >= 0.05, red < 0.01), back-test relative error (green <= 10%, red >= 25%), out-of-time RMSE share (green <= 25%, red >= 50%). Missing values are grey.
- Tier rule: tier 1 is an estimate or calculator used directly for regulatory capital or IFRS 9 provisions; tier 2 is any other estimate, calculator or benchmark; tier 3 is descriptive.
- Finding id `F-<step>-<model>-<nnn>` and a Markdown table writer.
- Self-tests: 10 traffic-light boundary cases; the tier rule, id format and Markdown escaping.

## Scripts

### Step 7.1 — Model inventory (`scripts/01_build_model_inventory.py`)

The register is typed in the script from the module READMEs: one entry per model with its steps, scripts, input and output tables, uses, kind and method. The script adds the risk tier by the rule, the owner and validator roles, and the last run and run status per database from `run_log`. Dependencies are derived: model A feeds model B when an output table of A is an input table of B. 6 checks: the shared self-tests; every Module 2-6 script in `run_log` maps to a model; every listed input and output table exists; the dependency graph has no cycle (topological sort); the tier rule recomputed.

```bash
.venv/bin/python residential_mortgages/7_model_risk/scripts/01_build_model_inventory.py --sample
.venv/bin/python residential_mortgages/7_model_risk/scripts/01_build_model_inventory.py
```

### Step 7.2 — Conceptual soundness (`scripts/02_write_conceptual_soundness.py`)

It writes one document per tier 1-2 model to `outputs/<db>/conceptual_soundness/<model_id>.md` from the tables and the module READMEs. Each section has a defined source:
- **Purpose and method**: the inventory.
- **Regulatory basis**: paragraphs cited in the model's own README sections, else in the module's regulation section or introduction.
- **Data and population**: row and snapshot counts of the output tables.
- **Key assumptions**: README sentences that state an assumption, proxy, simplification or illustrative choice, each with its README line.
- **Limitations**: README sentences on weaknesses plus the five largest `data_limits` items.
- **Alternatives considered**: README sentences on challengers, benchmarks and sensitivities.
- **Conclusion**: the stated model verdict (bold verdict words after "verdict" or "assessment status", worst colour wins). Module 2 models without their own verdict use the overall verdict in `pd_model_verdict`.

Findings:
- every missing section (severity by section);
- every amber (medium) or red (high) verdict;
- every amber or red PD approval criterion in `pd_model_verdict`.

5 checks: the shared self-tests; every tier 1-2 model has a document with all eight sections; every gap is a finding; every evidence table and column, and every table cited in a document, exists.

```bash
.venv/bin/python residential_mortgages/7_model_risk/scripts/02_write_conceptual_soundness.py --sample
.venv/bin/python residential_mortgages/7_model_risk/scripts/02_write_conceptual_soundness.py
```

### Step 7.3 — Validation reports (`scripts/03_write_validation_reports.py`)

It writes one report per tier 1-2 model to `outputs/<db>/validation/<model_id>.md`. Each report has:
- the conceptual review summary from 7.2;
- outcomes analysis with traffic lights by the 7.1 rules:
  - out-of-time Gini and PSI from Module 2's `pd_validation_results`;
  - the lowest out-of-time capital PD binomial p-value by grade;
  - the EAD-weighted LGD back-test (predicted / realised - 1) on mature test and out-of-time episodes from `lgd_predictions`;
  - the satellite model's out-of-time RMSE share from `satellite_fit`;
  - the implementation pass rate of every model's latest run from `run_log`;
- benchmarking from results already in the modules (A-IRB against standardised, F-IRB against A-IRB, economic against A-IRB capital, Vasicek challenger against the ARDL); nothing is refitted;
- the findings log;
- the overall rating.

An estimate with no outcome metric stored in a table gets a grey light and a finding (medium for tier 1). Red lights become high findings and amber medium. The rating rule: any open high finding -> unsatisfactory; any other open finding -> satisfactory with findings; none -> satisfactory. IRB models cite CRE36.122-36.127 (checked). 6 checks: the shared self-tests; every metric equals its source recomputed through a separate pandas path (single cells exactly); every light recomputed; the rating rule recomputed; open findings in `model_inventory_status` equal the log.

```bash
.venv/bin/python residential_mortgages/7_model_risk/scripts/03_write_validation_reports.py --sample
.venv/bin/python residential_mortgages/7_model_risk/scripts/03_write_validation_reports.py
```

### Step 7.4 — Monitoring dashboard (`scripts/04_build_monitoring_dashboard.py`)

It builds monitoring series over every December and the last 24 month-ends where the source has them:
- **Stability**: PSI of the application and behavioural scores and of the grade mix per snapshot. It uses exactly Module 2's definition (20-point score bands or grades, model-sample train rows as the baseline, `pd_common.compute_psi`), so the latest value equals Module 2's validation.
- **Discrimination**: Gini per mature snapshot, by Mann-Whitney ranks in SQL with ties averaged.
- **Calibration**: predicted against observed default rate per mature snapshot with an exact binomial test. The PIT PD test is two-sided. The capital PD test is one-sided (under-prediction only), because conservatism is intended.
- **Back-test drift**: the LGD predicted / realised - 1 by default year; for staging, the Stage 2 / Stage 1 default-rate ratio.
- **Level**: ECL coverage by stage, the regulatory EL rate and RWA density under each approach.

Lights follow the 7.1 rules. Each tier 1 model has its own list of monitoring dimensions (PD models: stability, discrimination and calibration; LGD, EAD and IFRS 9 estimates: back-test; ECL and capital calculators: level). A missing dimension becomes a low finding saying why. 6 checks:
- the shared self-tests;
- the latest grade PSI, PIT PD Gini and binomial p recomputed in pandas from `pd_final`;
- the latest score and grade PSI equal Module 2's `pd_validation_results`;
- every light recomputed;
- every required tier 1 dimension has a metric or a finding.

Run order matters: 7.3 rebuilds the findings log from the 7.2 rows, and 7.4 adds its own rows after the 7.3 ratings. The runner keeps that order.

```bash
.venv/bin/python residential_mortgages/7_model_risk/scripts/04_build_monitoring_dashboard.py --sample
.venv/bin/python residential_mortgages/7_model_risk/scripts/04_build_monitoring_dashboard.py
```

## Results (sample database, data cut `2025-12`)

### Step 7.1 — Model inventory

- **Register**: `21` models, `15` tier 1 (scorecards, PIT and TTC PD, workout, downturn LGD and EAD, EL, staging, lifetime PD, forward LGD/EAD, scenario ECL, standardised, A-IRB and output floor calculators), `5` tier 2 (F-IRB benchmark, economic capital, the three stress models) and `1` tier 3 (allowance waterfall).
- **Dependencies**: `61` table links (`50` distinct model pairs) and no cycle. The A-IRB calculator and the stress projection have the most inputs.
- **Run status**: all `21` models passed their latest sample run. Full run status reads `not run` in the sample database because each database keeps its own `run_log`; the full database shows its own status when 7.1 runs there.
- **Execution status**: **6 of 6** checks passed, **0** warnings.
- **Outputs**: `outputs/sample/model_inventory.csv`, `outputs/sample/model_inventory.md`, `outputs/sample/model_dependencies.png`.

### Step 7.2 — Conceptual soundness

- **Documents**: `20` (all tier 1-2 models); `151` of `160` sections complete.
- **Gaps (9)**: no alternatives recorded for EAD, EL, lifetime PD, scenario ECL and the standardised calculator (low); no key assumptions found for the application scorecard and PIT PD (medium); no colour verdict for forward LGD/EAD ("not assessed separately") or A-IRB ("inherits" Modules 2-3) (medium).
- **Findings**: `26` (high `3`, medium `18`, low `5`):
  - the two red PD approval criteria (largest Gini drop to out-of-time, latest-snapshot PSI);
  - the red RAROC verdict in 5.5;
  - amber verdicts for the Module 2 PD system, workout and downturn LGD, lifetime PD, scenario ECL and the three stress models;
  - the gaps above.
- **Execution status**: **5 of 5** checks passed, **0** warnings.
- **Outputs**: `outputs/sample/conceptual_soundness/<model_id>.md` (20 files), `outputs/sample/conceptual_soundness_summary.csv`.

### Step 7.3 — Validation reports

- **Metrics**: `41` (green `26`, amber `1`, red `2`, grey `8`, benchmarks `4`). All `20` implementation pass rates are green.
- **Red**:
  - grade distribution PSI train vs latest snapshot `0.555` (TTC PD / master scale): the 2025 book sits in different grades from the development book;
  - out-of-time LGD back-test: predicted `12.2%` against realised `3.1%` on only `19` mature episodes after the house price boom.
- **Amber**: satellite out-of-time RMSE share `0.30`.
- **Grey** (no outcome back-test stored as a table): EAD, downturn LGD, staging, lifetime PD (back-test only in a CSV), forward LGD/EAD, economic capital, stress projection and reverse stress.
- **Ratings**:
  - unsatisfactory: `3` (M2-TTC: red PSI plus the red Gini-drop and PSI criteria from 7.2; M3-LGD: red out-of-time back-test; M5-EC: red RAROC verdict);
  - satisfactory with findings: `15`;
  - satisfactory: `2` (F-IRB benchmark, output floor).
- **Findings log**: `37` (`26` from 7.2, `11` from 7.3).
- **Execution status**: **6 of 6** checks passed, **0** warnings.
- **Outputs**: `outputs/sample/validation/<model_id>.md` (20 files), `outputs/sample/validation_results.csv`, `outputs/sample/model_findings.csv`.

### Step 7.4 — Monitoring dashboard

- **Series**: `19` series with `713` points over `11` tier 1 models; `11` series carry lights (latest: `9` green, `2` red).
- **Red**:
  - the grade distribution PSI is `0.555` at December 2025 and red in `31` of `48` snapshots, mostly in 2023-2025: the book has moved across grades since development;
  - the LGD back-test by default year is red at its latest mature year (realised LGD near zero after the house price boom).
- **Green**: score PSIs are low (`0.04`). Gini never falls below `0.65` for the behavioural score, PIT PD and capital PD in any mature snapshot, though the latest values are below their recent average. The application score Gini drops to `0.42` (amber in `7` snapshots). PIT PD calibration p is `0.63`. Capital PD was under-predicted (red) only at December 2008, ahead of the crisis defaults of 2009.
- **Monitoring gaps (4 low findings)**: no stored series for EAD (the stored drift ratio is not comparable with the EAD factor), downturn LGD, lifetime PD (back-test in a CSV only) and forward LGD/EAD.
- **Execution status**: **6 of 6** checks passed, **0** warnings.
- **Outputs**: `outputs/sample/monitoring_summary.csv`, `outputs/sample/monitoring_report.md`, `outputs/sample/monitoring_dashboard.png`.
