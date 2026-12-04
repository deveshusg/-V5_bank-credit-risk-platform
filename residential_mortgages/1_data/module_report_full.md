# Module 1 report: what 26 years of mortgage data tell us (interim, steps 1.01-1.08)

**US residential mortgages (Fannie Mae), 2000-2025 · full database · data cut 2025-12 · interim report covering steps 1.01-1.08**

> This is an interim report written by hand from the full-run logs and outputs of steps 1.01-1.08. Step 1.33 writes the complete report and replaces this file when the full run ends. Default rates, losses and economy links come from steps 1.15 onwards and are not here yet.

---

## Executive summary

1. **The data are complete and tie to the source.** 57,597,528 loans and 3,314,483,004 loan-months in 104 quarters ($12.63 trillion lent) match the load ledger quarter by quarter on loans, loan-months and original balance. Loan IDs are unique, every monthly row belongs to a loan, every loan has history, and reporting months run from 2000-01 to the 2025-12 data cut.
2. **The working samples stand for the full book.** The 17,275-loan sample and the 10% development subset (5,759,759 loans) match the full data field by field and history by history. Every population stability index (PSI) is below 0.003, against a 0.10 limit.
3. **About 1 in 75 loans goes bad within two years, and the crisis vintages are four times worse.** On the provisional 24-month outcome, 1.35% of mature loans went bad (V4: 1.33%). The rate is 5.4% for 2007 loans and 5.2% for 2008, against 0.2-0.5% for 2010-2015. 2018-2019 loans reach 3-5% because their window runs into COVID forbearance, which step 1.25 separates out.
4. **The monthly history is clean.** 73% of loans have exited and 27% are active at the cut. Only 2 loans stop without an exit code, and only 0.02% have a gap in their history. None has rows after its exit.
5. **Missing data follow product history, not errors, but blanks carry risk.** Mortgage insurance fields are blank when there is no insurance, and some fields started only in later years. Loans with a blank credit score have 1.86 times the bad rate of the rest, so blank is kept as its own band and not filled in.

---

## What steps 1.01-1.08 deliver

| Stage | What it does | Why it matters to the bank | Evidence |
| --- | --- | --- | --- |
| a. Load and reconcile (1.01-1.04b) | Sets up the database, ties every quarter to the source files, builds the economy series as known at the time, checks the samples and builds a provisional outcome | Every later number traces back to the source, loan by loan | 104 of 104 quarters reconciled with no differences; 430 economy months; sample and subset PSI below 0.003 |
| b. Data review (1.05-1.08) | Data dictionary, data quality, monthly history and field profiles | Broken or misleading fields are found before any model uses them | 78 columns described; no duplicate or orphan keys; 6,716 impossible values flagged and left unchanged |

---

## Key insights

### 1. Reconciliation: nothing lost, nothing added

![House prices and unemployment](a_load_and_reconcile/outputs/full/house_prices_and_unemployment.png)

| Measure | Loaded | Ledger |
|---|---|---|
| Loans | 57,597,528 | 57,597,528 |
| Loan-months | 3,314,483,004 | 3,314,483,004 |
| Original balance | $12,629,831,311,000 | $12,629,831,311,000 |

All 104 parquet files have the same columns. The economy data run from 1991-01 with no gaps for 52 places. Every interpolated monthly house price was recomputed with no difference, and 144,134 loans in US territories use the national index. **So what:** later modules can rely on the counts without checking them again.

### 2. Bad loans cluster in the crisis vintages

| Acquisition year | Loans | Provisional 24-month bad rate |
|---|---|---|
| 2000-2003 | 13.5 million | 0.6-1.6% |
| 2006 | 1.1 million | 2.1% |
| 2007 | 1.2 million | 5.4% |
| 2008 | 1.5 million | 5.2% |
| 2010-2015 | 11.8 million | 0.2-0.5% |
| 2018 | 1.8 million | 3.2% |
| 2019 | 2.1 million | 5.0% |
| 2020-2022 | 11.6 million | 0.9-1.6% |

The 2018-2019 rates include missed payments under COVID forbearance, which were payment relief rather than credit failure. Most 2024-2025 loans are not yet observed. **So what:** vintage and era must stay in the PD models, and the real default definition in step 1.15 must handle forbearance.

### 3. Data quality: where the blanks are

![Missing share by acquisition year](b_data_review/outputs/full/missing_by_vintage.png)

| Field | Worst year | Blank share | Why |
|---|---|---|---|
| `mi_pct`, `mi_type` | 2010 | 92.8% | No mortgage insurance on the loan |
| `co_borrower_credit_score` | 2007 | 57.9% | Single borrower |
| `orig_classic_fico` | 2000 | 99.7% | Added to the files later |
| `property_valuation_method`, `io_first_pi_date` | 2000 | 100% | Added to the files later |
| `interest_only` | 2000 | 96.7% | Added to the files later |
| `orig_cltv` | 2000 | 25.0% | Early records |
| `dti` | 2004 | 6.1% | Early records |

24 of 33 origination fields are at most 5% blank in every year. Blank credit score (1.86 times the bad rate) and blank DTI (1.32 times) signal higher risk. Codes in all six categorical fields checked are documented Fannie Mae values. **So what:** blanks become their own band in scoring and are not filled in.

### 4. Monthly history

![Seasoning and gaps by acquisition year](b_data_review/outputs/full/seasoning_and_gaps_by_year.png)

- **Status at the cut:** 15,429,074 loans are active, 42,168,452 have exited and 2 stopped without an exit code.
- **Gaps:** 12,811 loans (0.0222%) have 89,849 missing months in all. They are concentrated in 2000-2008 vintages, and no loan from 2020 onwards has a gap.
- **First month seen:** the median loan is first seen 1 month after its first payment.
- **Servicer changes:** 34% of loans changed servicer at least once.

**So what:** roll rates and hazards can be built on the monthly records as they are. The gaps are too few to matter.

### 5. Field shapes and impossible values

![Origination field histograms](b_data_review/outputs/full/origination_field_histograms.png)

| Field | p5 | Median | p95 | Spikes |
|---|---|---|---|---|
| Credit score | 649 | 760 | 809 | none |
| LTV (%) | 35 | 75 | 95 | 80 (19% of loans), 95, 75, 90 |
| DTI (%) | 15 | 34 | 50 | none |
| Note rate (%) | 2.75 | 4.75 | 7.25 | ⅛-point grid (5.875, 4.875, 3.875 …) |
| Original balance ($) | 64,000 | 190,000 | 473,000 | 100,000, 200,000, 417,000 (old conforming limit), 150,000 |

- **Mix:** owner-occupied loans are 89.6% of the book, investors 6.6% and second homes 3.8%. Purchases are 38.9%, rate-term refinancing 33.7% and cash-out refinancing 27.3%.
- **Impossible values:** 6,323 loans have CLTV below LTV, 391 have DTI of 0 and 2 have terms of 36 and 48 months. They are recorded in `impossible_values` and not changed.

**So what:** LTV and balance bands should cut at the spikes, not across them.

---

## How far to trust these numbers

Every script checks its own results each time it runs and saves nothing unless all checks pass. On the full data, **all 9 steps from 1.01 to 1.08 passed** (96 checks), and key results are recomputed a second way inside each script.

The first full attempt at step 1.06 ran out of memory. Its distinct-key counts were rewritten so DuckDB can spill them to disk, and the step was rerun from the start and passed. No partial results were kept, because each script commits in a single transaction.

Warnings on the full run (none stops the run):

- **Step 1.02** published_totals: published totals file not provided.
- **Step 1.04b** good_late_start_loans: 2,210,656 (4.04% of good). These are good loans with fewer than 25 observed months and no exit code. They were first seen up to 6 months after the first payment, the usual delay before Fannie Mae buys a performing loan.
- **Step 1.06** missing_by_vintage, which compares the blank share in the worst year with the number of years above 5% blank:

  | Field | Worst year | Blank in worst year | Years above 5% blank |
  |---|---|---|---|
  | orig_cltv | 2000 | 25.0% | 1 of 26 |
  | dti | 2004 | 6.1% | 1 of 26 |
  | co_borrower_credit_score | 2007 | 57.9% | 26 of 26 |
  | mi_pct | 2010 | 92.8% | 26 of 26 |
  | interest_only | 2000 | 96.7% | 9 of 26 |
  | io_first_pi_date | 2000 | 100.0% | 26 of 26 |
  | mi_type | 2010 | 92.8% | 26 of 26 |
  | property_valuation_method | 2000 | 100.0% | 17 of 26 |
  | orig_classic_fico | 2000 | 99.7% | 25 of 26 |

- **Step 1.06** reporting_period_before_orig_date: 117 rows (0.0000%).
- **Step 1.08** impossible values:

  | Rule | Loans | Share of loans checked |
  |---|---|---|
  | cltv_below_ltv | 6,323 | 0.0110% |
  | dti_out_of_range | 391 | 0.0007% |
  | loan_term_out_of_range | 2 | 0.0000% |

---

## Open items

- **Steps 1.09-1.33** are still running on the full data. When the run ends, step 1.33 replaces this file with the complete report and writes `e_model_inputs/findings.md`.
- **Independent reviews** are due at the Module 1 audit: one review of the data checks (1.05-1.11b), and reviews of the later steps once they have run.

---

## Appendix: run of each step

Full database, latest run of each step. WARN means all checks passed with warnings.

| Step | Script | Checks passed / total | Warnings | Status |
|---|---|---|---|---|
| 1.01 | `01_set_up_database.py` | 8 / 8 | 0 | PASS |
| 1.02 | `02_reconcile_to_load_log.py` | 10 / 10 | 1 | WARN |
| 1.03 | `03_build_economic_data.py` | 7 / 7 | 0 | PASS |
| 1.04 | `04_check_samples.py` | 24 / 24 | 0 | PASS |
| 1.04b | `05_build_provisional_outcome.py` | 5 / 5 | 1 | WARN |
| 1.05 | `06_build_data_dictionary.py` | 8 / 8 | 0 | PASS |
| 1.06 | `07_check_data_quality.py` | 20 / 20 | 10 | WARN |
| 1.07 | `08_check_monthly_history.py` | 7 / 7 | 0 | PASS |
| 1.08 | `09_profile_fields.py` | 7 / 7 | 3 | WARN |
