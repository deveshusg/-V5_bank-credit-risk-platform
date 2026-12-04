# Module 1 report: what {{book.years}} years of mortgage data tell us

**US residential mortgages (Fannie Mae), {{book.first_year}}-{{book.last_year}} · {{run.database}} database · data cut {{run.cut}} · written {{run.written_ist}} IST**

> Module 1 turns raw loan files into one checked, leakage-free history that every later model stands on: who borrowed, how they behaved, when they defaulted, what was lost, and how all of it moved with the economy. This report sets out what we learned and why it matters for the bank.

---

## Executive summary

1. **The book is safer today than before the crisis.** {{book.loans}} loans and {{book.loan_months}} loan-months ({{book.orig_upb}} lent). The average credit score of today's book is {{mix.score_today}} against {{mix.score_2006}} in December 2006; cash-out refinancing has fallen from {{mix.cashout_2006}} to {{mix.cashout_today}} of the balance.
2. **Defaults are rare in normal years and several times higher in a crisis.** The long-run one-year default rate is **{{pd.lra}}** ({{pd.lra_ex}} without 2007-2010), peaking at **{{pd.peak}}** for the December {{pd.peak_year}} book. Downturn years: {{pd.downturns}}. Loans default within 24 months of their first payment in {{pd.bad_24m}} of cases. This anchors the through-the-cycle PD in Module 2.
3. **When a loan ends in a forced sale, the bank loses {{lgd.loss_rate}} of the balance.** That is the observed loss ratio over credit exits (sales in the last 6 months left out), not an LGD estimate; the sale comes a median {{lgd.months_to_sale}} months later. Losses grow with the loan-to-value at default: {{lgd.ltv_low}} up to {{lgd.ltv_high}}.
4. **What tells us most.** The strongest warning signs in the monthly history are {{drivers.top}}; at application, credit score separates good from bad loans {{drivers.score_spread}} times over, against {{drivers.ltv_spread}} times for loan-to-value.
5. **House prices move against defaults.** The national house price change is most strongly linked to the default rate {{econ.hpi_lead}} months earlier (correlation {{econ.hpi_r}}; an association, not a forecast), a candidate stress lever for Module 6. Loans prepay at a CPR of {{prepay.cpr}} in the largest origination era ({{prepay.era}}). COVID forbearance would have added {{econ.covid_avoided}} defaults that were payment relief, not credit failure; we keep both views.

---

## What Module 1 delivers

| Stage | What it does | Why it matters to the bank | Evidence |
| --- | --- | --- | --- |
| a. Load and reconcile | Loads every quarter, ties it to the source files, builds the economy series as known at the time | Every later number traces back to the source, loan by loan | {{a.evidence}} |
| b. Data review | Checks quality, history and leakage field by field; builds the feature catalogue | Models cannot use information they would not have had, and weak or broken fields are kept out | {{b.evidence}} |
| c. Clean data and defaults | Applies the default definition (Basel CRE36, IFRS 9), cures, current LTV and the yearly book with its one-year outcome | One agreed answer to "did this loan default, and when" for PD, LGD, IFRS 9 and capital | {{c.evidence}} |
| d. Portfolio analytics | Measures behaviour, losses, the economy links, the book mix and how representative today is | Shows where risk sits and where history is thin, before any model is built | {{d.evidence}} |
| e. Model inputs | Fixes the feature set, splits the samples, writes the hand-off | Modules 2-7 start from the same tested inputs | {{e.evidence}} |

---

## Key insights

### 1. The default rate through the cycle

![One-year default rate by December book]({{chart.default_rate}})

The one-year default rate stayed near {{pd.lra_ex}} in normal years and jumped to {{pd.peak}} for the {{pd.peak_year}} book. The 12-month default rate was above its long-run average for {{cycle.months_2008}} months in the 2008 episode and, once COVID relief is allowed for, {{cycle.months_2020}} months in the 2020 episode. **So what:** the PD models need a long-run anchor and a downturn view, not just recent years.

### 2. Loans written before the crisis carried the losses

![Cumulative default by origination year]({{chart.vintages}})

The worst vintage, {{vintage.worst_year}}, reached {{vintage.worst}} cumulative default within ten years, against {{vintage.recent}} for loans written in 2010-2015. **So what:** when and how a loan was written matters as much as the borrower; vintage and era stay in the models.

### 3. What drives default

![Default rate by credit score and LTV]({{chart.grid}})

Default rates run from {{drivers.score_low}} for the weakest credit scores to {{drivers.score_high}} for the strongest. The strongest single signals in the monthly history are {{drivers.top}}. **So what:** application PD leans on credit score; behavioural PD leans on recent payment history.

### 4. What happens after default

![Loss rate by current LTV at default]({{chart.loss}})

{{lgd.cure_3}} of loans that reach three months behind are current again within a year. When a loan does go to sale, the property fetches {{lgd.discount}} less than its indexed value. **So what:** LGD must model cures and the forced-sale discount, and lean on current LTV.

### 5. How the book moves with the economy

![Default rate, unemployment and house prices]({{chart.economy}})

The default rate is most strongly linked to house prices {{econ.hpi_lead}} months earlier; the 2006-2012 fall took national prices down {{econ.us_fall}}, and up to {{econ.neg_equity}} of the balance ended in negative equity. **So what:** the stress scenarios in Module 6 should start from house prices.

### 6. How today's book differs from history

![Population stability by driver]({{chart.psi}})

Today's book differs most from history in {{rep.top_shift}} (PSI {{rep.top_psi}}); {{rep.thin_bands}} bands of today's book have little history behind them. **So what:** these gaps feed the margin of conservatism and the monitoring baselines in Module 7.

---

## What this means for the next modules

| Module | Takes from Module 1 | Key numbers |
| --- | --- | --- |
| 2. Probability of default | Model samples, yearly books, monthly features, feature catalogue | Long-run default rate {{pd.lra}}; train / test default rate {{samples.pd_train}} / {{samples.pd_test}} |
| 3. Loss and exposure | Credit-exit losses, cures, LTV at default, balance drift | Credit-exit loss ratio {{lgd.loss_rate}}; balance at default {{samples.ead_ratio}} of the balance a year earlier |
| 4. IFRS 9 provisions | Monthly hazards, roll rates, 30-day evidence, cure rates | Loans first 1 month behind default within a year in {{ifrs9.one_behind}} of cases (never behind: {{ifrs9.never}}) |
| 5. Capital | LTV bands, implied correlation, long-run default rate | Implied asset correlation {{capital.rho}} against {{capital.rho_reg}} used for capital |
| 6. Stress testing | Quarterly rates joined to the economy, downturn severity | House prices against defaults (correlation {{econ.hpi_r}}); CPR {{prepay.cpr}} |
| 7. Model risk | Monitoring baselines, data limits, lending changes, waterfalls | {{rep.limits}} data limits sized for the margin of conservatism |

---

## How far to trust these numbers

Every script checks its own results each time it runs and saves nothing unless all checks pass. On the latest runs **{{trust.steps_passed}} of {{trust.steps}} steps passed** ({{trust.checks}} checks in total); {{trust.skipped}}. Key results are recomputed a second way inside each script, and the default definition and the curves are tested on hand-made loans with known answers.

{{trust.warnings}}

The last run of every script is in the appendix.

---

## Open items

- Independent reviews due at the Module 1 audit: default definition (1.15), yearly outcomes (1.20), losses (1.24), model samples (1.31), and one review of the data checks (1.05-1.11b).
- Regulatory wording marked `verified = false` in `regulatory_parameters.toml` is to be checked against the source.
- {{open.full_run}}

---

## Appendix: run of each script

Latest run of each script on this database and data cut (from `run_log`). WARN = all checks passed with warnings.

{{trust.run_table}}
