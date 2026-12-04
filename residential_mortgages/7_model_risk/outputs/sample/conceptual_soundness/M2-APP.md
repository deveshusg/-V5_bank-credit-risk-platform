# Conceptual soundness: M2-APP Application scorecard

Module 2, steps 2.1; owner Credit risk modelling (PD); validator Independent model validation. Written from the tables and `residential_mortgages/2_probability_of_default/README.md`; refreshed on every run.

## Purpose

Application scorecard. Uses: capital, provisions. Kind: estimate. Risk tier 1.

## Regulatory basis

Paragraphs cited in the model section of `residential_mortgages/2_probability_of_default/README.md`: 5.5.17, B5.5.37, CRE32.58, CRE36.122–36.126, CRE36.33, CRE36.66, CRE36.67–36.72, CRE36.82.

## Method

WoE logistic scorecard on origination fields, loan-clustered selection (`residential_mortgages/2_probability_of_default/README.md`, steps 2.1)

## Data and population

`application_scorecard_bands`: 33 rows; `application_scorecard_fields`: 27 rows; `application_scores`: 36,986 rows over 47 snapshots.

## Key assumptions

Gap: nothing recorded. See findings.

## Limitations

- Features evaluated: 27 origination candidates (15 approved `PD application` fields plus 12 Step 1.12b `weak`/`repeating` exclusions); 11 dropped as weak (`IV < 0.02`), 3 dropped for correlation (`orig_ltv` with `orig_cltv`, `mi_type` with `orig_cltv`, `mi_pct` with `mi_type`), 5 dropped as not significant under loan-clustered SEs (`p > 0.05`: `property_valuation_method`, `property_type`, `occupancy`, `property_state`, `orig_classic_fico`). (`residential_mortgages/2_probability_of_default/README.md` line 148)
- Restatement sensitivity & limitations: (`residential_mortgages/2_probability_of_default/README.md` line 155)
- Excluding `credit_score` drops mature test Gini by 8.91pp to 0.5917 (WARN, exceeding 5pp). (`residential_mortgages/2_probability_of_default/README.md` line 156)
- Limitations*: Module 1 `loans` carries post-delivery restatements without loan-level correction dates, so approval-time provenance cannot be proved from this extract; the `months_on_book <= 24` early-life population reflects Fannie Mae acquired performing snapshots rather than pure month-0 underwriting; and the default target relies on 3-months-behind, modification-on, and COVID forbearance relief proxies. (`residential_mortgages/2_probability_of_default/README.md` line 157)
- Categorical bands retain the 5% major-value rule and `other` residual pooling (`loan_purpose` `'U'`: 8 rows, 0 defaults) without a 10-default floor per category band, handled via `+0.5` WoE smoothing per Step 2.1 specification. (`residential_mortgages/2_probability_of_default/README.md` line 160)
- Checks: 17 of 17 passed, 1 warning (`restatement_sensitivity_credit_score`). (`residential_mortgages/2_probability_of_default/README.md` line 161)
- Data limit (A): restated origination fields (largest: seller_name), 11,364,154 rows; full-population counts; rows = loan-field restatements; no balance: only counts per quarter are kept, not which loans; loans holds the corrected value (`data_limits`)
- Data limit (A): assistance plan and deferral fields start late, 661,963 rows; loan-months before 2020 where the fields did not exist yet (`data_limits`)
- Data limit (A): masked early balances (estimated), 72,074 rows; loan-months; balance estimated from the repayment schedule (step 1.13) (`data_limits`)
- Data limit (A): blank DTI, 14,187 rows; rows = loan-months of these loans; balance = original balance; kept as its own band (`data_limits`)
- Data limit (A): unknown arrears months, 9,139 rows; loan-months; mostly exit months, where Fannie Mae blanks arrears (balance 0) (`data_limits`)

## Alternatives considered

- Stages mature development `train` rows (`months_on_book <= 24`, `snapshot_month <= development_cut` and `<= data_cut_month - 12m`) once, coarse-classes numeric fields from SQL quantiles and SQL grouped Spearman into contiguous open-ended monotone bands (`>= 5%` train rows and `>= 10` defaults on sample / `100` on full, `1%` blank rule) and categorical fields (`5%` threshold, `other` pooling, `1%` blank rule), drops weak fields (`IV < 0.02`), removes correlated WoE pairs (`|Pearson r| > 0.7`) and multicollinear fields (exact-inverse `VIF > 5`, rejecting singular designs), fits loan-clustered `statsmodels.Logit` (`cov_type='cluster'` by `loan_id`, bounded at `<= 3,000,000` rows on full via `development_subset_loans`, digit filter, and `HASH(loan_id)` whole-loan cap), prunes wrong-sign or insignificant (`p > 0.05`) fields, scales points (600 at 30:1 good:bad odds, 20 PDO), scores every population row in DuckDB SQL from the persisted `application_scorecard_bands` table, computes mature-window Gini/KS with 200-draw loan-level bootstrap 95% intervals plus loan-disjoint OOT (while partial-window rows are scored and reported only by row count as "scored, not judged (window incomplete)"), runs restatement sensitivity refits without `orig_ltv` and without `credit_score`, runs 17 independent validation checks (15 `pd_common` self-tests incl. open-top/singular-VIF/fit-safety, row-by-row key/split/outcome parity, all-27-field band coverage/size/WoE/IV/direction-specific monotonicity, whole-table SQL + Python score recomputes, second-way Gini/KS recomputes, and sensitivity gates), logs to `run_log`, and writes CSV tables and `application_score_bad_rate.png`. (`residential_mortgages/2_probability_of_default/README.md` line 72)
- Restatement sensitivity & limitations: (`residential_mortgages/2_probability_of_default/README.md` line 155)
- Limitations*: Module 1 `loans` carries post-delivery restatements without loan-level correction dates, so approval-time provenance cannot be proved from this extract; the `months_on_book <= 24` early-life population reflects Fannie Mae acquired performing snapshots rather than pure month-0 underwriting; and the default target relies on 3-months-behind, modification-on, and COVID forbearance relief proxies. (`residential_mortgages/2_probability_of_default/README.md` line 157)
- Re-admitting Step 1.12b repeating fields caused `orig_cltv` to replace `orig_ltv` in baseline selection, so the requested `without_orig_ltv` sensitivity shows `0.00pp` impact rather than isolating LTV removal when `orig_cltv` remains. (`residential_mortgages/2_probability_of_default/README.md` line 159)
- Checks: 17 of 17 passed, 1 warning (`restatement_sensitivity_credit_score`). (`residential_mortgages/2_probability_of_default/README.md` line 161)

## Conclusion

Fit for purpose with findings; see the findings below. Stated verdict: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict`

## Findings

| finding_id | severity | text | evidence_table | evidence_value | remediation |
| --- | --- | --- | --- | --- | --- |
| F-7.2-M2-APP-001 | medium | Conceptual soundness gap: no key assumptions recorded for Application scorecard | model_inventory | M2-APP | Record the key assumptions in the module README and rerun 7.2 |
| F-7.2-M2-APP-002 | medium | Model verdict amber: Module 2 overall PD verdict `approved with conditions` (amber) in `pd_model_verdict` | model_inventory | M2-APP | Address the stated weakness or record a compensating control and re-assess the verdict |
