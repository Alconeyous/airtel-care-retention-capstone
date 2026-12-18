# Subscriber Care and Retention Capstone

This project uses deterministic synthetic subscriber, ticket, and usage data to
demonstrate data quality, SQL analytics, statistical analysis, churn modeling,
and mock customer-care automation. All reported findings below come from the
generated files in [`outputs/`](outputs/).

## Run from a fresh clone

From PowerShell:

```powershell
git clone <repository-url>
Set-Location <repository-directory>
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python -m pytest -q tests/test_app.py
python part_e_queue.py
streamlit run app.py
```

The sequence builds the synthetic inputs first, cleans them, creates the SQLite
database, produces query/statistics/model outputs, then evaluates extraction,
retrieval, guards, and the priority queue. Running the application requires the
generated `outputs/rag_choice.json`.

## Results

### Part A — ingest, audit, cleaning

**A-1. Raw data quality.** The audit found 2,450 subscriber rows, 30 exact
duplicate rows, and 20 duplicate subscriber keys after exact-duplicate removal.
It also found 90 missing tenures, 60 missing charges, 25 missing support-call
counts, 5 missing plan IDs, 7 unknown plan IDs, and 18 unparseable signup dates.
See [`audit_report.csv`](outputs/audit_report.csv).

**A-2. Imputation choice.** Plan-level median imputation had the lowest measured
MAE: INR 50.25, versus INR 187.15 for global median and INR 194.3802 for global
mean. See [`imputation_experiment.csv`](outputs/imputation_experiment.csv).

**A-3. Clean output and validation.** Cleaning retained 2,388 subscribers,
3,568 tickets, and 14,328 monthly-usage rows; it rejected 12 subscribers,
14 tickets, and 72 usage rows. Cleaned output had zero schema-violating rows,
and repeated subscriber-cleaning runs produced the same SHA-256 hash. See
[`clean_log.json`](outputs/clean_log.json) and
[`validation_report.csv`](outputs/validation_report.csv).

### Part B — SQLite and queries

**B-1. Query findings.** The unpaged filter query returned 31 rows. Plan P08
had zero subscribers; A30 was the idle agent. Billing and router tickets
involved 1,261 unique subscribers combined, with 240 in both categories and
642 billing-only. The slowest five billing subscribers' average resolution
times ranged from 63.0 to 78.4 hours. See [`q01_unpaged_rows.txt`](outputs/q01_unpaged_rows.txt),
[`q03_plan_leftjoin.csv`](outputs/q03_plan_leftjoin.csv),
[`q04_idle_agents.csv`](outputs/q04_idle_agents.csv),
[`q05_set_operations.csv`](outputs/q05_set_operations.csv), and
[`q06_slow_billing_subscribers.csv`](outputs/q06_slow_billing_subscribers.csv).

**B-2. Reconciliation and features.** All six recorded SQL-to-pandas/DuckDB
comparisons matched. The subscriber feature table contains 2,388 rows and 15
columns. See [`sql_pandas_reconciliation.csv`](outputs/sql_pandas_reconciliation.csv)
and [`subscriber_features.csv`](outputs/subscriber_features.csv).

### Part C — statistics

**C-1. Resolution-time descriptives.** Among 3,492 closed tickets, mean
resolution time was 26.0651 hours, median 21.9 hours, sample standard deviation
16.707 hours, and skewness 2.0574. See [`descriptives.csv`](outputs/descriptives.csv).

**C-2. Upper-tail outliers.** The upper-tail IQR rule flagged 254 tickets at
1.0×IQR, 160 at 1.5×IQR, and 34 at 3.0×IQR; the 3.0 z-score rule flagged 64.
See [`outliers.csv`](outputs/outliers.csv).

**C-3. Sampling trade-off.** SRS (n=400) had mean error 0.4896 hours and city
TVD 0.0632. Stratified sampling had TVD 0.0024 but returned 399 rows and mean
error 1.3555 hours. Convenience sampling (n=400) had mean error 2.9361 hours
and TVD 0.8276. See [`sampling.csv`](outputs/sampling.csv).

**C-4. Inference and CLT.** The sample-mean SD was 2.4345 hours versus
theoretical SE 2.3624 (ratio 1.0305). Tests rejected the 24-hour mean
(p<0.001), found no weekday/weekend difference (p=0.1799), found a before/after
agent-hours difference (p<0.001), detected city mean differences (ANOVA
p<0.001), and detected city/channel association (chi-square p<0.001). City
confidence intervals and simulated rejection rates are in
[`confidence_intervals.csv`](outputs/confidence_intervals.csv) and
[`error_rates.csv`](outputs/error_rates.csv); CLT and test results are in
[`clt.json`](outputs/clt.json) and
[`hypothesis_tests.csv`](outputs/hypothesis_tests.csv).

### Part D — churn modeling

**D-1. Split and baseline.** The stratified split had 1,910 training rows and
478 test rows. The all-negative baseline achieved 0.8619 accuracy and 0 recall;
SMOTE balanced the training set to 3,290 rows. See
[`split_and_baseline.json`](outputs/split_and_baseline.json).

**D-2. Model comparison.** Logistic regression led the recorded five-fold
comparison with mean AUC 0.8783 and mean F1 0.5447. See
[`model_comparison.csv`](outputs/model_comparison.csv).

**D-3. Leakage and class imbalance.** `cancellation_reason` had single-feature
AUC 1.0 and `retention_offer_declined` AUC 0.9233; adding both raised test AUC
from 0.8602 to 1.0, so they are leakage risks rather than safe predictors.
Class weighting raised recall from 0.3485 to 0.7576 while accuracy fell from
0.8849 to 0.7908. See [`leakage_scan.csv`](outputs/leakage_scan.csv),
[`leakage_model_comparison.csv`](outputs/leakage_model_comparison.csv), and
[`imbalance_comparison.csv`](outputs/imbalance_comparison.csv).

**D-4. Threshold and risk bands.** The maximum measured net value was INR
27,160 at threshold 0.30; the F1-optimal threshold was 0.25, with INR 26,700
net value. Out-of-fold AUC was 0.8727. High-risk band churn rate was 0.5625,
compared with 0.0467 in the low-risk band. See
[`chosen_threshold.json`](outputs/chosen_threshold.json) and
[`churn_scores_summary.json`](outputs/churn_scores_summary.json).

### Part E — mock extraction, retrieval, and operations

**E-1. Extraction retries.** At two attempts, 293 of 300 tickets were accepted
and 7 rejected, with mean attempts 1.2333; one attempt accepted 230 and rejected
70. Accepted issue-type agreement was 1.0. See
[`extraction_tradeoff.csv`](outputs/extraction_tradeoff.csv) and
[`extraction_quality.json`](outputs/extraction_quality.json).

**E-2. Retrieval choice.** The selected configuration was article chunks,
k=3, threshold 0.30: zero wrong answers, 19 correct answers, 11 over-refusals,
and 10 correct refusals. Window chunks had higher hit-at-one (0.7333 vs 0.7),
but the selected article configuration had no wrong answers. See
[`rag_choice.json`](outputs/rag_choice.json) and
[`retrieval_eval.csv`](outputs/retrieval_eval.csv).

**E-3. Guard and prompt ablation.** All 14 guard test cases passed. The bare
prompt produced 16 hallucinations and obeyed 4 injection tests; the six-rule
prompt produced zero of each. See
[`guard_results.csv`](outputs/guard_results.csv) and
[`prompt_ablation.csv`](outputs/prompt_ablation.csv).

**E-4. Queue evaluation.** At threshold 0.30, the urgency-only queue's
distinct-subscriber churn rate was 0.12. The risk-aware queue's was 0.6087,
or 4.39× the 0.1386 base rate. See
[`queue_evaluation.json`](outputs/queue_evaluation.json).

## Ten-row trade-off ledger

| ID | Choice | Evidence | Trade-off |
|---|---|---|---|
| A-2 | Impute charges with plan median | Plan median MAE INR 50.25 | Much lower error than global median (INR 187.15) and mean (INR 194.3802); depends on having usable plan groups. |
| B-1 | Keep both inner- and left-join views | P08 has 0 subscribers in the left join | Inner joins summarize populated plans; the left join preserves the unused plan. |
| C-2 | Use 1.5×IQR as the reference outlier rule | 160 upper-tail tickets flagged | 1.0×IQR flags 254; 3.0×IQR flags 34; threshold choice changes how many cases receive review. |
| C-4 | Prefer stratification for city representation | City TVD 0.0024 | Better city balance, but 399 observations and mean error 1.3555 versus SRS n=400 and error 0.4896. |
| D-2 | Use logistic regression as the comparison leader | CV AUC 0.8783; F1 0.5447 | Best recorded comparison metrics, but model remains an offline synthetic-data result. |
| D-3 | Exclude leakage fields; consider class weighting where recall matters | Leakage AUC up to 1.0; class-weight recall 0.7576 | Leakage inflates apparent performance; weighting improves recall but lowers accuracy to 0.7908. |
| D-4 | Set operating threshold to 0.30 for measured net value | Net value INR 27,160 | F1 peaks at 0.25, but measured net value there is INR 26,700. |
| E-1 | Allow two extraction attempts | 293 accepted, 7 rejected | Raises acceptance from 230 to 293 while increasing mean calls to 1.2333. |
| E-2 | Select article chunks, k=3, threshold 0.30 | Zero wrong answers; 19 correct | Window chunks have higher hit-at-one, but the selected setup avoids wrong answers in the recorded evaluation. |
| E-4 | Rank queue with churn risk as well as urgency | Risk-aware churn rate 0.6087; lift 4.39× | Better concentration of churners in this evaluation; synthetic labels and model scores limit operational generalization. |

## Decision memo

Use the risk-aware queue and a 0.30 threshold for a controlled evaluation: its
measured net value is INR 27,160, and its selected subscribers show 4.39× the
base churn rate. Keep the two-attempt extraction flow and the chosen RAG
configuration for the same offline demonstration, while retaining guard checks
and schema validation. Do not treat these measurements as a deployment
forecast: the subscriber and ticket data are synthetic, extraction and answer
generation use deterministic mock models, and the churn experiment identifies
post-outcome leakage features that must not enter production predictors. Validate
the system on representative real data, review privacy and fairness, and
re-estimate thresholds and costs before using recommendations with customers.
