# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data engineering, classical machine learning, and generative AI solution designed for a fictional synthetic subscriber base (2,400 subscribers across India, with all monetary figures in Indian Rupees — INR). It solves three connected business challenges:

1. **Trusted Data Foundation (Part A):** Audits messy subscriber and recharge CSV exports, standardises spelling variants and data types without prematurely imputing missing values, stores relational tables in SQLite (`data/tataplay.db`), and answers key retention and finance questions with SQL joins and window functions.
2. **Churn Prediction You Can Trust (Part B):** Builds leak-free scikit-learn preprocessing and classification pipelines (`LogisticRegression` and `RandomForestClassifier`) using a strict three-way stratified split, 5-fold cross-validation (`GridSearchCV`), and asymmetric cost-based threshold optimisation (`INR 1,200` missed churn vs `INR 300` needless retention offer).
3. **Subscriber Segmentation, Spend Forecasting & Revenue at Risk (Part C):** Segments subscribers via K-means clustering (`K=4`), addresses feature collinearity in next-cycle spend forecasting with Ridge and Lasso regression, and combines churn probabilities with predicted spend to rank the top 15 subscribers by `revenue_at_risk_inr`.
4. **Generative AI Support Copilot (Part D):** Implements a resilient OpenRouter-compatible API client (`llm_client.py`) backed by the offline `mock_llm.py`, LangChain prompt pipelines for zero-shot and few-shot ticket classification, Pydantic-validated structured extraction with automatic retries and graceful `manual_review` degradation, ChromaDB-powered policy RAG (`ONNXMiniLM_L6_V2` embeddings), and `copilot.py` to generate policy-grounded retention briefs.

### Environment & Library Versions

- **Python:** `3.12.10`
- **Pinned Packages:** `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, `requests==2.34.2`
- **Embedding Function (Part D):** ChromaDB's built-in `embedding_functions.ONNXMiniLM_L6_V2()` (`all-MiniLM-L6-v2` via ONNX Runtime, avoiding a large PyTorch dependency while reproducing the exact cosine similarity checkpoints).

### Repository Structure

```text
.
├── generate_data.py              # Supplied data generator (unmodified)
├── mock_llm.py                   # Supplied offline mock chat-completion API (unmodified)
├── features.py                   # Shared leak-free recharge feature builder (Part B & D)
├── llm_client.py                 # Resilient chat API client with 429 retry & LLM_MODE=live switch
├── copilot.py                    # Retention brief generator (Parts A + B + C + D)
├── part_a_data.py                # Runner for Part A (audit, clean, SQLite, SQL)
├── part_b_churn.py               # Runner for Part B (churn modelling & evaluation)
├── part_c_segments_spend.py      # Runner for Part C (K-means, Ridge/Lasso, revenue at risk)
├── part_d_copilot.py             # Runner for Part D (client demos, classifier, extractor, RAG, briefs)
├── main.py                       # Master runner executing Parts A through D sequentially
├── requirements.txt              # Frozen virtual environment dependencies
├── .gitignore
├── README.md
├── sql/
│   └── queries.sql               # Four analytical SQL queries (Q1–Q4)
├── src/
│   ├── data/
│   │   ├── audit.py
│   │   ├── cleaning.py
│   │   └── database.py
│   ├── models/
│   │   ├── churn.py
│   │   ├── segmentation.py
│   │   └── revenue.py
│   └── llm/
│       ├── ticket_classifier.py
│       ├── ticket_extractor.py
│       └── rag.py
├── data/
│   ├── raw/                      # Generated synthetic CSVs
│   ├── policies/                 # Generated policy text documents (5 files)
│   ├── clean/                    # Cleaned subscribers.csv, recharges.csv, plans.csv
│   └── tataplay.db               # SQLite database (tables: plans, subscribers, recharges)
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
└── tests/
    └── test_all.py               # Automated acceptance verification suite
```

---

## Reproduce

Run the following commands from the repository root in order inside a clean virtual environment (Windows PowerShell shown; on macOS/Linux activate with `source .venv/bin/activate` and run `python ...`):

1. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install pinned dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Generate the synthetic raw data and policy documents (expected last line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`):
   ```powershell
   python generate_data.py
   ```
4. Run Part A (raw audit, cleaning, SQLite load, and SQL queries Q1–Q4):
   ```powershell
   python part_a_data.py
   ```
5. Run Part B (feature engineering, leakage audit, CV tuning, threshold selection, test scoring, model persistence):
   ```powershell
   python part_b_churn.py
   ```
6. Run Part C (K-means clustering, Ridge/Lasso spend regression, stability test, top-15 revenue at risk):
   ```powershell
   python part_c_segments_spend.py
   ```
7. Run Part D (LLM client demos, ticket classifier, Pydantic extractor, ChromaDB RAG evaluation, and 15 retention briefs):
   ```powershell
   python part_d_copilot.py
   ```
8. Run the end-to-end acceptance test suite:
   ```powershell
   python -m unittest tests/test_all.py -v
   ```

---

## Part A

### 1. Raw Data Audit

- **`subscribers.csv` shape:** `(2415, 17)`
- **`recharges.csv` shape:** `(13055, 6)`

#### `subscribers.csv` Schema & Missingness

| Column | Raw Dtype | Missing Count | Missing % |
| :--- | :--- | ---: | ---: |
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

#### `recharges.csv` Schema & Missingness

| Column | Raw Dtype | Missing Count | Missing % |
| :--- | :--- | ---: | ---: |
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

#### Quality Audit Findings

- **Subscribers raw audit:** 2,415 total rows, 15 exact duplicate rows, 2,400 distinct `subscriber_id`, 99 blank `age`, 6 `age` values outside 10–100, 116 blank `payment_mode`, 22 distinct raw `city` spellings, 6 distinct raw `auto_renew` spellings, and 516 blank `next_cycle_recharge_inr`.
- **Recharges raw audit:** 13,055 total rows, 60 exact duplicate rows, 12,995 distinct `recharge_id`, 366 `amount_inr` values that are not plain numbers, 6 distinct raw `status` spellings, and 10 orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 2. Cleaning Rules & Results

**Missing-value discipline:** No missing value (`age`, `payment_mode`, or `next_cycle_recharge_inr`) was filled in Part A. Imputation is deferred to the Part B scikit-learn pipeline after the train/validation/test split so that validation and test rows never influence learned medians or most-frequent categories.

| Table | Cleaning Rule Applied | Rows / Values Changed |
| :--- | :--- | ---: |
| `subscribers` | Remove exact duplicate rows | 15 rows removed (2,400 remain) |
| `subscribers` | Trim spaces, lowercase, and map `city` aliases (`Bangalore`→`Bengaluru`, `Bombay`→`Mumbai`, `Madras`→`Chennai`, `Calcutta`→`Kolkata`, `New Delhi`→`Delhi`, `Hyd`→`Hyderabad`) | 892 values standardised |
| `subscribers` | Standardise `auto_renew` (`Y`/`yes`→`Yes`, `N`/`no`→`No`) | 695 values standardised |
| `subscribers` | Convert impossible `age` values outside `[10, 100]` to `NaN` | 6 values turned into missing |
| `recharges` | Remove exact duplicate rows | 60 rows removed |
| `recharges` | Remove orphan rows whose `subscriber_id` is absent from `subscribers` | 10 rows removed (12,985 remain) |
| `recharges` | Lower-case `status` | 5,099 values standardised |
| `recharges` | Convert `amount_inr` to integer; rebuild non-numeric text (e.g., `INR 498`) using subscriber's `monthly_recharge_inr` | 364 amounts rebuilt |
| `recharges` | Parse `recharge_date` as ISO date (`YYYY-MM-DD`) | 12,985 dates parsed |

**Clean Dataset Summary:**
- **Clean `subscribers.csv` (2,400 rows):**
  - City distribution: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
  - `auto_renew`: No 1,355 / Yes 1,045.
  - Remaining missing values: 104 missing `age`, 114 missing `payment_mode`.
  - Target class balance: 514 churned subscribers (`21.42%`).
- **Clean `recharges.csv` (12,985 rows):**
  - Status distribution: `success` 11,442, `failed` 1,422, `pending` 121.
  - Total successful recharge amount: **INR 6,457,573**.

### 3. SQLite Storage & SQL Query Results (`sql/queries.sql`)

All three clean tables were stored in `data/tataplay.db` with primary and foreign keys (`plans` → `subscribers` → `recharges`) via `DataFrame.to_sql(..., if_exists="append")`.

#### Q1 — Revenue by Plan (Successful Recharges Only)

| Plan Name | Total Revenue (INR) | Average Recharge (INR) | Distinct Subscribers |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Confirmed with pandas `groupby("plan_name")`: all rows match identically (e.g., `Premium`: sum `1,471,199`, mean `860.35`, nunique `339`).

#### Q2 — Subscribers Who Never Successfully Recharged

- **Result:** **76** subscribers have zero successful recharges, of whom **68** have `tenure_months = 0`.
- **Why an `INNER JOIN` would silently hide them:** An `INNER JOIN` only keeps rows where a matching successful recharge key exists in both `subscribers` and `recharges`. Subscribers with no successful recharge have no matching row on the right side, so `INNER JOIN` drops them completely instead of exposing them with `NULL` recharge fields as a `LEFT JOIN` does.

#### Q3 — Ranking Subscribers Within Each City

- **Subscribers with `RANK() = 1` per city:** Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (`ROW_NUMBER() = 1` is always exactly 1 per city).
- **Kolkata First 4 Rows:**

| `subscriber_id` | City | Total Amount (INR) | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `TP00074` | Kolkata | 6,876 | 1 | 1 | 1 |
| `TP00917` | Kolkata | 6,876 | 1 | 1 | 2 |
| `TP00143` | Kolkata | 6,582 | 3 | 2 | 3 |
| `TP01355` | Kolkata | 6,582 | 3 | 2 | 4 |

- **Which function to use for "the top spender per city":** Use `RANK()` (or `DENSE_RANK()`, which agrees on rank 1) because it returns all tied top spenders fairly, whereas `ROW_NUMBER()` breaks ties arbitrarily by `subscriber_id` and omits co-leaders while `DENSE_RANK()` only differs from `RANK()` on lower ranks after ties.

#### Q4 — Running Total for Subscriber `TP00010`

| `recharge_id` | `subscriber_id` | `recharge_date` | `amount_inr` | `running_total_inr` |
| :--- | :--- | :--- | ---: | ---: |
| `R000053` | `TP00010` | `2025-10-15` | 498 | 498 |
| `R000055` | `TP00010` | `2025-12-15` | 498 | 996 |
| `R000056` | `TP00010` | `2026-01-15` | 498 | 1,494 |
| `R000057` | `TP00010` | `2026-02-15` | 498 | 1,992 |
| `R000058` | `TP00010` | `2026-03-13` | 498 | 2,490 |

5 rows total; the running total ends at **INR 2,490**.

---

## Part B

### 1. Problem Framing & Class Balance

| Framing Question | Answer |
| :--- | :--- |
| **1. What decision does the prediction drive?** | Whether to proactively send a retention offer/outreach before the April 2026 billing cycle. |
| **2. Who acts and what do they do differently?** | The retention desk targets flagged high-risk subscribers with policy-eligible offers (setup call + grace extension, loyalty discount, or free add-on pack) instead of waiting for closure requests or offering deals indiscriminately. |
| **3. Exact target column** | `churned` (`1` = cancelled in April 2026, `0` = stayed). |
| **4. Target type** | Binary category (discrete 0/1 supervised classification). |
| **5. Cost of wrong predictions** | False negative (missing a churner) costs **INR 1,200** in lost revenue; false positive (offering a retention deal to a subscriber who would stay) costs **INR 300**. |

- **Class balance:** **514** churned out of **2,400** subscribers (**21.42%** positive class).

### 2. Feature Engineering, Three-Way Split & Leakage Audit

- **Features (16 total):**
  - 12 numeric: `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days` (missing for **76** subscribers with zero successful recharges).
  - 4 categorical: `city`, `plan_id`, `payment_mode`, `auto_renew`.
- **Three-way stratified split (`random_state=42`):**
  - **Train:** 1,440 rows (308 churners) — used to fit imputers, scalers, encoders, and cross-validated models.
  - **Validation:** 480 rows (103 churners) — used to evaluate overfitting, compare models, and select the cost-optimal alert threshold.
  - **Test:** 480 rows (103 churners) — held completely untouched until the final one-time evaluation after model and threshold selection.
- **Leakage columns excluded:** `closure_request_logged` (recorded in the label window while a subscriber is already leaving) and `next_cycle_recharge_inr` (known only after the April 2026 cycle completes).
- **Leakage experiment (`RandomForestClassifier(n_estimators=100, random_state=42)` on validation set):**
  - With leakage columns: Accuracy **0.9833**, churn F1 **0.9612**.
  - Without leakage columns: Accuracy **0.8229**, churn F1 **0.5143**.
  - *Why the leaky model cannot be shipped:* Neither `closure_request_logged` nor `next_cycle_recharge_inr` exists at prediction time on `2026-03-31` before April begins. Relying on post-outcome signals produces an illusion of near-perfect accuracy offline that collapses completely in production when those fields are unavailable or blank.

### 3. Leak-Free Preprocessing Pipeline

No imputer, scaler, encoder, or threshold search ever saw validation or test rows during fitting. The exact execution order was: **Split first** → **fit `ColumnTransformer` on train only** → **5-fold CV on train** → **tune probability threshold on validation** → **score untouched test set once**.

- **Transformed output columns:** **31** columns (12 numeric + 19 one-hot encoded categorical levels).
- **Learned median `age` (train imputer):** **38.0**.
- **Train scaler mean `tenure_months`:** **22.65** vs full-dataset mean **22.46** (they differ because the 1,440 training rows are a random 60% sample of the 2,400 subscribers rather than the entire dataset).
- **Missing values after transform:** **0** across train, validation, and test matrices.

### 4. Baseline, Simple Models & Overfitting Depth Sweep

| Model (Validation Set) | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Majority-Class Baseline (always `0`) | — | 0.7854 | 0.0000 | 0.0000 | 0.0000 |
| `LogisticRegression(max_iter=1000)` | — | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Unrestricted `DecisionTreeClassifier(random_state=42)` | 1.0000 | — | — | — | 0.4595 |
| Default `RandomForestClassifier(n_estimators=100, random_state=42)` | 1.0000 | — | — | — | 0.5143 |

#### Decision Tree `max_depth` Sweep (1 to 10)

| `max_depth` | Train Accuracy | Val Churn F1 |
| ---: | ---: | ---: |
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| **6 (peak val F1)** | **0.8826** | **0.5446** |
| 7 | 0.9076 | 0.4880 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9438 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

- **What the widening gap shows:** As `max_depth` grows past 6, training accuracy climbs steadily from `0.8826` to `0.9569` while validation F1 peaks at `0.5446` (depth 6) and falls back to `0.4404` at depth 10, demonstrating classic overfitting. A greedy decision tree keeps making splits as long as Gini impurity drops even slightly, memorizing noisy quirks in small training leaves that do not generalize to unseen subscribers.

### 5. Hyperparameter Tuning with 5-Fold Stratified Cross-Validation

Using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(..., scoring="f1")` on the 1,440 training rows only:

| Model | Combinations | Total Fits | Best Parameters | Best Mean CV F1 | CV F1 Std |
| :--- | ---: | ---: | :--- | ---: | ---: |
| Logistic Regression | 5 | 25 | `C=100` (`C >= 0.1` all within 0.008) | 0.5073 | 0.0352 |
| Random Forest | 45 | 225 | `n_estimators=100`, `max_depth=8`, `max_features=5` | 0.4385 | 0.0614 |

- **Fold consistency:** Logistic Regression is noticeably more consistent across folds (`std = 0.0352` vs `0.0614` for Random Forest), meaning its performance is far less sensitive to which 80% subset of subscribers it trains on — an important property when deploying to future monthly cohorts.

### 6. Cost-Based Threshold Selection & Final Test Evaluation

Cost formula: `1,200 × FN + 300 × FP`. Thresholds `0.10` to `0.90` (step `0.05`) were evaluated on the validation set (`predict_proba` for class 1):

- **Validation cost-optimal thresholds:**
  - **Random Forest:** threshold **`0.30`** → validation cost **INR 53,100** (TN 308, FP 69, FN 27, TP 76; recall 0.7379, F1 0.6129).
  - **Logistic Regression:** threshold **`0.20`** → validation cost **INR 56,400** (TN 265, FP 112, FN 19, TP 84; recall 0.8155, F1 0.5619).
- **Model selection (made from validation cost only):** Selected **Random Forest** (`INR 53,100` < `INR 56,400`).

#### Untouched Test Set Results (480 rows, 103 churners)

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No Action (offer nobody) | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer Everybody | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| Tuned Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.4574 | 0.8350 | 0.5911 | 51,000 |
| **Tuned Random Forest (Selected)** | **0.30** | **310** | **67** | **29** | **74** | **0.5248** | **0.7184** | **0.6066** | **54,900** |

- **Justification of selection:** Selected solely using validation cost (`INR 53,100` vs `INR 56,400`), the tuned Random Forest reduces total retention cost by 55.6% compared to taking no action (`INR 54,900` vs `INR 123,600`, well under the `INR 74,160` 60% cap) while reaching recall `0.7184` (bar `>= 0.55`) and F1 `0.6066` (bar `>= 0.50`). Compared to Logistic Regression, Random Forest delivers higher precision (`0.5248` vs `0.4574`) and higher F1 (`0.6066` vs `0.5911`), wasting far fewer offers on loyal subscribers (67 FP vs 102 FP). While Logistic Regression is easier to explain linearly via signed coefficients and had slightly lower cost on this particular test split, Random Forest still provides clear operational transparency through Gini feature importances that align directly with retention drivers.

### 7. Feature Importance, Coefficients & Persistence

- **Top 5 Random Forest features (`feature_importances_`):**
  1. `num__support_calls_90d` (`0.1961`) — Repeat support calls strongly signal unresolved dissatisfaction and impending cancellation.
  2. `num__recency_days` (`0.0906`) — Longer gaps since the last successful recharge indicate lapsing payment engagement.
  3. `num__tenure_months` (`0.0818`) — Newer subscribers churn at much higher rates before habits form.
  4. `num__n_success_6m` (`0.0786`) — Fewer completed recharge cycles correlate with low account stickiness.
  5. `num__hd_hours_per_week` (`0.0668`) — Higher HD viewing reflects deeper product engagement and lower churn risk.
- **Logistic Regression coefficient signs:**
  - `num__support_calls_90d` (`+1.0747`): Each additional support call raises predicted churn log-odds.
  - `num__tenure_months` (`-0.5112`): Longer-tenured subscribers are substantially less likely to leave.
  - `num__n_failed_6m` (`+0.2111`): Failed payment attempts increase involuntary and voluntary churn risk.
  - `cat__auto_renew_No` (`+0.2890`): Subscribers without auto-renew must manually re-commit each cycle, increasing churn risk.
- **Persistence:** Saved selected pipeline to `outputs/churn_model.joblib`, reloaded it with `joblib.load`, and asserted exact array equality on all 480 test probabilities (`outputs/test_scores.csv`).

---

## Part C

### 1. K-Means Clustering (`K = 2` to `8`)

Standardised `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` across all 2,400 clean subscribers with `StandardScaler` and `KMeans(n_clusters=K, n_init=10, random_state=42)`:

| `K` | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 3,728.22 | 0.4199 |
| 3 | 2,812.96 | 0.3464 |
| **4 (chosen)** | **2,193.93** | **0.3400** |
| 5 | 1,781.09 | 0.3434 |
| 6 | 1,502.48 | 0.3440 |
| 7 | 1,292.83 | 0.3638 |
| 8 | 1,191.42 | 0.3355 |

- **Why `K=8` always has lower inertia, why `K=2` has the best silhouette, and why neither alone picks `K`:** Adding more centroids always shrinks within-cluster squared distances, so inertia decreases monotonically up to `K=N` and cannot identify an optimum without looking for an elbow where marginal gains flatten (around `K=4`). Meanwhile, `K=2` achieves the highest silhouette (`0.4199`) simply by splitting high-usage/long-tenure accounts from everything else into two overly coarse buckets, so choosing `K=4` balances the elbow inflection with four distinct, actionable business personas.

### 2. Segment Profiles & Manual Assignment (`K = 4`)

*Note: Cluster numbers (`0`–`3`) are arbitrary unordered labels assigned by K-means initialisation; business meaning comes strictly from each cluster's feature averages.*

| `segment_id` | Segment Name | Size | Mean Tenure (mo) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate | Recommended Action |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | Budget | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Low-cost retention nudges and payment reminders |
| 1 | Loyal Family | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Cross-sell HD or regional add-on packs |
| 2 | **Premium** | 480 | 34.20 | 33.64 | 942.32 | 10.62% | Priority 24h tech support and loyalty recognition |
| 3 | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Proactive onboarding, auto-renew setup, early-tenure engagement |

- **Manual assignment check** for new subscriber `(tenure_months=4, hours_watched_per_week=15, monthly_recharge_inr=520)`:
  - Standardised vector: `[-1.2063, -0.3226, -0.1429]`
  - Euclidean distances to centroids: Budget (`0`) = `1.7083`, Loyal Family (`1`) = `2.0937`, Premium (`2`) = `3.1170`, **At-Risk (`3`) = `0.1529`**.
  - Nearest centroid by hand: **At-Risk (cluster 3)** — agrees identically with `kmeans.predict`.
  - Saved all 2,400 assignments to `outputs/segments.csv`.

### 3. Collinearity, Spend Regression (Ridge & Lasso) & Stability

#### Viewing Feature Correlation Matrix

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
| :--- | ---: | ---: | ---: | ---: |
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

- **Pairs with `|r| > 0.9`:** `hours–HD` (`0.979`), `hours–sports` (`0.947`), `hours–channels` (`0.938`), `HD–sports` (`0.927`), `HD–channels` (`0.921`). (`sports–channels` at `0.891` is below 0.9.)

#### Next-Cycle Spend Regression (`churned = 0`: 1,508 train / 378 test)

| Model | Best `alpha` | 5-Fold CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | — | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso (`max_iter=10000`) | 0.10 | 0.9941 | 0.9930 | 20.11 | 24.65 |

- **Lasso zeroed features:** `tenure_months` (`0.0`), `hours_watched_per_week` (`0.0`), and `channels_watched` (`0.0`).
  - *Why Lasso drops correlated redundant features:* Because `hours_watched_per_week` and `channels_watched` are strongly collinear with `hd_hours_per_week` (`r = 0.979` and `0.921`) and `sports_hours_per_week`, L1 regularization saves penalty cost by zeroing out the redundant viewing totals while retaining the direct revenue drivers (`hd_hours_per_week` and `sports_hours_per_week`).
- **Stability experiment (five 80% training subsamples, coefficient of `hours_watched_per_week`):**
  - `StandardScaler + LinearRegression`: `[-5.7315, -1.7122, -4.8386, -7.7364, -4.7335]` → population std (`ddof=0`) = **`1.9451`** (sample std `ddof=1` = `2.1747`).
  - `StandardScaler + Ridge(alpha=30)`: `[13.2598, 15.5537, 13.5812, 13.0237, 13.7861]` → population std (`ddof=0`) = **`0.8955`** (sample std `ddof=1` = `1.0012`).
  - *Takeaway:* Unregularised linear regression assigns unstable, even negative weights (`-7.74` to `-1.71`) to `hours_watched_per_week` because collinear features trade weight back and forth across subsamples, whereas L2 shrinkage stabilizes the coefficient (`0.8955` vs `1.9451` std) so individual feature effects are far more trustworthy.

### 4. Top 15 Subscribers by Revenue at Risk (`outputs/retention_priority.csv`)

- **Total revenue at risk across Top 15:** **INR 8,716.53**
- **Actual churners among Top 15:** **12 of 15** (`80.0%`, compared to the `21.42%` base rate).
- *Methodological note:* Because this priority list is constructed from the held-out test-set subscribers whose April 2026 churn outcomes are already known, it illustrates the revenue-at-risk ranking workflow rather than serving as a forward-looking live evaluation.

---

## Part D

### 1. Reliable Chat-Completion Client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` calls `mock_llm.post` by default and switches to `requests.post` against OpenRouter when `LLM_MODE=live` is set in the environment (reading the secret key from `OPENROUTER_API_KEY`, never hardcoded or committed). It retries **HTTP 429 only** up to 3 times with exponential backoff (`0.05 * 2**n` seconds), raises immediately on `400`, `401`, and `404`, and emits a `RuntimeWarning` when `finish_reason == "length"`.

- **Demo (a) — Auth & URL errors:** Missing `Authorization` header returns `401` (`call_llm` raises immediately without retry); wrong URL returns `404` (`call_llm` raises immediately without retry).
- **Demo (b) — Token cap:** `max_tokens=3` returns truncated text (`"I am"`) with `finish_reason="length"`.
- **Demo (c) — Stateless memory:** Sending `"What is my name?"` alone yields `"I do not know your name."`; including the prior `"My name is Asha."` turn in `messages` yields `"Your name is Asha."`.
- **Demo (d) — Rate-limit recovery:** 30 consecutive calls after `mock_llm.reset()` trigger **3** HTTP `429` responses (on calls 9, 18, 27), all recovered seamlessly using **33** total calls to `post()`.

### 2. Prompt Design & Few-Shot Ticket Classification

Evaluated across the 146 readable tickets (excluding the 4 `...` tickets) via `ChatPromptTemplate | langchain_call_llm | StrOutputParser()`, saving `outputs/ticket_classification.csv`:

| Prompt Variant | Valid Labels (of 146) | Correct (of 146) | Accuracy | Recovered 429s |
| :--- | ---: | ---: | ---: | ---: |
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 | 0 | 0.00% | 18 |
| Strong Zero-Shot | 146 | 123 | 84.25% | 18 |
| **Few-Shot (13 examples)** | **146** | **142** | **97.26%** | **18** |

- **Four tickets misclassified by few-shot:**
  - `T0041`: *"Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan."* (true: `plan_change`, predicted: `billing`)
  - `T0094`: *"I want to cancel my subscription because the picture keeps freezing."* (true: `cancellation`, predicted: `signal`)
  - `T0110`: *"Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night."* (true: `signal`, predicted: `cancellation`)
  - `T0136`: *"Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help."* (true: `signal`, predicted: `cancellation`)
- **Common pattern & fix:** All four tickets mention **two intents** (either a passing background remark, a negated clause like *"do not want to cancel"*, or a root cause alongside a cancellation request). Adding explicit multi-intent precedence rules and contrastive few-shot examples showing negated/passing secondary topics in the prompt would resolve them without inflating output length.
- **Chain-of-Thought (CoT):** CoT prompting is worth its extra token cost on multi-step math, complex policy reasoning, or multi-constraint decisions where intermediate reasoning prevents errors, whereas simple single-label ticket routing only needs a bare category label and would incur unnecessary latency and token cost.

### 3. Validated Structured Extraction (`outputs/ticket_extractions.jsonl`)

- **Pydantic `TicketRecord` validation demos:**
  1. `urgency="3"` → coerced to integer `3` (`int`).
  2. `urgency=9` → raises `ValidationError` on field `urgency` (`less_than_equal`).
  3. `category="refund"` → raises `ValidationError` on field `category` (`literal_error`).
- **150-ticket pipeline results (using `PydanticOutputParser` + up to 2 retries with `VALIDATION ERROR:` feedback):**
  - Valid on 1st attempt: **118**
  - Valid after 1 retry: **28**
  - Sent to `manual_review` (graceful degradation without crash): **4** (the four `...` unreadable tickets)
  - Total 1st-attempt failures: **32** — **16** non-JSON replies (12 wrapped in chatty prose + 4 unreadable tickets) and **16** schema violations (6 with `urgency=7`, 10 with `category="Billing Issue"`).
  - Rate-limited calls recovered: **23**.
  - Among the 146 valid records: **31** have `wants_refund=True` and **75** have `subscriber_id=None`.
- **Production handling of `manual_review` tickets:** In production, `manual_review` tickets would be routed to a dedicated human triage queue alongside the raw ticket text and validation error logs, rather than silently dropping customer requests or halting batch processing.

### 4. Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)

- **Chunking (`size=400, overlap=60`):** **13** total chunks (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2).
- **Vector retrieval evaluation (16 `policy_eval.csv` questions, cosine space via `ONNXMiniLM_L6_V2`):**
  - Top-3 file hits (answerable): **12 of 12**
  - Top-1 file correct (answerable): **12 of 12**
  - Answerable top-1 similarity range: **`0.3340` to `0.6366`** (mean **`0.5135`**)
  - Unanswerable top-1 similarities: **`0.0694`**, **`-0.0466`**, **`0.2954`**, **`0.3037`**
  - Keyword baseline (`mock_llm.STOP` excluded): **9 of 12** top-1 correct.
- **Why semantic search beats keyword matching & closest unanswerable query:** Meaning-based embeddings map paraphrases like *"breaking up and freezing"* to *"pixelation"* and *"top-up money"* to *"recharge amount"*, whereas literal keyword overlap fails whenever a customer uses different words than the policy manual. Of the four unanswerable questions, *"Is international roaming available on the mobile app?"* (`0.3037`) comes closest to crossing the threshold because telecom terms like *"mobile app"* and *"available"* sit near Tata Play's plan and technical support vocabulary.
- **Threshold calibration & grounding:** Setting the rejection threshold at the midpoint **`0.3188`** leaves only a thin **`0.0303`** margin between the highest unanswerable (`0.3037`) and lowest answerable (`0.3340`) scores, meaning borderline queries could shift under a different embedding build. With this threshold and the grounded prompt:
  - Grounded answers containing the expected fact: **12 of 12**
  - Unanswerable questions returning exact fallback (`"I don't have enough information to answer that."`): **4 of 4**
  - Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold): all 16 questions receive the same confident hallucination (*"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."*).
- **Chunk size comparison (`size=200, overlap=30` vs `400/60`):**

| Metric | `size=400, overlap=60` | `size=200, overlap=30` |
| :--- | ---: | ---: |
| Total Chunks | 13 | 25 |
| Expected Fact in Top-3 Chunks | 12 of 12 | 11 of 12 |
| Grounded Answers with Expected Fact | 12 of 12 | 8 of 12 |

- **Why smaller chunks lost information:** Splitting policies into 200-character pieces severs conditions from their remedies mid-sentence and dilutes contextual cues inside each chunk vector, causing retrieval to miss 1 fact in the top 3 and leaving retrieved fragments too incomplete for the grounded generator to match 4 of 12 questions.

### 5. End-to-End Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)

Running `build_brief(subscriber_id)` across all 15 priority subscribers (reading SQLite via SQL, building features with `features.py`, asserting 4-decimal agreement with `churn_model.joblib`, retrieving policy context from ChromaDB, and validating `RetentionBrief` with Pydantic + consistency checks):

- **Valid & consistent briefs:** **15 of 15** (1 rate limit recovered).
- **Risk band counts:** **14 High** (`prob >= 0.40`), **1 Medium** (`0.20 <= prob < 0.40`), **0 Low**.
- **Recommended action counts & policy rule verification:**

| Policy Rule Condition | Recommended Action | Briefs Count | Policy Source |
| :--- | :--- | ---: | :--- |
| `risk_band == "High"` and `failed_recharges_6m >= 3` | Offer an auto-renew setup call and a 7 day grace extension. | 4 | `retention_offers_policy.txt` |
| `risk_band == "High"`, `failed_recharges_6m < 3`, `tenure_months >= 12` | Offer a loyalty discount of 15 percent on the next three recharges. | 4 | `retention_offers_policy.txt` |
| `risk_band == "High"`, `failed_recharges_6m < 3`, `tenure_months < 12` | Offer a free add-on pack for 2 months. | 6 | `retention_offers_policy.txt` |
| `risk_band` is `Medium` or `Low` | No retention offer applies; keep monitoring the account. | 1 | `retention_offers_policy.txt` |

All 15 briefs adhere 100% to `retention_offers_policy.txt` and pass every consistency check.

---

## Limitations and Next Steps

1. **Synthetic, Single-Snapshot Dataset:** All 2,400 subscribers, 12,985 recharges, and 150 tickets were generated synthetically for a single observation cutoff (`2026-03-31`) and April 2026 outcome window; real subscriber behaviour exhibits seasonality, regional promotions, and concept drift over time. *Next step:* Validate the pipeline on multi-month rolling time splits (out-of-time backtesting) before production rollout.
2. **Offline Deterministic Mock LLM (`mock_llm.py`):** Ticket routing, structured extraction, RAG generation, and brief creation were evaluated against a rule-based offline simulator rather than a live foundation model, so linguistic nuance on messy real-world complaints is not yet stress-tested. *Next step:* Benchmark prompts on real anonymised support tickets via `LLM_MODE=live` with token/latency logging.
3. **Retrospective Test-Set Priority List:** The 15-subscriber priority table in Part C is built from the held-out test set whose churn outcomes are already known, making it a retrospective illustration rather than a live forward-looking campaign list. *Next step:* Score active current-cycle subscribers (`churned = 0` at snapshot) and track actual retention uplift via an A/B holdout test.
4. **Thin Retrieval Rejection Margin (`0.0303`):** The gap between the highest unanswerable cosine similarity (`0.3037`) and lowest answerable score (`0.3340`) is narrow, risking false rejections or false answers on novel user phrasing. *Next step:* Combine semantic similarity with hybrid BM25 keyword scoring or a cross-encoder reranker and expand policy FAQs with common customer phrasings.
5. **Offer Eligibility History Not Tracked in DB:** The policy states that subscribers who accepted a retention offer in the last 180 days are ineligible for another, but no historical offer-redemption table exists in `tataplay.db`. *Next step:* Add an `offers_history` SQLite table and enforce the 180-day cooldown rule inside `copilot.py` before generating offers.
