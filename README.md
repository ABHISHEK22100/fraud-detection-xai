# Explainable real-time fraud detection

Scores card payments for fraud, explains each alert in plain English, and replays held-out transactions as a live stream.

**Author:** Abhishek Kumar  
**Education:** Final-year B.Tech, University of Lucknow

A fraud analyst needs more than a score. This project builds time-aware features, picks a cost-based threshold, calibrates probabilities, and attaches a reason to every flag. Every metric below comes from the pipeline run stored in `artifacts/`.

![Overview](docs/screenshots/01-overview.png)

## Key results

Held-out test period. Thresholds were chosen on validation, then applied once to test.

The simulator produced **438,458** payments, of which **6,660** were fraud.

| Model | PR-AUC | ROC-AUC |
| --- | ---: | ---: |
| Rules | 0.390 | 0.861 |
| Logistic regression | 0.363 | 0.893 |
| LightGBM, calibrated | **0.584** | **0.901** |

Champion on the test period: calibrated LightGBM, cost threshold **0.139**.

| Test operating point | Value |
| --- | ---: |
| Fraud caught | 946 of 1,250 |
| Alert precision | 47.1% |
| Recall | 75.7% |
| Alerts | 2,008 |
| Expected savings | 145,838.51 |
| Live score latency, p95 | 488.1 ms |

Live latency was measured by replaying 400 held-out payments through the online feature SQL and model. Most of that time is the point-in-time SQL, not the tree model.

## Problem

Card fraud is rare, delayed, and expensive to miss. A useful detector has to:

- Rank rare frauds above ordinary payments (PR-AUC matters more than accuracy).
- Use only information available at authorisation time.
- Wait for labels. A fraud confirmed today cannot be a feature for a payment made yesterday.
- Choose a threshold from costs, because a missed fraud and a needless review are not equal mistakes.

## Architecture

```mermaid
flowchart LR
  sim[Transaction simulator] --> duck[DuckDB ledger]
  duck --> sql[SQL feature pipeline]
  sql --> split[Time-based split]
  split --> models[Rules, logistic regression, LightGBM]
  models --> cal[Isotonic calibration]
  cal --> cost[Cost-based threshold]
  cost --> shap[SHAP and reason codes]
  cost --> dash[Streamlit dashboard]
  sql --> api[FastAPI scorer]
  api --> dash
  cost --> drift[PSI drift report]
```

Batch training and live scoring share the same feature definitions. Batch jobs run `features/sql/batch_features.sql`. The online scorer runs `features/sql/point_features.sql` for one new row. A unit test checks that the two paths match.

## Tech stack

- Python 3.11+
- DuckDB SQL for batch and point-in-time features
- LightGBM, scikit-learn, SHAP
- Streamlit dashboard and FastAPI scorer
- pytest and Ruff

## Data

The project does not use the Kaggle API and does not need an API key.

Transactions are generated locally by an independent implementation of the simulator design in:

> Yann Le Borgne, Wissam Siblini, Bertrand Lebichot, Gianluca Bontempi. *Reproducible Machine Learning for Credit Card Fraud Detection - Practical Handbook*. Université Libre de Bruxelles.

The handbook code is GPL-3.0. This repository does not copy that source. It reimplements the published design: customer and terminal geography, Poisson spending frequency, and three labelled fraud scenarios.

| Item | Value |
| --- | --- |
| Transactions | 438,458 |
| Fraud cases | 6,660 |
| Fraud rate | 1.519% |
| Customers with at least one payment | 2,491 |
| Terminals | 5,000 |
| Period | 2018-04-01 to 2018-06-29 |
| Licence of this generated table | Produced by this repository; cite the handbook design |

Columns are interpretable: timestamp, customer, terminal, amount, fraud label, and fraud scenario. Amounts are simulator units, shown with two decimal places.

Fraud scenarios:

1. Amount above 220. An obvious pattern a baseline must catch.
2. Two terminals per day are compromised for 28 days.
3. Three customers per day are compromised for 14 days. One third of their payments have the amount multiplied by 5.

Raw transactions are not stored in git. `make data` regenerates them. The dashboard reads the smaller cached artefacts in `artifacts/`.

## Features

All features are computed in DuckDB SQL. Rolling windows look only backward. The current label is never an input.

| Feature | Meaning | Leakage rule |
| --- | --- | --- |
| `amount`, `amount_log` | Payment size and its log | Known at authorisation |
| `hour`, `day_of_week`, `is_weekend`, `is_night` | Calendar context | Known at authorisation |
| `cust_tx_count_1h`, `cust_tx_count_24h`, `cust_tx_count_7d` | Customer velocity | Earlier payments only |
| `cust_avg_amount_7d`, `cust_avg_amount_30d` | Customer's recent average | Excludes the current amount |
| `amount_to_cust_avg_7d`, `amount_to_cust_avg_30d` | Amount relative to that average | Past amounts only |
| `amount_zscore_30d` | Amount versus the customer's 30-day spread | Past amounts only |
| `seconds_since_cust_prev_tx` | Gap since the previous payment | Looks backward |
| `term_tx_count_24h`, `term_tx_count_7d` | Terminal velocity | Earlier payments only |
| `term_avg_amount_7d`, `amount_to_term_avg_7d` | Terminal amount context | Excludes the current amount |
| `term_tx_count_delayed`, `term_fraud_count_delayed`, `term_fraud_rate_delayed` | Terminal risk in `[t-35d, t-7d]` | 7-day label delay |
| `cust_fraud_count_delayed` | Customer fraud count in the same delayed window | 7-day label delay |

The full catalog, including cold-start fills, is in `src/fraud_xai/features/catalog.py`.

## Split and models

The split is chronological:

- Train: days 0-59, 292,275 payments, fraud rate 1.399%
- Validation: days 60-74, 73,325 payments, fraud rate 1.800%
- Test: days 75-89, 72,858 payments, fraud rate 1.716%

A random split would leak future fraud campaigns into training.

Models:

- **Rules.** Fixed score from amount above 220, amount at least 3x the customer's 30-day average, delayed terminal fraud rate at least 5%, and two or more other customer payments in the last hour.
- **Logistic regression.** Standardised features, balanced class weights, isotonic calibration on validation.
- **LightGBM.** `scale_pos_weight` for imbalance, early stopping on validation AUC, isotonic calibration on validation. SMOTE is not used.

The operating threshold maximises expected savings on validation:

- Missed fraud costs the transaction amount.
- Every alert costs 5.00 for analyst review.

Expected savings = fraud amount caught − review spend.

## Full test comparison

| Model | PR-AUC | ROC-AUC | Recall at 1% FPR | Precision at 100 | Expected savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules | 0.390 | 0.861 | 0.399 | 1.000 | 129,357.65 |
| Logistic regression | 0.363 | 0.893 | 0.482 | 0.400 | 142,365.61 |
| LightGBM, calibrated | 0.584 | 0.901 | 0.715 | 1.000 | 145,838.51 |

| Test operating point | Value |
| --- | ---: |
| Alerts | 2,008 |
| True positives | 946 |
| False positives | 1,062 |
| False negatives | 304 |
| Alert precision | 47.1% |
| Recall | 75.7% |
| Fraud caught | 946 / 1,250 |
| Expected savings | 145,838.51 |

| Latency | Value |
| --- | ---: |
| p50 | 256.5 ms |
| p95 | 488.1 ms |
| p99 | 778.1 ms |

Drift, training period versus test period: largest PSI is 0.128 on the model score (moderate shift). Amount, hour, customer velocity, amount ratio, and delayed terminal fraud rate all stayed below 0.10.

The strongest global SHAP features on a 2,000-row test sample are delayed terminal fraud rate, amount versus the customer's 30-day average, and the amount z-score.

## Dashboard

```bash
make app
```

Pages:

- **Overview.** Test-period KPIs: volume, fraud rate, fraud caught, money saved, alert precision.
- **Live monitor.** Start and pause a replay of held-out payments. Flagged rows are highlighted.
- **Investigate.** Risk score, SHAP waterfall, and reason codes such as "Amount is 4.2x this customer's average over the last 30 days."
- **Model performance.** Comparison table, PR curve, threshold slider, confusion matrix.
- **Drift.** PSI summary and global SHAP importance.

The dashboard reads cached artefacts, so it starts without retraining.

![Live monitor](docs/screenshots/02-live-monitor.png)

![Investigate](docs/screenshots/03-investigate.png)

![Model performance](docs/screenshots/04-model-performance.png)

![Drift](docs/screenshots/05-drift.png)

![SHAP importance](docs/screenshots/05-shap-importance.png)

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

make app
```

The cached artefacts in `artifacts/` are enough to open the dashboard after install.

To regenerate data, features, the model, and metrics:

```bash
make pipeline
```

Or run the stages separately:

```bash
make data
make train
make evaluate
```

In another terminal:

```bash
make api
```

Score a payment:

```bash
curl -X POST http://127.0.0.1:8000/score \
  -H 'content-type: application/json' \
  -d '{"tx_datetime":"2018-06-16 12:00:00","customer_id":10,"terminal_id":20,"amount":240.5,"tx_time_days":76}'
```

Other commands: `make test`, `make lint`.

## Project structure

```
.
├── artifacts/                 Cached model, metrics, scores, SHAP, and drift reports
├── docs/screenshots/          Dashboard screenshots
├── src/fraud_xai/
│   ├── dashboard/             Streamlit app
│   ├── data/                  Simulator and DuckDB loader
│   ├── explain/               SHAP values and reason codes
│   ├── features/              Feature catalog and SQL
│   ├── models/                Split, baselines, training, metrics
│   ├── monitoring/            PSI drift report
│   ├── serving/               Online scorer and FastAPI app
│   └── pipeline.py            CLI for data, train, evaluate
├── tests/                     Leakage, parity, metrics, and API tests
├── MODEL_CARD.md
├── Makefile
└── pyproject.toml
```

## Design decisions

- Interpretable columns beat anonymised PCA features for an explanation a reviewer can defend.
- Labels are delayed by 7 days before they enter a risk feature.
- The threshold is a business choice, not the default 0.5.
- Calibration is fit on validation only.
- Live scoring recomputes features. It does not look up a precomputed training row.

## Limitations

- The payments are simulated. Real issuer data have channels, merchant categories, and noisy labels.
- Scenario 1 is intentionally easy.
- Online latency is dominated by SQL over the in-memory ledger.
- After a live score, the replay writes the simulator label back so later delayed features can use it. A production system would wait for the investigation.

## Next steps

- Persist the scoring ledger in DuckDB on disk and measure latency under concurrent requests.
- Add a reject-inference check for alerts that analysts never review.
- Monitor calibration drift, in addition to feature PSI, once labels arrive.

## Author

Abhishek Kumar  
Final-year B.Tech, University of Lucknow

See `MODEL_CARD.md` for intended use, evaluation, and limitations. Code is released under the MIT licence.
