# Model card

**Author:** Abhishek Kumar  
**Model:** Calibrated LightGBM binary classifier  
**Task:** Score a card payment for fraud risk at authorisation time  
**Version:** 1.0.0

## Intended use

This model is a portfolio demonstration of an interview-ready fraud workflow: time-based evaluation, delayed labels, calibrated scores, a cost-based threshold, and per-transaction explanations. It is trained on simulated payments. It is not approved for production decisioning on real cards.

## Data

Transactions are generated locally by an independent implementation of the simulator design in Le Borgne, Siblini, Lebichot and Bontempi, *Reproducible Machine Learning for Credit Card Fraud Detection*. Each row has a timestamp, customer, terminal, amount, and fraud label. No Kaggle download and no API key are required.

Fraud labels are treated as unavailable for 7 days. Terminal-risk and customer-risk features only use labels older than that delay.

## Split

- Train: days 0-59
- Validation: days 60-74
- Test: days 75-89

The split is chronological. A random split would leak future fraud patterns into training.

## Features

See `src/fraud_xai/features/catalog.py`. Inputs include amount, time of day, customer velocity, amount versus the customer's rolling average, and delayed terminal risk. The current transaction's label is never a feature.

## Training

- Baseline 1: fixed business rules
- Baseline 2: logistic regression with balanced class weights, then isotonic calibration
- Champion: LightGBM with `scale_pos_weight`, early stopping on validation AUC, then isotonic calibration on validation scores

SMOTE is not used. Resampling a time-ordered fraud stream invents transactions that never happened and can leak the future.

## Decision threshold

The operating threshold maximises expected savings on the validation set.

- Missed fraud costs the transaction amount
- Every alert costs a fixed analyst review fee of 5.00

Expected savings equal the amount of fraud caught minus the review spend.

## Evaluation

Reported on the held-out test period: PR-AUC, ROC-AUC, recall at a 1% false-positive rate, precision at top-k, confusion matrix at the chosen threshold, and expected savings. Numbers in the README and dashboard are written by the training run, not typed by hand.

## Explainability

SHAP TreeExplainer attributes each score to the input features. The dashboard turns the largest positive contributions into plain-English reason codes, for example "Amount is 8.0x this customer's average over the last 30 days."

## Limitations

- The data are simulated. Real issuer data have richer channels, merchant categories, and delayed, noisy labels.
- Scenario 1 (amount above 220) is intentionally easy.
- Labels in the live replay are written back after scoring so later delayed features can use them. A production system would wait for the investigation outcome.
- Currency figures are simulator units, formatted with two decimals.

## Ethical notes

A false positive inconveniences a genuine customer. A false negative loses money. The threshold is therefore chosen from an explicit cost matrix rather than from accuracy.
