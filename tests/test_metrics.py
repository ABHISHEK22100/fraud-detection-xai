import numpy as np
import pandas as pd

from fraud_xai.explain.reasons import sentence_for_feature
from fraud_xai.models.metrics import expected_savings, precision_at_k, recall_at_fpr
from fraud_xai.models.split import time_split
from fraud_xai.monitoring.drift import psi


def test_time_split_is_ordered():
    frame = pd.DataFrame({"tx_time_days": list(range(90)), "is_fraud": [0] * 90})
    train, val, test = time_split(frame)
    assert train["tx_time_days"].max() < val["tx_time_days"].min()
    assert val["tx_time_days"].max() < test["tx_time_days"].min()


def test_expected_savings_prefers_catching_expensive_fraud():
    y = np.array([0, 1, 1])
    amounts = np.array([10.0, 100.0, 8.0])
    scores = np.array([0.1, 0.9, 0.2])
    caught = expected_savings(y, scores, amounts, threshold=0.5, review_cost=5.0)
    none = expected_savings(y, scores, amounts, threshold=1.1, review_cost=5.0)
    assert caught["expected_savings"] > none["expected_savings"]
    assert caught["caught_fraud_amount"] == 100.0


def test_precision_at_k_and_recall_at_fpr():
    y = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    assert precision_at_k(y, scores, 3) == 1.0
    rec = recall_at_fpr(y, scores, max_fpr=0.34)
    assert rec["recall_at_fpr"] > 0


def test_reason_sentence_mentions_customer_average():
    row = pd.Series({"amount": 80.0})
    text = sentence_for_feature("amount_to_cust_avg_30d", 8.0, row)
    assert "8.0x" in text
    assert "customer" in text


def test_psi_is_zero_for_identical_samples():
    x = np.linspace(0, 1, 200)
    assert psi(x, x) < 1e-9
