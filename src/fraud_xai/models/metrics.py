"""Ranking metrics, cost curves, and threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from fraud_xai.config import ANALYST_REVIEW_COST, FIXED_FPR, PRECISION_AT_K


def recall_at_fpr(
    y_true: np.ndarray, scores: np.ndarray, max_fpr: float = FIXED_FPR
) -> dict[str, float]:
    """Highest recall achievable while keeping the false-positive rate at or below max_fpr."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    n_neg = max(int((y_true == 0).sum()), 1)
    n_pos = max(int((y_true == 1).sum()), 1)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = 0
    fp = 0
    best_recall = 0.0
    best_threshold = float(scores.max() + 1.0) if scores.size else 1.0
    for i, label in enumerate(y_sorted):
        if label == 1:
            tp += 1
        else:
            fp += 1
        fpr = fp / n_neg
        if fpr <= max_fpr:
            recall = tp / n_pos
            if recall >= best_recall:
                best_recall = recall
                best_threshold = float(scores[order[i]])
        else:
            break
    return {"recall_at_fpr": best_recall, "fpr_cap": max_fpr, "threshold": best_threshold}


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    k = min(int(k), len(y_true))
    if k <= 0:
        return 0.0
    top = np.argsort(-scores, kind="mergesort")[:k]
    return float(y_true[top].mean())


def confusion_at_threshold(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, int]:
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def expected_savings(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_cost: float = ANALYST_REVIEW_COST,
) -> dict[str, float]:
    """Savings versus reviewing nothing.

    Missed fraud costs the transaction amount. Every alert costs `review_cost`,
    including true positives, because an analyst still opens the case.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    amounts = np.asarray(amounts).astype(float)
    alert = scores >= threshold
    fraud = y_true == 1
    caught_amount = float(amounts[alert & fraud].sum())
    missed_amount = float(amounts[~alert & fraud].sum())
    n_alerts = int(alert.sum())
    review_spend = n_alerts * review_cost
    fraud_loss_no_model = float(amounts[fraud].sum())
    savings = caught_amount - review_spend
    return {
        "threshold": float(threshold),
        "n_alerts": n_alerts,
        "caught_fraud_amount": caught_amount,
        "missed_fraud_amount": missed_amount,
        "review_spend": review_spend,
        "fraud_loss_without_model": fraud_loss_no_model,
        "expected_savings": savings,
        "precision": float(y_true[alert].mean()) if n_alerts else 0.0,
        "recall": float(alert[fraud].mean()) if fraud.any() else 0.0,
    }


def choose_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    review_cost: float = ANALYST_REVIEW_COST,
    n_grid: int = 201,
) -> tuple[float, pd.DataFrame]:
    """Pick the validation threshold that maximises expected savings."""
    scores = np.asarray(scores).astype(float)
    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, n_grid)))
    # Include a threshold above the max so "alert nobody" is considered.
    grid = np.concatenate([grid, [scores.max() + 1e-9]])
    rows = [expected_savings(y_true, scores, amounts, float(t), review_cost) for t in grid]
    table = pd.DataFrame(rows)
    best = table.loc[table["expected_savings"].idxmax()]
    return float(best["threshold"]), table


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    out: dict[str, Any] = {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "prevalence": float(y_true.mean()),
        "n": int(len(y_true)),
        "n_fraud": int(y_true.sum()),
    }
    out.update(recall_at_fpr(y_true, scores, FIXED_FPR))
    for k in PRECISION_AT_K:
        out[f"precision_at_{k}"] = precision_at_k(y_true, scores, k)
    return out
