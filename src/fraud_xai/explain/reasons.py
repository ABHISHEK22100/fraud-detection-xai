"""Turn feature values and SHAP contributions into plain-English reason codes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _fmt_amount(value: float) -> str:
    return f"{value:,.2f}"


def sentence_for_feature(name: str, value: float, row: pd.Series) -> str:
    """One sentence for a single feature, using the transaction context."""
    if name == "amount":
        return f"Amount is {_fmt_amount(value)}, which is large relative to typical spend."
    if name == "amount_log":
        return (
            f"Log amount is {value:.2f}, reflecting a {_fmt_amount(float(row['amount']))} payment."
        )
    if name == "hour":
        return f"The payment was made at {int(value):02d}:00."
    if name == "day_of_week":
        labels = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
        return f"The payment was made on {labels[int(value) % 7]}."
    if name == "is_weekend":
        return (
            "The payment was made on a weekend."
            if value >= 0.5
            else "The payment was made on a weekday."
        )
    if name == "is_night":
        return (
            "The payment was made at night."
            if value >= 0.5
            else "The payment was made during daytime hours."
        )
    if name == "cust_tx_count_1h":
        n = int(value)
        return f"This customer already made {n} other transaction{'s' if n != 1 else ''} in the last hour."
    if name == "cust_tx_count_24h":
        n = int(value)
        return (
            f"This customer made {n} other transaction{'s' if n != 1 else ''} in the last 24 hours."
        )
    if name == "cust_tx_count_7d":
        n = int(value)
        return (
            f"This customer made {n} other transaction{'s' if n != 1 else ''} in the last 7 days."
        )
    if name == "cust_avg_amount_7d":
        return f"This customer's average amount over the last 7 days is {_fmt_amount(value)}."
    if name == "cust_avg_amount_30d":
        return f"This customer's average amount over the last 30 days is {_fmt_amount(value)}."
    if name == "amount_to_cust_avg_7d":
        return f"Amount is {value:.1f}x this customer's average over the last 7 days."
    if name == "amount_to_cust_avg_30d":
        return f"Amount is {value:.1f}x this customer's average over the last 30 days."
    if name == "amount_zscore_30d":
        return f"Amount is {value:.1f} standard deviations from this customer's 30-day average."
    if name == "seconds_since_cust_prev_tx":
        minutes = value / 60.0
        if minutes < 90:
            return f"Only {minutes:.0f} minutes passed since this customer's previous transaction."
        hours = value / 3600.0
        return f"{hours:.1f} hours passed since this customer's previous transaction."
    if name == "term_tx_count_24h":
        n = int(value)
        return f"This terminal already processed {n} other transaction{'s' if n != 1 else ''} in the last 24 hours."
    if name == "term_tx_count_7d":
        n = int(value)
        return f"This terminal processed {n} other transaction{'s' if n != 1 else ''} in the last 7 days."
    if name == "term_avg_amount_7d":
        return f"This terminal's average amount over the last 7 days is {_fmt_amount(value)}."
    if name == "amount_to_term_avg_7d":
        return f"Amount is {value:.1f}x this terminal's average over the last 7 days."
    if name == "term_tx_count_delayed":
        n = int(value)
        return f"This terminal had {n} transactions in the delayed risk window."
    if name == "term_fraud_count_delayed":
        n = int(value)
        return f"This terminal had {n} confirmed fraud{'s' if n != 1 else ''} after the 7-day label delay."
    if name == "term_fraud_rate_delayed":
        return f"This terminal's delayed fraud rate is {value:.1%}."
    if name == "cust_fraud_count_delayed":
        n = int(value)
        return f"This customer had {n} confirmed fraud{'s' if n != 1 else ''} after the 7-day label delay."
    return f"{name} = {value:.3f}."


def reason_codes(
    row: pd.Series,
    shap_values: np.ndarray,
    feature_names: list[str],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Return the top features pushing the score toward fraud, as sentences."""
    contrib = np.asarray(shap_values, dtype=float)
    order = np.argsort(-contrib)
    reasons: list[dict[str, Any]] = []
    for idx in order:
        if contrib[idx] <= 0:
            break
        name = feature_names[int(idx)]
        value = float(row[name])
        reasons.append(
            {
                "feature": name,
                "value": value,
                "shap": float(contrib[idx]),
                "sentence": sentence_for_feature(name, value, row),
            }
        )
        if len(reasons) >= top_k:
            break
    if not reasons:
        reasons.append(
            {
                "feature": "score",
                "value": 0.0,
                "shap": 0.0,
                "sentence": "No single feature pushed this score strongly toward fraud.",
            }
        )
    return reasons
