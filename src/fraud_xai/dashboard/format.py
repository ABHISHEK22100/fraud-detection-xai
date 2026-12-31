"""Consistent number formatting for the dashboard."""

from __future__ import annotations


def fmt_int(value: float | int) -> str:
    return f"{int(round(value)):,}"


def fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def fmt_amount(value: float) -> str:
    return f"{value:,.2f}"


def fmt_score(value: float) -> str:
    return f"{value:.3f}"


def fmt_ms(value: float) -> str:
    return f"{value:.1f} ms"


FEATURE_LABELS = {
    "amount": "Amount",
    "amount_log": "Log amount",
    "hour": "Hour of day",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend",
    "is_night": "Night",
    "cust_tx_count_1h": "Customer transactions, 1 hour",
    "cust_tx_count_24h": "Customer transactions, 24 hours",
    "cust_tx_count_7d": "Customer transactions, 7 days",
    "cust_avg_amount_7d": "Customer average amount, 7 days",
    "cust_avg_amount_30d": "Customer average amount, 30 days",
    "amount_to_cust_avg_7d": "Amount vs 7-day customer average",
    "amount_to_cust_avg_30d": "Amount vs 30-day customer average",
    "amount_zscore_30d": "Amount z-score, 30 days",
    "seconds_since_cust_prev_tx": "Seconds since previous payment",
    "term_tx_count_24h": "Terminal transactions, 24 hours",
    "term_tx_count_7d": "Terminal transactions, 7 days",
    "term_avg_amount_7d": "Terminal average amount, 7 days",
    "amount_to_term_avg_7d": "Amount vs 7-day terminal average",
    "term_tx_count_delayed": "Terminal volume, delayed window",
    "term_fraud_count_delayed": "Terminal fraud count, delayed",
    "term_fraud_rate_delayed": "Terminal fraud rate, delayed",
    "cust_fraud_count_delayed": "Customer fraud count, delayed",
    "model_score": "Model score",
}


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name)
