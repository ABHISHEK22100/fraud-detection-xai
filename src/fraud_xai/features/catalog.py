"""Documented feature catalog.

Every model input is listed here with the leakage rule that applies to it.
The dashboard tooltips and the README both read from this catalog.
"""

from __future__ import annotations

from typing import TypedDict


class FeatureSpec(TypedDict):
    name: str
    group: str
    description: str
    leakage_rule: str


FEATURE_CATALOG: list[FeatureSpec] = [
    {
        "name": "amount",
        "group": "transaction",
        "description": "Transaction amount in simulator currency units.",
        "leakage_rule": "Known at authorisation time.",
    },
    {
        "name": "amount_log",
        "group": "transaction",
        "description": "Natural log of 1 + amount. Compresses the long right tail.",
        "leakage_rule": "Known at authorisation time.",
    },
    {
        "name": "hour",
        "group": "time",
        "description": "Hour of day, 0-23.",
        "leakage_rule": "Known at authorisation time.",
    },
    {
        "name": "day_of_week",
        "group": "time",
        "description": "Day of week, Sunday = 0 through Saturday = 6.",
        "leakage_rule": "Known at authorisation time.",
    },
    {
        "name": "is_weekend",
        "group": "time",
        "description": "1 if Saturday or Sunday, else 0.",
        "leakage_rule": "Known at authorisation time.",
    },
    {
        "name": "is_night",
        "group": "time",
        "description": "1 if the hour is before 06:00 or at/after 22:00.",
        "leakage_rule": "Known at authorisation time.",
    },
    {
        "name": "cust_tx_count_1h",
        "group": "velocity",
        "description": "Number of earlier transactions by the same customer in the previous 1 hour.",
        "leakage_rule": "Counts only transactions strictly before the current one.",
    },
    {
        "name": "cust_tx_count_24h",
        "group": "velocity",
        "description": "Number of earlier transactions by the same customer in the previous 24 hours.",
        "leakage_rule": "Counts only transactions strictly before the current one.",
    },
    {
        "name": "cust_tx_count_7d",
        "group": "velocity",
        "description": "Number of earlier transactions by the same customer in the previous 7 days.",
        "leakage_rule": "Counts only transactions strictly before the current one.",
    },
    {
        "name": "cust_avg_amount_7d",
        "group": "customer_habit",
        "description": "Mean amount of the customer's earlier transactions in the previous 7 days.",
        "leakage_rule": "Excludes the current amount. Missing history is filled with the current amount.",
    },
    {
        "name": "cust_avg_amount_30d",
        "group": "customer_habit",
        "description": "Mean amount of the customer's earlier transactions in the previous 30 days.",
        "leakage_rule": "Excludes the current amount. Missing history is filled with the current amount.",
    },
    {
        "name": "amount_to_cust_avg_7d",
        "group": "customer_habit",
        "description": "Current amount divided by the customer's 7-day rolling average.",
        "leakage_rule": "Uses only past customer amounts in the denominator.",
    },
    {
        "name": "amount_to_cust_avg_30d",
        "group": "customer_habit",
        "description": "Current amount divided by the customer's 30-day rolling average.",
        "leakage_rule": "Uses only past customer amounts in the denominator.",
    },
    {
        "name": "amount_zscore_30d",
        "group": "customer_habit",
        "description": "How many 30-day standard deviations the amount sits above the customer's past mean.",
        "leakage_rule": "Mean and standard deviation use only earlier transactions.",
    },
    {
        "name": "seconds_since_cust_prev_tx",
        "group": "velocity",
        "description": "Seconds since this customer's previous transaction. First transaction uses 7 days.",
        "leakage_rule": "Looks only backward.",
    },
    {
        "name": "term_tx_count_24h",
        "group": "terminal",
        "description": "Earlier transactions on the same terminal in the previous 24 hours.",
        "leakage_rule": "Counts only transactions strictly before the current one.",
    },
    {
        "name": "term_tx_count_7d",
        "group": "terminal",
        "description": "Earlier transactions on the same terminal in the previous 7 days.",
        "leakage_rule": "Counts only transactions strictly before the current one.",
    },
    {
        "name": "term_avg_amount_7d",
        "group": "terminal",
        "description": "Mean amount of earlier transactions on this terminal in the previous 7 days.",
        "leakage_rule": "Excludes the current amount.",
    },
    {
        "name": "amount_to_term_avg_7d",
        "group": "terminal",
        "description": "Current amount divided by the terminal's 7-day rolling average.",
        "leakage_rule": "Uses only past terminal amounts in the denominator.",
    },
    {
        "name": "term_tx_count_delayed",
        "group": "terminal_risk",
        "description": "Transactions on this terminal in the window that ends 7 days ago and starts 35 days ago.",
        "leakage_rule": "The 7-day delay keeps recent, still-unconfirmed labels out of the feature.",
    },
    {
        "name": "term_fraud_count_delayed",
        "group": "terminal_risk",
        "description": "Confirmed frauds on this terminal in the delayed 28-day window.",
        "leakage_rule": "Uses labels only after the 7-day investigation delay.",
    },
    {
        "name": "term_fraud_rate_delayed",
        "group": "terminal_risk",
        "description": "Delayed fraud count divided by delayed transaction count. Zero when the window is empty.",
        "leakage_rule": "Same delay as the counts above. The current label is never used.",
    },
    {
        "name": "cust_fraud_count_delayed",
        "group": "customer_habit",
        "description": "Confirmed frauds on this customer in the delayed 28-day window.",
        "leakage_rule": "Uses labels only after the 7-day investigation delay.",
    },
]

FEATURE_COLUMNS: list[str] = [spec["name"] for spec in FEATURE_CATALOG]

ID_COLUMNS = [
    "transaction_id",
    "tx_datetime",
    "customer_id",
    "terminal_id",
    "tx_time_days",
    "is_fraud",
    "fraud_scenario",
]
