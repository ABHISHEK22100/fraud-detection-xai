"""Card-transaction simulator.

The design follows the public simulator in Le Borgne, Siblini, Lebichot and
Bontempi, *Reproducible Machine Learning for Credit Card Fraud Detection*
(Université Libre de Bruxelles). This module is an independent implementation
of that published design: customer and terminal geography, Poisson spend
frequency, and three labelled fraud scenarios. It does not copy the handbook
source (GPL-3.0).

Columns are interpretable on purpose: amount, timestamp, customer, terminal.
No API key or external download is required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_xai.config import (
    N_CUSTOMERS,
    N_DAYS,
    N_TERMINALS,
    RANDOM_SEED,
    START_DATE,
    TERMINAL_RADIUS,
)


@dataclass(frozen=True)
class SimulatedData:
    customers: pd.DataFrame
    terminals: pd.DataFrame
    transactions: pd.DataFrame


def generate_customer_profiles(n_customers: int, rng: np.random.Generator) -> pd.DataFrame:
    mean_amount = rng.uniform(5.0, 100.0, size=n_customers)
    return pd.DataFrame(
        {
            "customer_id": np.arange(n_customers, dtype=np.int32),
            "x_customer": rng.uniform(0.0, 100.0, size=n_customers),
            "y_customer": rng.uniform(0.0, 100.0, size=n_customers),
            "mean_amount": mean_amount,
            "std_amount": mean_amount / 2.0,
            "mean_nb_tx_per_day": rng.uniform(0.0, 4.0, size=n_customers),
        }
    )


def generate_terminal_profiles(n_terminals: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "terminal_id": np.arange(n_terminals, dtype=np.int32),
            "x_terminal": rng.uniform(0.0, 100.0, size=n_terminals),
            "y_terminal": rng.uniform(0.0, 100.0, size=n_terminals),
        }
    )


def assign_available_terminals(
    customers: pd.DataFrame,
    terminals: pd.DataFrame,
    radius: float,
) -> list[np.ndarray]:
    """Terminals within `radius` of each customer. Empty lists fall back to the nearest terminal."""
    cust_xy = customers[["x_customer", "y_customer"]].to_numpy(dtype=np.float64)
    term_xy = terminals[["x_terminal", "y_terminal"]].to_numpy(dtype=np.float64)
    available: list[np.ndarray] = []
    for xy in cust_xy:
        dist = np.sqrt(((term_xy - xy) ** 2).sum(axis=1))
        ids = np.flatnonzero(dist < radius).astype(np.int32)
        if ids.size == 0:
            ids = np.array([int(np.argmin(dist))], dtype=np.int32)
        available.append(ids)
    return available


def generate_legit_transactions(
    customers: pd.DataFrame,
    available_terminals: list[np.ndarray],
    n_days: int,
    start_date: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate legitimate transactions. Fraud labels are applied later."""
    rows: list[tuple[int, int, int, float, int]] = []
    start = pd.Timestamp(start_date)

    for rec in customers.itertuples(index=False):
        terminals = available_terminals[int(rec.customer_id)]
        for day in range(n_days):
            n_tx = int(rng.poisson(rec.mean_nb_tx_per_day))
            if n_tx <= 0:
                continue
            # Most spend happens around midday; times outside the day are dropped,
            # matching the handbook simulator's daily activity curve.
            seconds = rng.normal(86_400 / 2, 20_000, size=n_tx)
            amounts = rng.normal(rec.mean_amount, rec.std_amount, size=n_tx)
            chosen = rng.choice(terminals, size=n_tx)
            for t_sec, amount, terminal_id in zip(seconds, amounts, chosen, strict=True):
                t_sec_i = int(t_sec)
                if t_sec_i <= 0 or t_sec_i >= 86_400:
                    continue
                if amount < 0:
                    amount = float(rng.uniform(0.0, rec.mean_amount * 2.0))
                rows.append(
                    (
                        day * 86_400 + t_sec_i,
                        int(rec.customer_id),
                        int(terminal_id),
                        round(float(amount), 2),
                        day,
                    )
                )

    frame = pd.DataFrame(
        rows,
        columns=["tx_time_seconds", "customer_id", "terminal_id", "amount", "tx_time_days"],
    )
    frame["tx_datetime"] = start + pd.to_timedelta(frame["tx_time_seconds"], unit="s")
    frame = frame.sort_values(["tx_datetime", "customer_id", "terminal_id"], kind="mergesort")
    frame = frame.reset_index(drop=True)
    frame.insert(0, "transaction_id", np.arange(len(frame), dtype=np.int32))
    return frame[
        [
            "transaction_id",
            "tx_datetime",
            "customer_id",
            "terminal_id",
            "amount",
            "tx_time_seconds",
            "tx_time_days",
        ]
    ]


def add_fraud_scenarios(
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
    terminals: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Apply the three handbook fraud scenarios and return a labelled table.

    Scenario 1: amount > 220 (an obvious pattern a baseline must catch).
    Scenario 2: two terminals per day are compromised for the next 28 days.
    Scenario 3: three customers per day are compromised for 14 days; one third
    of their transactions have the amount multiplied by 5.
    """
    tx = transactions.copy()
    tx["is_fraud"] = 0
    tx["fraud_scenario"] = 0

    scenario_1 = tx["amount"] > 220.0
    tx.loc[scenario_1, "is_fraud"] = 1
    tx.loc[scenario_1, "fraud_scenario"] = 1

    max_day = int(tx["tx_time_days"].max())
    terminal_ids = terminals["terminal_id"].to_numpy()
    customer_ids = customers["customer_id"].to_numpy()

    # Scenario 2. Later scenarios overwrite the scenario id when they also fire,
    # matching the handbook's sequential labelling.
    for day in range(max_day):
        compromised = rng.choice(terminal_ids, size=2, replace=False)
        mask = (
            (tx["tx_time_days"] >= day)
            & (tx["tx_time_days"] < day + 28)
            & (tx["terminal_id"].isin(compromised))
        )
        tx.loc[mask, "is_fraud"] = 1
        tx.loc[mask, "fraud_scenario"] = 2

    for day in range(max_day):
        compromised = rng.choice(customer_ids, size=3, replace=False)
        mask = (
            (tx["tx_time_days"] >= day)
            & (tx["tx_time_days"] < day + 14)
            & (tx["customer_id"].isin(compromised))
        )
        idx = tx.index[mask].to_numpy()
        if idx.size == 0:
            continue
        n_fraud = int(idx.size / 3)
        if n_fraud == 0:
            continue
        chosen = rng.choice(idx, size=n_fraud, replace=False)
        tx.loc[chosen, "amount"] = (tx.loc[chosen, "amount"] * 5.0).round(2)
        tx.loc[chosen, "is_fraud"] = 1
        tx.loc[chosen, "fraud_scenario"] = 3

    tx["is_fraud"] = tx["is_fraud"].astype(np.int8)
    tx["fraud_scenario"] = tx["fraud_scenario"].astype(np.int8)
    return tx


def generate_dataset(
    n_customers: int = N_CUSTOMERS,
    n_terminals: int = N_TERMINALS,
    n_days: int = N_DAYS,
    start_date: str = START_DATE,
    radius: float = TERMINAL_RADIUS,
    seed: int = RANDOM_SEED,
) -> SimulatedData:
    rng = np.random.default_rng(seed)
    customers = generate_customer_profiles(n_customers, rng)
    terminals = generate_terminal_profiles(n_terminals, rng)
    available = assign_available_terminals(customers, terminals, radius)
    legit = generate_legit_transactions(customers, available, n_days, start_date, rng)
    labelled = add_fraud_scenarios(legit, customers, terminals, rng)
    return SimulatedData(customers=customers, terminals=terminals, transactions=labelled)
