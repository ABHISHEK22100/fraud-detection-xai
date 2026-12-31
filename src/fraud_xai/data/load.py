"""Load simulated transactions into DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from fraud_xai.config import CUSTOMERS_PATH, RAW_DIR, TERMINALS_PATH, TRANSACTIONS_PATH
from fraud_xai.data.simulate import SimulatedData, generate_dataset


def write_raw(data: SimulatedData, raw_dir: Path = RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    data.customers.to_parquet(CUSTOMERS_PATH, index=False)
    data.terminals.to_parquet(TERMINALS_PATH, index=False)
    data.transactions.to_parquet(TRANSACTIONS_PATH, index=False)


def generate_and_save(**kwargs: object) -> SimulatedData:
    data = generate_dataset(**kwargs)  # type: ignore[arg-type]
    write_raw(data)
    return data


def load_transactions(path: Path = TRANSACTIONS_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `make data` first.")
    frame = pd.read_parquet(path)
    frame["tx_datetime"] = pd.to_datetime(frame["tx_datetime"])
    return frame


def connect_transactions(frame: pd.DataFrame | None = None) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with the transactions table registered."""
    con = duckdb.connect(database=":memory:")
    if frame is None:
        frame = load_transactions()
    con.register("transactions_df", frame)
    con.execute(
        """
        CREATE TABLE transactions AS
        SELECT
            CAST(transaction_id AS INTEGER) AS transaction_id,
            CAST(tx_datetime AS TIMESTAMP) AS tx_datetime,
            CAST(customer_id AS INTEGER) AS customer_id,
            CAST(terminal_id AS INTEGER) AS terminal_id,
            CAST(amount AS DOUBLE) AS amount,
            CAST(tx_time_seconds AS INTEGER) AS tx_time_seconds,
            CAST(tx_time_days AS INTEGER) AS tx_time_days,
            CAST(is_fraud AS INTEGER) AS is_fraud,
            CAST(fraud_scenario AS INTEGER) AS fraud_scenario
        FROM transactions_df
        """
    )
    return con
