"""Run the SQL feature pipeline against DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from fraud_xai.config import SQL_DIR
from fraud_xai.features.catalog import FEATURE_COLUMNS, ID_COLUMNS

BATCH_SQL_PATH = SQL_DIR / "batch_features.sql"
POINT_SQL_PATH = SQL_DIR / "point_features.sql"


def _read_sql(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def compute_batch_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute features for every transaction currently in `transactions`."""
    frame = con.execute(_read_sql(BATCH_SQL_PATH)).fetchdf()
    frame["tx_datetime"] = pd.to_datetime(frame["tx_datetime"])
    return frame


def compute_point_features(con: duckdb.DuckDBPyConnection, transaction_id: int) -> pd.DataFrame:
    """Compute features for a single transaction already stored in `transactions`."""
    if not isinstance(transaction_id, int):
        raise TypeError("transaction_id must be an int")
    sql = _read_sql(POINT_SQL_PATH).format(transaction_id=int(transaction_id))
    frame = con.execute(sql).fetchdf()
    if frame.empty:
        raise KeyError(f"transaction_id {transaction_id} is not in the scoring store")
    frame["tx_datetime"] = pd.to_datetime(frame["tx_datetime"])
    return frame


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in FEATURE_COLUMNS if col not in frame.columns]
    if missing:
        raise KeyError(f"Feature frame is missing columns: {missing}")
    matrix = frame.loc[:, FEATURE_COLUMNS].astype("float64")
    # Ratios can be undefined when a historical average is exactly zero.
    return matrix.fillna(0.0)


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return feature_matrix(frame), frame["is_fraud"].astype(int)


def assert_expected_columns(frame: pd.DataFrame) -> None:
    expected = set(ID_COLUMNS + FEATURE_COLUMNS)
    missing = expected.difference(frame.columns)
    if missing:
        raise AssertionError(f"Missing columns after feature engineering: {sorted(missing)}")
