"""Time-based train / validation / test split."""

from __future__ import annotations

import pandas as pd

from fraud_xai.config import TRAIN_END_DAY, VAL_END_DAY


def time_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split on transaction day. Train is strictly earlier than validation and test."""
    if "tx_time_days" not in frame.columns:
        raise KeyError("tx_time_days is required for a time-based split")
    train = frame.loc[frame["tx_time_days"] <= TRAIN_END_DAY].copy()
    val = frame.loc[
        (frame["tx_time_days"] > TRAIN_END_DAY) & (frame["tx_time_days"] <= VAL_END_DAY)
    ].copy()
    test = frame.loc[frame["tx_time_days"] > VAL_END_DAY].copy()
    if train.empty or val.empty or test.empty:
        raise ValueError("Time split produced an empty partition")
    if train["tx_time_days"].max() >= val["tx_time_days"].min():
        raise AssertionError("Train days overlap validation days")
    if val["tx_time_days"].max() >= test["tx_time_days"].min():
        raise AssertionError("Validation days overlap test days")
    return train, val, test
