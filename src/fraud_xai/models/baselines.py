"""Rules baseline and logistic regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_xai.config import RANDOM_SEED


def rules_scores(features: pd.DataFrame) -> np.ndarray:
    """Transparent score in [0, 1] from four business rules.

    The weights are fixed in advance. They are not fit on the labels, so the
    rules baseline cannot leak the test period.
    """
    amount = features["amount"].to_numpy()
    ratio = features["amount_to_cust_avg_30d"].to_numpy()
    terminal_risk = features["term_fraud_rate_delayed"].to_numpy()
    velocity = features["cust_tx_count_1h"].to_numpy()
    score = (
        0.45 * (amount > 220.0)
        + 0.25 * (ratio >= 3.0)
        + 0.20 * (terminal_risk >= 0.05)
        + 0.10 * (velocity >= 2.0)
    )
    return score.astype(float)


def fit_logistic(x_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=400,
                    solver="lbfgs",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model
