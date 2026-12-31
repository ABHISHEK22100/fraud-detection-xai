from __future__ import annotations

import pandas as pd
import pytest

from fraud_xai.data.load import connect_transactions
from fraud_xai.data.simulate import generate_dataset
from fraud_xai.features.engineer import compute_batch_features


@pytest.fixture(scope="session")
def tiny_data():
    return generate_dataset(n_customers=60, n_terminals=180, n_days=40, seed=7)


@pytest.fixture(scope="session")
def tiny_features(tiny_data) -> pd.DataFrame:
    con = connect_transactions(tiny_data.transactions)
    return compute_batch_features(con)
