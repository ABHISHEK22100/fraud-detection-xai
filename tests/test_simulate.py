from fraud_xai.data.simulate import generate_dataset


def test_simulator_is_deterministic():
    a = generate_dataset(n_customers=40, n_terminals=80, n_days=12, seed=1)
    b = generate_dataset(n_customers=40, n_terminals=80, n_days=12, seed=1)
    assert a.transactions.equals(b.transactions)


def test_simulator_has_interpretable_columns_and_fraud():
    data = generate_dataset(n_customers=80, n_terminals=200, n_days=35, seed=3)
    tx = data.transactions
    for col in [
        "transaction_id",
        "tx_datetime",
        "customer_id",
        "terminal_id",
        "amount",
        "is_fraud",
    ]:
        assert col in tx.columns
    assert tx["is_fraud"].sum() > 0
    assert 0.0 < tx["is_fraud"].mean() < 0.5
    assert tx["transaction_id"].is_unique
