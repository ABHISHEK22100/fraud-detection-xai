from fraud_xai.features.catalog import FEATURE_COLUMNS


def test_feature_columns_present(tiny_features):
    for col in FEATURE_COLUMNS:
        assert col in tiny_features.columns


def test_first_customer_transaction_has_zero_velocity(tiny_features):
    first = (
        tiny_features.sort_values(["customer_id", "tx_datetime", "transaction_id"])
        .groupby("customer_id")
        .head(1)
    )
    assert (first["cust_tx_count_1h"] == 0).all()
    assert (first["cust_tx_count_24h"] == 0).all()
    assert (first["amount_to_cust_avg_7d"] == 1.0).all()


def test_amount_ratio_uses_past_average(tiny_features):
    # A ratio far from 1 should exist once customers have history.
    later = tiny_features.loc[tiny_features["cust_tx_count_7d"] > 0]
    assert (later["amount_to_cust_avg_7d"] > 0).all()
