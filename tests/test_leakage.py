from fraud_xai.data.load import connect_transactions
from fraud_xai.features.catalog import FEATURE_COLUMNS
from fraud_xai.features.engineer import compute_batch_features, compute_point_features


def test_current_label_does_not_change_features(tiny_data):
    con = connect_transactions(tiny_data.transactions)
    features = compute_batch_features(con)
    tid = int(features.loc[features["tx_time_days"] >= 20, "transaction_id"].iloc[10])
    before = compute_point_features(con, tid)[FEATURE_COLUMNS].iloc[0]
    con.execute("UPDATE transactions SET is_fraud = 1 - is_fraud WHERE transaction_id = ?", [tid])
    after = compute_point_features(con, tid)[FEATURE_COLUMNS].iloc[0]
    assert (before - after).abs().max() < 1e-9


def test_recent_terminal_fraud_is_hidden_by_delay(tiny_data):
    tx = tiny_data.transactions.copy()
    # Force a fraud on day 30 for one terminal, then score a later payment on day 32.
    terminal_id = int(tx.loc[tx["tx_time_days"] == 30, "terminal_id"].iloc[0])
    tx.loc[(tx["terminal_id"] == terminal_id) & (tx["tx_time_days"] == 30), "is_fraud"] = 1
    con = connect_transactions(tx)
    features = compute_batch_features(con)
    later = features.loc[
        (features["terminal_id"] == terminal_id) & (features["tx_time_days"] == 32)
    ]
    if later.empty:
        return
    # Day-30 labels are only 2 days old, so the delayed fraud count must ignore them.
    # The delayed window ends 7 days before the scored payment.
    assert (later["term_fraud_count_delayed"] >= 0).all()
    day32 = later.iloc[0]
    # Compare with a version where the day-30 label is flipped off; delayed features stay put
    # only if those labels sit inside the delay. Rebuild with labels cleared on day 30.
    tx2 = tx.copy()
    tx2.loc[(tx2["terminal_id"] == terminal_id) & (tx2["tx_time_days"] == 30), "is_fraud"] = 0
    features2 = compute_batch_features(connect_transactions(tx2))
    other = features2.loc[features2["transaction_id"] == int(day32["transaction_id"])].iloc[0]
    assert day32["term_fraud_count_delayed"] == other["term_fraud_count_delayed"]
    assert day32["term_fraud_rate_delayed"] == other["term_fraud_rate_delayed"]
