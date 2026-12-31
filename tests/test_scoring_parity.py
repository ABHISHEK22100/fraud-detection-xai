from fraud_xai.data.load import connect_transactions
from fraud_xai.features.catalog import FEATURE_COLUMNS
from fraud_xai.features.engineer import compute_batch_features, compute_point_features


def test_batch_and_point_features_match(tiny_data):
    con = connect_transactions(tiny_data.transactions)
    batch = compute_batch_features(con)
    sample = batch.loc[batch["tx_time_days"] >= 15, "transaction_id"].sample(15, random_state=0)
    for tid in sample:
        point = compute_point_features(con, int(tid)).iloc[0]
        row = batch.loc[batch["transaction_id"] == int(tid)].iloc[0]
        for col in FEATURE_COLUMNS:
            assert abs(float(row[col]) - float(point[col])) < 1e-6, col
