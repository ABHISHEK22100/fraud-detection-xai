"""Command-line pipeline: data, features, train, evaluate, latency."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from fraud_xai.config import (
    ARTIFACTS_DIR,
    FEATURES_PATH,
    HISTORY_PATH,
    LATENCY_PATH,
    METRICS_PATH,
    RAW_DIR,
    VAL_END_DAY,
)
from fraud_xai.data.load import connect_transactions, generate_and_save, load_transactions
from fraud_xai.features.engineer import assert_expected_columns, compute_batch_features
from fraud_xai.models.train import train_and_evaluate
from fraud_xai.serving.scorer import OnlineScorer


def cmd_data() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data = generate_and_save()
    tx = data.transactions
    summary = {
        "n_transactions": int(len(tx)),
        "n_fraud": int(tx["is_fraud"].sum()),
        "fraud_rate": float(tx["is_fraud"].mean()),
        "n_customers": int(tx["customer_id"].nunique()),
        "n_terminals": int(tx["terminal_id"].nunique()),
        "start": str(tx["tx_datetime"].min()),
        "end": str(tx["tx_datetime"].max()),
    }
    (RAW_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def cmd_features() -> pd.DataFrame:
    tx = load_transactions()
    con = connect_transactions(tx)
    features = compute_batch_features(con)
    assert_expected_columns(features)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_PATH, index=False)
    print(f"Wrote {FEATURES_PATH} with {len(features):,} rows")
    return features


def cmd_train() -> dict[str, Any]:
    if FEATURES_PATH.exists():
        features = pd.read_parquet(FEATURES_PATH)
        features["tx_datetime"] = pd.to_datetime(features["tx_datetime"])
    else:
        features = cmd_features()
    metrics = train_and_evaluate(features)
    tx = load_transactions()
    history = tx.loc[tx["tx_time_days"] <= VAL_END_DAY].copy()
    history.to_parquet(HISTORY_PATH, index=False)
    print(json.dumps(metrics["comparison_test"], indent=2, default=str))
    return metrics


def cmd_latency(n: int = 400) -> dict[str, Any]:
    tx = load_transactions()
    history = pd.read_parquet(HISTORY_PATH)
    history["tx_datetime"] = pd.to_datetime(history["tx_datetime"])
    test = tx.loc[tx["tx_time_days"] > VAL_END_DAY].sort_values(["tx_datetime", "transaction_id"])
    sample = test.head(n)
    scorer = OnlineScorer(history)
    latencies = []
    for rec in sample.itertuples(index=False):
        result = scorer.score_transaction(rec._asdict(), explain=False)
        latencies.append(result["latency_ms"])
    arr = np.asarray(latencies, dtype=float)
    report = {
        "n": int(len(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "max_ms": float(arr.max()),
    }
    LATENCY_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Attach latency to metrics for the dashboard overview.
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        metrics["latency"] = report
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def cmd_evaluate() -> None:
    if not METRICS_PATH.exists():
        cmd_train()
    cmd_latency()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    print("Champion:", metrics["champion"])
    print("Test comparison:")
    for row in metrics["comparison_test"]:
        cost = row["cost"]
        print(
            f"  {row['name']}: PR-AUC={row['pr_auc']:.4f} ROC-AUC={row['roc_auc']:.4f} "
            f"recall@1%FPR={row['recall_at_fpr']:.4f} savings={cost['expected_savings']:.2f}"
        )


def cmd_all() -> None:
    t0 = time.time()
    cmd_data()
    cmd_features()
    cmd_train()
    cmd_latency()
    print(f"Pipeline finished in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fraud detection pipeline")
    parser.add_argument(
        "command",
        choices=["data", "features", "train", "evaluate", "latency", "all"],
    )
    args = parser.parse_args()
    if args.command == "data":
        cmd_data()
    elif args.command == "features":
        cmd_features()
    elif args.command == "train":
        cmd_train()
    elif args.command == "evaluate":
        cmd_evaluate()
    elif args.command == "latency":
        cmd_latency()
    else:
        cmd_all()


if __name__ == "__main__":
    main()
