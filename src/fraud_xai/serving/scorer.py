"""Online scorer that rebuilds features with the same SQL as training."""

from __future__ import annotations

import time
from typing import Any

import joblib
import pandas as pd

from fraud_xai.config import MODEL_PATH
from fraud_xai.data.load import connect_transactions
from fraud_xai.explain.shap_explain import build_explainer, local_explanation
from fraud_xai.features.catalog import FEATURE_COLUMNS
from fraud_xai.features.engineer import compute_point_features, feature_matrix


class OnlineScorer:
    """Stateful scorer. Transactions are appended to DuckDB, then scored.

    The label of the transaction being scored is stored for later delayed
    features, but the point-feature SQL never reads the current label.
    """

    def __init__(self, history: pd.DataFrame, bundle: dict[str, Any] | None = None) -> None:
        self.bundle = bundle if bundle is not None else joblib.load(MODEL_PATH)
        self.model = self.bundle["model"]
        self.calibrator = self.bundle["calibrator"]
        self.threshold = float(self.bundle["threshold"])
        self.con = connect_transactions(history)
        self.explainer = build_explainer(self.model)
        self._next_id = int(history["transaction_id"].max()) + 1 if len(history) else 0

    def _insert(self, tx: dict[str, Any]) -> int:
        transaction_id = int(tx.get("transaction_id", self._next_id))
        self._next_id = max(self._next_id, transaction_id + 1)
        row = pd.DataFrame(
            [
                {
                    "transaction_id": transaction_id,
                    "tx_datetime": pd.Timestamp(tx["tx_datetime"]),
                    "customer_id": int(tx["customer_id"]),
                    "terminal_id": int(tx["terminal_id"]),
                    "amount": float(tx["amount"]),
                    "tx_time_seconds": int(tx.get("tx_time_seconds", 0)),
                    "tx_time_days": int(tx.get("tx_time_days", 0)),
                    "is_fraud": int(tx.get("is_fraud", 0)),
                    "fraud_scenario": int(tx.get("fraud_scenario", 0)),
                }
            ]
        )
        self.con.register("incoming_tx", row)
        self.con.execute("INSERT INTO transactions SELECT * FROM incoming_tx")
        self.con.unregister("incoming_tx")
        return transaction_id

    def score_transaction(self, tx: dict[str, Any], explain: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        transaction_id = self._insert(tx)
        features = compute_point_features(self.con, transaction_id)
        matrix = feature_matrix(features)
        raw = float(self.model.predict_proba(matrix)[:, 1][0])
        score = float(self.calibrator.predict([raw])[0])
        alert = bool(score >= self.threshold)
        explanation = None
        if explain:
            explanation = local_explanation(self.explainer, matrix)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "transaction_id": transaction_id,
            "score": score,
            "score_raw": raw,
            "threshold": self.threshold,
            "alert": alert,
            "latency_ms": latency_ms,
            "features": {name: float(features.iloc[0][name]) for name in FEATURE_COLUMNS},
        }
        if explanation is not None:
            payload["explanation"] = explanation
        return payload


def load_bundle() -> dict[str, Any]:
    return joblib.load(MODEL_PATH)
