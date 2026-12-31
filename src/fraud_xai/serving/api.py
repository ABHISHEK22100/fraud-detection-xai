"""FastAPI scoring service."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraud_xai.config import HISTORY_PATH, METRICS_PATH, MODEL_PATH
from fraud_xai.serving.scorer import OnlineScorer

app = FastAPI(
    title="Fraud detection scoring API",
    description="Scores a card transaction with the same feature SQL used in training.",
    version="1.0.0",
)


class TransactionIn(BaseModel):
    transaction_id: int | None = None
    tx_datetime: str
    customer_id: int
    terminal_id: int
    amount: float = Field(gt=0)
    tx_time_seconds: int = 0
    tx_time_days: int = 0
    is_fraud: int = 0
    fraud_scenario: int = 0
    explain: bool = True


class ScoreOut(BaseModel):
    transaction_id: int
    score: float
    score_raw: float
    threshold: float
    alert: bool
    latency_ms: float
    features: dict[str, float]
    explanation: dict[str, Any] | None = None


@lru_cache(maxsize=1)
def get_scorer() -> OnlineScorer:
    if not MODEL_PATH.exists() or not HISTORY_PATH.exists():
        raise RuntimeError("Model artefacts are missing. Run `make train` first.")
    history = pd.read_parquet(HISTORY_PATH)
    history["tx_datetime"] = pd.to_datetime(history["tx_datetime"])
    return OnlineScorer(history)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "author": "Abhishek Kumar"}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="Metrics artefact is missing")
    import json

    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/score", response_model=ScoreOut)
def score(tx: TransactionIn) -> dict[str, Any]:
    try:
        scorer = get_scorer()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    payload = tx.model_dump()
    explain = bool(payload.pop("explain"))
    if payload.get("transaction_id") is None:
        payload.pop("transaction_id")
    return scorer.score_transaction(payload, explain=explain)
