"""Train baselines and a calibrated LightGBM model, then write artefacts."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_curve

from fraud_xai.config import (
    ANALYST_REVIEW_COST,
    ARTIFACTS_DIR,
    DRIFT_PATH,
    FEATURE_CATALOG_PATH,
    FEATURES_PATH,
    LGBM_PARAMS,
    METRICS_PATH,
    MODEL_PATH,
    PR_CURVE_PATH,
    RANDOM_SEED,
    SCORED_TEST_PATH,
    SHAP_GLOBAL_PATH,
    SHAP_LOCAL_PATH,
    THRESHOLD_GRID_PATH,
    TRAIN_END_DAY,
    VAL_END_DAY,
)
from fraud_xai.explain.reasons import reason_codes
from fraud_xai.explain.shap_explain import build_explainer, global_importance, shap_matrix
from fraud_xai.features.catalog import FEATURE_CATALOG, FEATURE_COLUMNS
from fraud_xai.features.engineer import feature_matrix
from fraud_xai.models.baselines import fit_logistic, rules_scores
from fraud_xai.models.metrics import (
    choose_threshold,
    confusion_at_threshold,
    expected_savings,
    ranking_metrics,
)
from fraud_xai.models.split import time_split
from fraud_xai.monitoring.drift import drift_report


def _json_dump(path: Any, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def _calibrate(raw_val: np.ndarray, y_val: np.ndarray) -> IsotonicRegression:
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(raw_val, y_val)
    return calibrator


def _evaluate_model(
    name: str,
    y_test: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    metrics = ranking_metrics(y_test, scores)
    metrics["name"] = name
    metrics["operating_threshold"] = float(threshold)
    metrics["confusion"] = confusion_at_threshold(y_test, scores, threshold)
    metrics["cost"] = expected_savings(y_test, scores, amounts, threshold, ANALYST_REVIEW_COST)
    return metrics


def train_and_evaluate(features: pd.DataFrame) -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test = time_split(features)

    x_train, y_train = feature_matrix(train), train["is_fraud"].to_numpy()
    x_val, y_val = feature_matrix(val), val["is_fraud"].to_numpy()
    x_test, y_test = feature_matrix(test), test["is_fraud"].to_numpy()
    amt_val = val["amount"].to_numpy()
    amt_test = test["amount"].to_numpy()

    # --- Rules ---
    rules_val = rules_scores(x_val)
    rules_test = rules_scores(x_test)
    rules_threshold, _ = choose_threshold(y_val, rules_val, amt_val)

    # --- Logistic regression ---
    logistic = fit_logistic(x_train, y_train)
    logit_val_raw = logistic.predict_proba(x_val)[:, 1]
    logit_cal = _calibrate(logit_val_raw, y_val)
    logit_val = logit_cal.predict(logit_val_raw)
    logit_test = logit_cal.predict(logistic.predict_proba(x_test)[:, 1])
    logit_threshold, _ = choose_threshold(y_val, logit_val, amt_val)

    # --- LightGBM ---
    n_pos = max(int(y_train.sum()), 1)
    n_neg = int((y_train == 0).sum())
    params = dict(LGBM_PARAMS)
    params["scale_pos_weight"] = n_neg / n_pos
    gbm = LGBMClassifier(**params)
    gbm.fit(
        x_train,
        y_train,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="auc",
        callbacks=[
            early_stopping(40, first_metric_only=True, verbose=False),
            log_evaluation(period=0),
        ],
    )
    gbm_val_raw = gbm.predict_proba(x_val)[:, 1]
    gbm_cal = _calibrate(gbm_val_raw, y_val)
    gbm_val = gbm_cal.predict(gbm_val_raw)
    gbm_test_raw = gbm.predict_proba(x_test)[:, 1]
    gbm_test = gbm_cal.predict(gbm_test_raw)
    gbm_threshold, threshold_table = choose_threshold(y_val, gbm_val, amt_val)

    comparison = [
        _evaluate_model("rules", y_test, rules_test, amt_test, rules_threshold),
        _evaluate_model("logistic_regression", y_test, logit_test, amt_test, logit_threshold),
        _evaluate_model("lightgbm_calibrated", y_test, gbm_test, amt_test, gbm_threshold),
    ]

    # PR curve on the test set for the dashboard.
    precision, recall, pr_thresholds = precision_recall_curve(y_test, gbm_test)
    pr_curve = {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "thresholds": pr_thresholds.tolist(),
    }

    # SHAP on a test sample for global importance, and on flagged test rows for the dashboard.
    explainer = build_explainer(gbm)
    sample_n = min(2_000, len(x_test))
    sample_idx = np.random.default_rng(RANDOM_SEED).choice(
        len(x_test), size=sample_n, replace=False
    )
    shap_sample = shap_matrix(explainer, x_test.iloc[sample_idx])
    global_rows = global_importance(shap_sample, FEATURE_COLUMNS)

    flagged_mask = gbm_test >= gbm_threshold
    flagged_idx = np.flatnonzero(flagged_mask)
    # Cap local SHAP so the artefact stays small; the dashboard can still explain any
    # flagged row on demand from the saved booster.
    local_cap = min(len(flagged_idx), 1_500)
    local_idx = flagged_idx[:local_cap]
    shap_local = (
        shap_matrix(explainer, x_test.iloc[local_idx])
        if local_cap
        else np.zeros((0, len(FEATURE_COLUMNS)))
    )

    scored = test[
        [
            "transaction_id",
            "tx_datetime",
            "customer_id",
            "terminal_id",
            "tx_time_days",
            "amount",
            "is_fraud",
            "fraud_scenario",
        ]
    ].copy()
    scored["score_rules"] = rules_test
    scored["score_logistic"] = logit_test
    scored["score_raw"] = gbm_test_raw
    scored["score"] = gbm_test
    scored["alert"] = (gbm_test >= gbm_threshold).astype(int)
    for col in FEATURE_COLUMNS:
        scored[col] = x_test[col].to_numpy()

    local_rows = []
    for i, row_i in enumerate(local_idx):
        row = x_test.iloc[row_i]
        reasons = reason_codes(row, shap_local[i], FEATURE_COLUMNS, top_k=4)
        local_rows.append(
            {
                "transaction_id": int(test.iloc[row_i]["transaction_id"]),
                "base_value": float(np.asarray(explainer.expected_value).reshape(-1)[-1]),
                "reasons_json": json.dumps(reasons),
                **{
                    f"shap_{name}": float(shap_local[i, j])
                    for j, name in enumerate(FEATURE_COLUMNS)
                },
            }
        )
    shap_local_df = pd.DataFrame(local_rows)

    drift_cols = [
        "amount",
        "cust_tx_count_24h",
        "amount_to_cust_avg_30d",
        "term_fraud_rate_delayed",
        "hour",
    ]
    drift = drift_report(
        train,
        test,
        drift_cols,
        reference_scores=gbm_cal.predict(gbm.predict_proba(x_train)[:, 1]),
        current_scores=gbm_test,
    )
    drift["reference_period"] = f"train days 0-{TRAIN_END_DAY}"
    drift["current_period"] = f"test days {VAL_END_DAY + 1}+"

    bundle = {
        "model": gbm,
        "calibrator": gbm_cal,
        "logistic": logistic,
        "logistic_calibrator": logit_cal,
        "threshold": gbm_threshold,
        "feature_columns": FEATURE_COLUMNS,
        "review_cost": ANALYST_REVIEW_COST,
    }
    joblib.dump(bundle, MODEL_PATH)

    features.to_parquet(FEATURES_PATH, index=False)
    scored.to_parquet(SCORED_TEST_PATH, index=False)
    shap_local_df.to_parquet(SHAP_LOCAL_PATH, index=False)

    metrics = {
        "author": "Abhishek Kumar",
        "split": {
            "train_days": f"0-{TRAIN_END_DAY}",
            "validation_days": f"{TRAIN_END_DAY + 1}-{VAL_END_DAY}",
            "test_days": f"{VAL_END_DAY + 1}-{int(features['tx_time_days'].max())}",
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "n_test": int(len(test)),
            "fraud_rate_train": float(train["is_fraud"].mean()),
            "fraud_rate_val": float(val["is_fraud"].mean()),
            "fraud_rate_test": float(test["is_fraud"].mean()),
        },
        "cost_matrix": {
            "missed_fraud": "transaction amount",
            "analyst_review_cost": ANALYST_REVIEW_COST,
            "threshold_selected_on": "validation expected savings",
        },
        "comparison_test": comparison,
        "champion": "lightgbm_calibrated",
        "champion_threshold": gbm_threshold,
        "n_alerts_test": int(scored["alert"].sum()),
        "alert_precision_test": float(scored.loc[scored["alert"] == 1, "is_fraud"].mean())
        if scored["alert"].any()
        else 0.0,
        "fraud_caught_test": int(((scored["alert"] == 1) & (scored["is_fraud"] == 1)).sum()),
        "n_fraud_test": int(scored["is_fraud"].sum()),
        "best_iteration": int(
            getattr(gbm, "best_iteration_", params["n_estimators"]) or params["n_estimators"]
        ),
        "scale_pos_weight": params["scale_pos_weight"],
    }

    _json_dump(METRICS_PATH, metrics)
    _json_dump(SHAP_GLOBAL_PATH, {"sample_size": int(sample_n), "importance": global_rows})
    _json_dump(DRIFT_PATH, drift)
    _json_dump(FEATURE_CATALOG_PATH, FEATURE_CATALOG)
    _json_dump(PR_CURVE_PATH, pr_curve)
    _json_dump(
        THRESHOLD_GRID_PATH,
        {
            "validation": threshold_table.to_dict(orient="records"),
            "review_cost": ANALYST_REVIEW_COST,
        },
    )
    return metrics
