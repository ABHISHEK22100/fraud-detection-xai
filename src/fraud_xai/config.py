"""Project-wide constants.

Values that affect metrics (split days, cost matrix, delay) live here so the
README, model card, training code, and dashboard all quote the same numbers.
"""

from __future__ import annotations

from pathlib import Path

# Reproducibility
RANDOM_SEED = 42

# Simulator scale. 2,500 customers x ~90 days is large enough for velocity
# features and a time-based split, and small enough to train on a laptop.
N_CUSTOMERS = 2_500
N_TERMINALS = 5_000
N_DAYS = 90
START_DATE = "2018-04-01"
TERMINAL_RADIUS = 5.0

# Fraud labels are treated as unknown for this many days, matching a typical
# chargeback / investigation delay. Terminal-risk features only look at labels
# older than this delay.
LABEL_DELAY_DAYS = 7
TERMINAL_RISK_LOOKBACK_DAYS = 28

# Time-based split on TX_TIME_DAYS (0-indexed). Train on the past, test on the
# future. Never a random split: fraud is autocorrelated in time.
TRAIN_END_DAY = 59  # days 0..59 inclusive
VAL_END_DAY = 74  # days 60..74 validation, 75..89 test

# Cost matrix used to pick the operating threshold on the validation set.
# A missed fraud costs the transaction amount (money leaves the account).
# Reviewing an alert costs a fixed analyst fee, whether the alert is fraud or not.
ANALYST_REVIEW_COST = 5.0

# Evaluation operating points
FIXED_FPR = 0.01
PRECISION_AT_K = (50, 100, 500)

# LightGBM
LGBM_PARAMS = {
    "objective": "binary",
    # AUC is the early-stopping metric. Binary log-loss is a poor watch metric
    # here because scale_pos_weight deliberately distorts the raw probabilities;
    # calibration is applied afterwards on the validation set.
    "metric": "auc",
    "n_estimators": 250,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": 4,
    "verbosity": -1,
}

# Paths (repo root is two levels above this file: src/fraud_xai/config.py)
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SQL_DIR = PACKAGE_DIR / "features" / "sql"

TRANSACTIONS_PATH = RAW_DIR / "transactions.parquet"
CUSTOMERS_PATH = RAW_DIR / "customers.parquet"
TERMINALS_PATH = RAW_DIR / "terminals.parquet"
FEATURES_PATH = ARTIFACTS_DIR / "features.parquet"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
SCORED_TEST_PATH = ARTIFACTS_DIR / "scored_test.parquet"
SHAP_GLOBAL_PATH = ARTIFACTS_DIR / "shap_global.json"
SHAP_LOCAL_PATH = ARTIFACTS_DIR / "shap_local.parquet"
DRIFT_PATH = ARTIFACTS_DIR / "drift.json"
LATENCY_PATH = ARTIFACTS_DIR / "latency.json"
HISTORY_PATH = ARTIFACTS_DIR / "serving_history.parquet"
FEATURE_CATALOG_PATH = ARTIFACTS_DIR / "feature_catalog.json"
PR_CURVE_PATH = ARTIFACTS_DIR / "pr_curve.json"
THRESHOLD_GRID_PATH = ARTIFACTS_DIR / "threshold_grid.json"
