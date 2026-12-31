"""SHAP explanations for the LightGBM fraud model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from fraud_xai.explain.reasons import reason_codes
from fraud_xai.features.catalog import FEATURE_COLUMNS


def build_explainer(model: Any) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def shap_matrix(explainer: shap.TreeExplainer, features: pd.DataFrame) -> np.ndarray:
    values = explainer.shap_values(features)
    # Binary LightGBM can return a list [class0, class1] or a single array.
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values


def global_importance(
    shap_values: np.ndarray, feature_names: list[str] | None = None
) -> list[dict[str, float | str]]:
    names = feature_names or FEATURE_COLUMNS
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-mean_abs)
    return [{"feature": names[int(i)], "mean_abs_shap": float(mean_abs[int(i)])} for i in order]


def local_explanation(
    explainer: shap.TreeExplainer,
    row_features: pd.DataFrame,
    top_k: int = 4,
) -> dict[str, Any]:
    values = shap_matrix(explainer, row_features)[0]
    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = float(np.asarray(base).reshape(-1)[-1])
    row = row_features.iloc[0]
    reasons = reason_codes(row, values, list(row_features.columns), top_k=top_k)
    contributions = [
        {"feature": name, "shap": float(val), "value": float(row[name])}
        for name, val in zip(row_features.columns, values, strict=True)
    ]
    contributions.sort(key=lambda item: abs(item["shap"]), reverse=True)
    return {
        "base_value": float(base),
        "contributions": contributions,
        "reasons": reasons,
    }
