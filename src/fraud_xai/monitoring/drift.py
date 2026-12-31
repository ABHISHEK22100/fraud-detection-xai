"""Population Stability Index between two periods."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Conventional PSI bands used by credit-risk teams.
PSI_STABLE = 0.10
PSI_SHIFT = 0.25


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Quantile bins are fit on the expected sample."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if expected.size == 0 or actual.size == 0:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / exp_counts.sum(), 1e-6, None)
    act_pct = np.clip(act_counts / act_counts.sum(), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def psi_label(value: float) -> str:
    if value < PSI_STABLE:
        return "stable"
    if value < PSI_SHIFT:
        return "moderate shift"
    return "significant shift"


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    reference_scores: np.ndarray | None = None,
    current_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    rows = []
    for col in columns:
        value = psi(reference[col].to_numpy(), current[col].to_numpy())
        rows.append({"feature": col, "psi": value, "status": psi_label(value)})
    score_psi = None
    if reference_scores is not None and current_scores is not None:
        score_psi = psi(reference_scores, current_scores)
        rows.append({"feature": "model_score", "psi": score_psi, "status": psi_label(score_psi)})
    table = pd.DataFrame(rows).sort_values("psi", ascending=False)
    worst = table.iloc[0]
    summary = (
        f"Largest PSI is {worst['psi']:.3f} on {worst['feature']} ({worst['status']}). "
        f"{int((table['psi'] >= PSI_STABLE).sum())} of {len(table)} series exceed the 0.10 watch line."
    )
    return {
        "summary": summary,
        "score_psi": score_psi,
        "rows": table.to_dict(orient="records"),
    }
