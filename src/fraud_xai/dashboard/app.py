"""Minimalist Streamlit dashboard for the fraud model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fraud_xai.config import (
    DRIFT_PATH,
    HISTORY_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PR_CURVE_PATH,
    SCORED_TEST_PATH,
    SHAP_GLOBAL_PATH,
    SHAP_LOCAL_PATH,
)
from fraud_xai.dashboard.format import (
    feature_label,
    fmt_amount,
    fmt_int,
    fmt_ms,
    fmt_pct,
    fmt_score,
)
from fraud_xai.dashboard.theme import ACCENT, FRAUD, apply_theme, kpi_card
from fraud_xai.explain.shap_explain import build_explainer, local_explanation
from fraud_xai.features.catalog import FEATURE_COLUMNS
from fraud_xai.models.metrics import confusion_at_threshold, expected_savings
from fraud_xai.serving.scorer import OnlineScorer

st.set_page_config(
    page_title="Fraud desk",
    page_icon="◻",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _missing_artefacts() -> list[str]:
    required = [METRICS_PATH, SCORED_TEST_PATH, MODEL_PATH, SHAP_GLOBAL_PATH, DRIFT_PATH]
    return [str(path.name) for path in required if not path.exists()]


@st.cache_resource(show_spinner=False)
def load_bundle() -> dict:
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_scored() -> pd.DataFrame:
    frame = pd.read_parquet(SCORED_TEST_PATH)
    frame["tx_datetime"] = pd.to_datetime(frame["tx_datetime"])
    return frame


@st.cache_data(show_spinner=False)
def load_shap_local() -> pd.DataFrame:
    if not SHAP_LOCAL_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(SHAP_LOCAL_PATH)


@st.cache_data(show_spinner=False)
def load_history() -> pd.DataFrame:
    frame = pd.read_parquet(HISTORY_PATH)
    frame["tx_datetime"] = pd.to_datetime(frame["tx_datetime"])
    return frame


@st.cache_data(show_spinner=False)
def load_test_transactions() -> pd.DataFrame:
    scored = load_scored()
    cols = [
        "transaction_id",
        "tx_datetime",
        "customer_id",
        "terminal_id",
        "amount",
        "tx_time_days",
        "is_fraud",
        "fraud_scenario",
    ]
    # tx_time_seconds is reconstructed from the timestamp for the live insert.
    out = scored[cols].sort_values(["tx_datetime", "transaction_id"]).reset_index(drop=True)
    start = out["tx_datetime"].min().normalize() - pd.to_timedelta(
        out["tx_time_days"].min(), unit="D"
    )
    out["tx_time_seconds"] = ((out["tx_datetime"] - start).dt.total_seconds()).astype(int)
    return out


def page_overview(metrics: dict, scored: pd.DataFrame) -> None:
    st.markdown("## Overview")
    st.markdown(
        '<p class="subtle">Held-out test period. Every figure on this page comes from the last pipeline run.</p>',
        unsafe_allow_html=True,
    )
    champion = next(row for row in metrics["comparison_test"] if row["name"] == metrics["champion"])
    cost = champion["cost"]
    latency = metrics.get("latency", {})
    cards = [
        ("Transactions", fmt_int(len(scored)), "Test-period payments"),
        ("Fraud rate", fmt_pct(float(scored["is_fraud"].mean()), 2), "Share of labelled fraud"),
        (
            "Fraud caught",
            f"{fmt_int(metrics['fraud_caught_test'])} / {fmt_int(metrics['n_fraud_test'])}",
            "Caught at the cost threshold",
        ),
        ("Money saved", fmt_amount(cost["expected_savings"]), "Fraud caught minus review fees"),
        (
            "Alert precision",
            fmt_pct(metrics["alert_precision_test"]),
            "Share of alerts that are fraud",
        ),
    ]
    kpi_html = "".join(kpi_card(label, value, hint) for label, value, hint in cards)
    st.markdown(f'<div class="kpi-grid">{kpi_html}</div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns((1.35, 1))
    with left:
        daily = (
            scored.assign(day=scored["tx_datetime"].dt.date)
            .groupby("day", as_index=False)
            .agg(
                transactions=("transaction_id", "count"),
                frauds=("is_fraud", "sum"),
                alerts=("alert", "sum"),
            )
        )
        fig = go.Figure()
        fig.add_bar(
            x=daily["day"],
            y=daily["transactions"],
            name="Transactions",
            marker_color=ACCENT,
            opacity=0.88,
        )
        fig.add_scatter(
            x=daily["day"],
            y=daily["frauds"],
            name="Frauds",
            mode="lines+markers",
            line=dict(color=FRAUD, width=2),
            marker=dict(size=6, color=FRAUD),
            yaxis="y2",
        )
        fig.update_layout(
            yaxis=dict(title="Transactions", rangemode="tozero"),
            yaxis2=dict(
                overlaying="y",
                side="right",
                title="Frauds",
                showgrid=False,
                rangemode="tozero",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=56, r=56, t=36, b=48),
            height=360,
        )
        st.markdown("### Test-period volume and fraud")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("### Operating point")
        st.write(
            f"Threshold **{fmt_score(metrics['champion_threshold'])}** was chosen on validation "
            f"to maximise expected savings. Analyst review costs "
            f"**{fmt_amount(metrics['cost_matrix']['analyst_review_cost'])}** per alert. "
            f"A missed fraud costs the transaction amount."
        )
        st.metric(
            "PR-AUC",
            f"{champion['pr_auc']:.3f}",
            help="Area under the precision-recall curve on the test set.",
        )
        st.metric(
            "ROC-AUC",
            f"{champion['roc_auc']:.3f}",
            help="Area under the ROC curve on the test set.",
        )
        if latency:
            st.metric(
                "Live score latency, p95",
                fmt_ms(latency["p95_ms"]),
                help="Measured by replaying held-out transactions through the online feature SQL and model.",
            )


def page_live() -> None:
    st.markdown("## Live monitor")
    st.markdown(
        '<p class="subtle">Held-out transactions are replayed in time order and scored with the same SQL used in training.</p>',
        unsafe_allow_html=True,
    )
    if "live_running" not in st.session_state:
        st.session_state.live_running = False
        st.session_state.live_cursor = 0
        st.session_state.live_rows = []
        st.session_state.live_scorer = None

    c1, c2, c3 = st.columns((1, 1, 4))
    if c1.button("Start", width="stretch", disabled=st.session_state.live_running):
        st.session_state.live_running = True
        if st.session_state.live_scorer is None:
            with st.spinner("Loading the scoring store"):
                st.session_state.live_scorer = OnlineScorer(load_history(), load_bundle())
        st.rerun()
    if c2.button("Pause", width="stretch", disabled=not st.session_state.live_running):
        st.session_state.live_running = False
        st.rerun()

    stream = load_test_transactions()
    if st.session_state.live_running:
        batch = 8
        end = min(st.session_state.live_cursor + batch, len(stream))
        scorer: OnlineScorer = st.session_state.live_scorer
        for i in range(st.session_state.live_cursor, end):
            rec = stream.iloc[i].to_dict()
            result = scorer.score_transaction(rec, explain=False)
            st.session_state.live_rows.append(
                {
                    "time": rec["tx_datetime"],
                    "transaction_id": int(rec["transaction_id"]),
                    "customer_id": int(rec["customer_id"]),
                    "terminal_id": int(rec["terminal_id"]),
                    "amount": float(rec["amount"]),
                    "score": result["score"],
                    "alert": result["alert"],
                    "latency_ms": result["latency_ms"],
                    "label": int(rec["is_fraud"]),
                }
            )
        st.session_state.live_cursor = end
        if end >= len(stream):
            st.session_state.live_running = False

    rows = st.session_state.live_rows
    if not rows:
        st.info("Press Start to replay the test stream. Flagged payments are marked in muted red.")
        return

    view = pd.DataFrame(rows).tail(40).iloc[::-1]
    k1, k2, k3 = st.columns(3)
    k1.metric("Scored", fmt_int(len(rows)))
    k2.metric("Alerts", fmt_int(sum(r["alert"] for r in rows)))
    k3.metric("Median latency", fmt_ms(float(np.median([r["latency_ms"] for r in rows]))))
    st.caption(f"Stream position: {fmt_int(len(rows))} / {fmt_int(len(stream))}")

    def _highlight(row: pd.Series) -> list[str]:
        color = "background-color: #F3E4E2" if row["Alert"] == "Yes" else ""
        return [color] * len(row)

    show = view.rename(
        columns={
            "time": "Time",
            "transaction_id": "Transaction",
            "customer_id": "Customer",
            "terminal_id": "Terminal",
            "amount": "Amount",
            "score": "Score",
            "alert": "Alert",
            "latency_ms": "Latency (ms)",
            "label": "Label",
        }
    ).copy()
    show["Amount"] = show["Amount"].map(fmt_amount)
    show["Score"] = show["Score"].map(fmt_score)
    show["Latency (ms)"] = show["Latency (ms)"].map(lambda v: f"{v:.1f}")
    show["Alert"] = show["Alert"].map(lambda flagged: "Yes" if flagged else "No")
    show["Label"] = show["Label"].map(lambda value: "Fraud" if int(value) == 1 else "Genuine")
    st.dataframe(
        show.style.apply(_highlight, axis=1),
        width="stretch",
        hide_index=True,
        height=480,
    )
    if st.session_state.live_running:
        st.rerun()


def _explanation_for(transaction_id: int, scored: pd.DataFrame, shap_local: pd.DataFrame) -> dict:
    cached = shap_local.loc[shap_local["transaction_id"] == transaction_id]
    row = scored.loc[scored["transaction_id"] == transaction_id].iloc[0]
    features = row[FEATURE_COLUMNS].astype(float)
    if not cached.empty:
        shap_values = np.array(
            [cached.iloc[0][f"shap_{name}"] for name in FEATURE_COLUMNS], dtype=float
        )
        reasons = json.loads(cached.iloc[0]["reasons_json"])
        contributions = [
            {"feature": name, "shap": float(shap_values[i]), "value": float(features[name])}
            for i, name in enumerate(FEATURE_COLUMNS)
        ]
        contributions.sort(key=lambda item: abs(item["shap"]), reverse=True)
        return {
            "base_value": float(cached.iloc[0]["base_value"]),
            "contributions": contributions,
            "reasons": reasons,
        }
    bundle = load_bundle()
    explainer = build_explainer(bundle["model"])
    matrix = pd.DataFrame([features])
    return local_explanation(explainer, matrix)


def page_investigate(scored: pd.DataFrame) -> None:
    st.markdown("## Investigate")
    st.markdown(
        '<p class="subtle">Pick a payment to see the calibrated risk score, a SHAP waterfall, and reason codes.</p>',
        unsafe_allow_html=True,
    )
    alerts = scored.loc[scored["alert"] == 1].sort_values("score", ascending=False)
    mode = st.radio("Show", ["Flagged alerts", "Any test transaction"], horizontal=True)
    pool = alerts if mode == "Flagged alerts" else scored.sort_values("score", ascending=False)
    if pool.empty:
        st.info("No transactions match this filter.")
        return
    labels = [
        f"#{int(r.transaction_id)}  ·  {fmt_amount(r.amount)}  ·  score {fmt_score(r.score)}"
        for r in pool.head(400).itertuples()
    ]
    choice = st.selectbox("Transaction", labels)
    transaction_id = int(choice.split()[0][1:])
    row = scored.loc[scored["transaction_id"] == transaction_id].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Risk score",
        fmt_score(float(row["score"])),
        help="Isotonic-calibrated probability of fraud.",
    )
    m2.metric("Amount", fmt_amount(float(row["amount"])))
    m3.metric("Customer", fmt_int(row["customer_id"]))
    m4.metric("Terminal", fmt_int(row["terminal_id"]))

    with st.spinner("Building the explanation"):
        explanation = _explanation_for(transaction_id, scored, load_shap_local())

    left, right = st.columns((1.2, 1))
    with left:
        ranked = explanation["contributions"]
        top = ranked[:6]
        other = float(sum(item["shap"] for item in ranked[6:]))
        steps: list[tuple[str, float]] = [("Base rate", float(explanation["base_value"]))]
        steps.extend(
            (feature_label(item["feature"]), float(item["shap"])) for item in reversed(top)
        )
        if abs(other) > 1e-6:
            steps.append(("Other features", other))
        # Draw the waterfall ourselves. Plotly's horizontal waterfall drops the
        # running total, which makes the bars look disconnected.
        labels: list[str] = []
        bases: list[float] = []
        widths: list[float] = []
        colors: list[str] = []
        running = 0.0
        for i, (label, value) in enumerate(steps):
            labels.append(label)
            if i == 0:
                bases.append(0.0 if value >= 0 else value)
                widths.append(abs(value))
                colors.append("#3D5A80")
                running = value
            else:
                bases.append(running if value >= 0 else running + value)
                widths.append(abs(value))
                colors.append(FRAUD if value >= 0 else ACCENT)
                running += value
        labels.append("Model output")
        bases.append(0.0 if running >= 0 else running)
        widths.append(abs(running))
        colors.append("#3D5A80")
        fig = go.Figure(
            go.Bar(
                orientation="h",
                y=labels,
                x=widths,
                base=bases,
                marker_color=colors,
                hovertemplate="%{y}<extra></extra>",
            )
        )
        fig.update_layout(
            height=440,
            showlegend=False,
            margin=dict(l=220, r=24, t=16, b=40),
            xaxis_title="Contribution to the raw score",
            yaxis=dict(autorange="reversed"),
        )
        st.markdown("### SHAP waterfall")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Waterfall is on the raw LightGBM margin. The risk score above is the calibrated probability."
        )
    with right:
        st.markdown("### Reason codes")
        for reason in explanation["reasons"]:
            st.markdown(
                f'<div class="reason fraud">{reason["sentence"]}</div>', unsafe_allow_html=True
            )
        if int(row["is_fraud"]) == 1:
            st.caption(
                "This held-out payment is labelled fraud in the simulator. The label is hidden from the score."
            )
        else:
            st.caption(
                "This held-out payment is labelled genuine in the simulator. The label is hidden from the score."
            )


def page_performance(metrics: dict, scored: pd.DataFrame) -> None:
    st.markdown("## Model performance")
    st.markdown(
        '<p class="subtle">Test-set ranking quality, and a live view of the cost trade-off as the threshold moves.</p>',
        unsafe_allow_html=True,
    )
    table = pd.DataFrame(
        [
            {
                "Model": row["name"].replace("_", " "),
                "PR-AUC": row["pr_auc"],
                "ROC-AUC": row["roc_auc"],
                "Recall at 1% FPR": row["recall_at_fpr"],
                "Precision at 100": row["precision_at_100"],
                "Expected savings": row["cost"]["expected_savings"],
            }
            for row in metrics["comparison_test"]
        ]
    )
    st.dataframe(
        table.style.format(
            {
                "PR-AUC": "{:.3f}",
                "ROC-AUC": "{:.3f}",
                "Recall at 1% FPR": "{:.3f}",
                "Precision at 100": "{:.3f}",
                "Expected savings": "{:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    pr = load_json(str(PR_CURVE_PATH))
    fig = go.Figure()
    fig.add_scatter(
        x=pr["recall"],
        y=pr["precision"],
        mode="lines",
        name="LightGBM",
        line=dict(color=ACCENT, width=2.4),
    )
    fig.update_layout(
        xaxis_title="Recall", yaxis_title="Precision", height=320, margin=dict(t=16, b=48)
    )
    st.markdown("### Precision-recall curve")
    st.plotly_chart(fig, width="stretch")

    threshold = st.slider(
        "Decision threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(metrics["champion_threshold"]),
        step=0.01,
        help="Alerts fire when the calibrated score is at least this value.",
    )
    y_true = scored["is_fraud"].to_numpy()
    scores = scored["score"].to_numpy()
    amounts = scored["amount"].to_numpy()
    cost = expected_savings(
        y_true, scores, amounts, threshold, metrics["cost_matrix"]["analyst_review_cost"]
    )
    cm = confusion_at_threshold(y_true, scores, threshold)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alerts", fmt_int(cost["n_alerts"]))
    c2.metric("Precision", fmt_pct(cost["precision"]))
    c3.metric("Recall", fmt_pct(cost["recall"]))
    c4.metric("Expected savings", fmt_amount(cost["expected_savings"]))

    # Colour encodes the outcome, not the count, so the large true-negative cell
    # does not wash out the fraud cells.
    heat = go.Figure(
        data=go.Heatmap(
            z=[[1, 3], [0, 2]],
            x=["Predicted genuine", "Predicted fraud"],
            y=["Actual fraud", "Actual genuine"],
            colorscale=[
                [0.00, "#D7E6E3"],
                [0.33, "#F3E4E2"],
                [0.66, "#E7D3C8"],
                [1.00, "#A85A5A"],
            ],
            text=[
                [fmt_int(cm["fn"]), fmt_int(cm["tp"])],
                [fmt_int(cm["tn"]), fmt_int(cm["fp"])],
            ],
            texttemplate="%{text}",
            textfont=dict(size=18, color="#1C1B19"),
            showscale=False,
            hoverongaps=False,
        )
    )
    heat.update_layout(
        height=320,
        margin=dict(l=130, r=24, t=16, b=48),
        yaxis=dict(autorange="reversed"),
    )
    st.markdown("### Confusion matrix")
    st.plotly_chart(heat, width="stretch")


def page_drift() -> None:
    st.markdown("## Drift")
    st.markdown(
        '<p class="subtle">Population Stability Index between the training period and the held-out test period.</p>',
        unsafe_allow_html=True,
    )
    drift = load_json(str(DRIFT_PATH))
    st.write(drift["summary"])
    table = pd.DataFrame(drift["rows"])
    plot = table.sort_values("psi").copy()
    plot["label"] = plot["feature"].map(feature_label)
    fig = px.bar(
        plot,
        x="psi",
        y="label",
        orientation="h",
        color="status",
        text=plot["psi"].map(lambda v: f"{v:.3f}"),
        color_discrete_map={
            "stable": ACCENT,
            "moderate shift": "#8A8175",
            "significant shift": FRAUD,
        },
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.add_vline(x=0.10, line_dash="dot", line_color="#8A8175")
    fig.add_vline(x=0.25, line_dash="dot", line_color=FRAUD)
    fig.update_layout(
        height=380,
        yaxis_title="",
        xaxis_title="PSI",
        xaxis=dict(range=[0, max(0.32, float(plot["psi"].max()) + 0.08)]),
        margin=dict(l=230, r=56, t=48, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.markdown("### PSI by feature")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        table.style.format({"psi": "{:.3f}"}),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "PSI below 0.10 is treated as stable, 0.10 to 0.25 as a moderate shift, and above 0.25 as a significant shift."
    )

    importance = load_json(str(SHAP_GLOBAL_PATH))["importance"]
    imp = pd.DataFrame(importance).head(10).iloc[::-1].copy()
    imp["label"] = imp["feature"].map(feature_label)
    fig2 = go.Figure(
        go.Bar(x=imp["mean_abs_shap"], y=imp["label"], orientation="h", marker_color=ACCENT)
    )
    fig2.update_layout(
        height=380,
        xaxis_title="Mean |SHAP|",
        yaxis_title="",
        margin=dict(l=230, r=24, t=16, b=48),
    )
    st.markdown("### Global SHAP importance")
    st.plotly_chart(fig2, width="stretch")


def main() -> None:
    apply_theme()
    missing = _missing_artefacts()
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">Fraud desk</div>', unsafe_allow_html=True)
        st.caption("Explainable card-fraud scoring")
        page = st.radio(
            "Page",
            ["Overview", "Live monitor", "Investigate", "Model performance", "Drift"],
            label_visibility="collapsed",
        )
        st.markdown(
            '<div class="sidebar-foot">Built by Abhishek Kumar</div>', unsafe_allow_html=True
        )

    if missing:
        st.markdown("## Artefacts missing")
        st.write(
            "Run `make data && make train && make evaluate` to build the cached files the dashboard reads."
        )
        st.write("Missing: " + ", ".join(missing))
        return

    with st.spinner("Loading cached artefacts"):
        metrics = load_json(str(METRICS_PATH))
        scored = load_scored()

    st.markdown("# Card fraud detection")
    if page == "Overview":
        page_overview(metrics, scored)
    elif page == "Live monitor":
        page_live()
    elif page == "Investigate":
        page_investigate(scored)
    elif page == "Model performance":
        page_performance(metrics, scored)
    else:
        page_drift()


if __name__ == "__main__":
    main()
