"""Minimalist visual theme shared by Streamlit chrome and Plotly figures."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INK = "#1C1B19"
MUTED = "#6F6A64"
PAPER = "#F6F4F0"
CARD = "#FFFcf8"
LINE = "#E4DFD6"
ACCENT = "#1F6A64"
ACCENT_SOFT = "#D7E6E3"
FRAUD = "#A85A5A"
FRAUD_SOFT = "#F3E4E2"

PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(family="Inter, Helvetica Neue, Arial, sans-serif", color=INK, size=13),
        colorway=[ACCENT, FRAUD, "#8A8175", "#3D5A80"],
        margin=dict(l=48, r=24, t=48, b=48),
        xaxis=dict(gridcolor=LINE, zeroline=False, linecolor=LINE),
        yaxis=dict(gridcolor=LINE, zeroline=False, linecolor=LINE),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
        hoverlabel=dict(bgcolor=CARD, font_size=12),
    )
)


def apply_theme() -> None:
    pio.templates["fraud_minimal"] = PLOTLY_TEMPLATE
    pio.templates.default = "fraud_minimal"
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
        html, body, [class*="css"] {{
            font-family: Inter, "Helvetica Neue", Arial, sans-serif;
        }}
        .stApp {{
            background: {PAPER};
            color: {INK};
        }}
        #MainMenu, footer, header {{ visibility: hidden; }}
        div[data-testid="stToolbar"] {{ display: none; }}
        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }}
        h1 {{
            font-weight: 600;
            letter-spacing: -0.03em;
            font-size: 1.85rem;
            margin-bottom: 0.15rem;
        }}
        h2, h3 {{
            font-weight: 600;
            letter-spacing: -0.02em;
        }}
        .subtle {{
            color: {MUTED};
            font-size: 0.95rem;
            margin-bottom: 1.4rem;
        }}
        .kpi {{
            background: {CARD};
            border: 1px solid {LINE};
            border-radius: 14px;
            padding: 1rem 1.05rem 0.9rem 1.05rem;
            min-height: 108px;
        }}
        .kpi .label {{
            color: {MUTED};
            font-size: 0.78rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}
        .kpi .value {{
            font-size: 1.55rem;
            font-weight: 600;
            letter-spacing: -0.03em;
            margin-top: 0.25rem;
        }}
        .kpi .hint {{
            color: {MUTED};
            font-size: 0.78rem;
            margin-top: 0.2rem;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.4rem;
        }}
        @media (max-width: 1100px) {{
            .kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 900px) {{
            div[data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap;
            }}
            div[data-testid="stHorizontalBlock"] > div {{
                min-width: min(100%, 280px) !important;
                flex: 1 1 280px !important;
            }}
        }}
        @media (max-width: 640px) {{
            .kpi-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        div[data-testid="stMetricValue"] {{
            overflow: visible;
        }}
        div[data-testid="stMetricValue"] > div {{
            white-space: nowrap;
            overflow: visible;
            text-overflow: unset;
            font-size: 1.35rem;
        }}
        .reason {{
            background: {CARD};
            border-left: 3px solid {ACCENT};
            padding: 0.7rem 0.9rem;
            margin-bottom: 0.5rem;
            border-radius: 0 10px 10px 0;
        }}
        .reason.fraud {{
            border-left-color: {FRAUD};
        }}
        .sidebar-brand {{
            font-weight: 600;
            font-size: 1.05rem;
            letter-spacing: -0.02em;
        }}
        .sidebar-foot {{
            color: {MUTED};
            font-size: 0.78rem;
            margin-top: 2rem;
        }}
        div[data-testid="stMetric"] {{
            background: {CARD};
            border: 1px solid {LINE};
            border-radius: 14px;
            padding: 0.6rem 0.8rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, hint: str = "") -> str:
    hint_html = f'<div class="hint">{hint}</div>' if hint else ""
    return f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>{hint_html}</div>'
