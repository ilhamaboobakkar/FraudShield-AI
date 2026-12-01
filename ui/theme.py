"""Local assets and shared chart styling for the dark dashboard."""

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ICON = PROJECT_ROOT / "assets" / "fraudshield-icon.png"
LEGITIMATE = "#6BE0B5"
FRAUD = "#FF838F"
BLUE = "#75B9FF"
CYAN = "#71E4FA"
TEXT = "#EDF4FF"
MUTED = "#B4C4DB"
GRID = "#253851"
TAGLINE = "Intelligent Credit Card Fraud Detection System"


def apply_theme() -> None:
    stylesheet = PROJECT_ROOT / "assets" / "fraudshield.css"
    if stylesheet.is_file():
        st.html(stylesheet)


def style_chart(figure: go.Figure, *, height: int = 268) -> None:
    figure.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, system-ui, sans-serif", "color": TEXT, "size": 13},
        margin={"l": 8, "r": 8, "t": 10, "b": 20}, hoverlabel={"bgcolor": "#162741"},
    )
