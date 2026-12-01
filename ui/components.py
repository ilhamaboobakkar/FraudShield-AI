"""Shared dashboard components."""

from base64 import b64encode
from collections.abc import Callable
from html import escape
from inspect import signature

import plotly.graph_objects as go
import streamlit as st
from streamlit.navigation.page import StreamlitPage

from .data_loader import METRICS, MODEL_NAMES, DatasetSummary, TestSummary, load_report_file
from .theme import APP_ICON, BLUE, CYAN, FRAUD, GRID, LEGITIMATE, MUTED, TAGLINE, TEXT, style_chart

_STATEFUL_TABS = "on_change" in signature(st.tabs).parameters


def model_label(name: str) -> str:
    return MODEL_NAMES.get(name, name.replace("_", " "))


def sidebar_brand() -> None:
    try:
        shield = b64encode(load_report_file(APP_ICON)).decode("ascii")
    except OSError:
        shield = ""
    icon = f'<img class="fs-brand-mark" src="data:image/png;base64,{shield}" alt="">' if shield else ""
    st.html(f'''<div class="fs-brand">
        {icon}
        <div><strong>FraudShield AI</strong><small>Academic fraud detection prototype</small></div>
    </div>''')


def footer() -> None:
    st.html('''<footer class="fs-footer">
        <strong>FraudShield AI</strong>
        <span>Academic prototype · Historical data · Server-side inference</span>
    </footer>''')


def report_tabs(key: str, sections: dict[str, Callable[[], None]]) -> None:
    options = {"key": key, "on_change": "rerun"} if _STATEFUL_TABS else {}
    for tab, render in zip(st.tabs(list(sections), **options), sections.values(), strict=True):
        if not _STATEFUL_TABS or tab.open:
            with tab:
                render()


def demo_guide(single: StreamlitPage, batch: StreamlitPage, performance: StreamlitPage, *, expanded: bool = False) -> None:
    with st.expander("College demo guide", expanded=expanded, icon=":material/school:"):
        st.markdown("1. Open **Single Transaction Prediction**. Choose **Genuine example**, then click "
                    "**Analyze transaction**. Repeat with **Fraud example**. Compare the training source label, "
                    "the predicted label, the score, and the saved cutoff.\n"
                    "2. Click **Download prediction CSV** to export the single result.\n"
                    "3. Open **Batch CSV Analysis**. Click **Download training demo CSV**, then upload that file. "
                    "Review the preview and click **Analyze CSV**. Use **Download all predictions** or "
                    "**Download flagged transactions**.\n"
                    "4. Open **Model Performance** for the official held-out test metrics and confusion matrix. "
                    "The single and batch examples come from training and are for demonstration.")
        for column, page in zip(st.columns(3), (single, batch, performance), strict=True):
            column.page_link(page)


def welcome(model: str | None, *, available: bool, threshold: float | None) -> None:
    status = "Model ready" if available else "Model unavailable"
    tone = "fs-ready" if available else "fs-unavailable"
    details = f"<strong>{escape(model_label(model))}</strong>" if model else ""
    if threshold is not None:
        details += f"<small>Frozen validation cutoff {threshold:.10g}</small>"
    st.html(f'''<section class="fs-hero" aria-label="FraudShield AI overview">
        <div><h1>FraudShield AI</h1><p>{TAGLINE}</p></div>
        <div class="fs-hero-model">
            <span class="fs-status {tone}" role="status">{status}</span>{details}
        </div>
    </section>''')


def dataset_cards(dataset: DatasetSummary) -> None:
    cells = [
        ("Total transactions", f"{dataset.rows:,}", "fs-cyan"),
        ("Legitimate", f"{dataset.genuine:,}", "fs-legitimate"),
        ("Fraud", f"{dataset.fraud:,}", "fs-fraud"),
        ("Fraud percentage", f"{dataset.fraud_share:.4%}", "fs-blue"),
    ]
    metric_cards(cells, description="Historical dataset statistics")


def metric_cards(cells: list[tuple[str, str, str]], *, description: str) -> None:
    cards = "".join(f'<div class="fs-metric" role="listitem"><span class="fs-metric-label">{escape(label)}</span>'
                    f'<strong class="fs-metric-value {escape(tone)}">{escape(value)}</strong></div>' for label, value, tone in cells)
    st.html(f'<div class="fs-metrics" role="list" aria-label="{escape(description)}">{cards}</div>')


def transaction_mix(dataset: DatasetSummary) -> None:
    figure = go.Figure(go.Pie(
        labels=["Legitimate", "Fraud"], values=[dataset.genuine, dataset.fraud], hole=0.75, sort=False,
        marker={"colors": [LEGITIMATE, FRAUD]}, textinfo="none", domain={"y": [0.10, 1]},
        hovertemplate="%{label}<br>%{value:,} transactions<br>%{percent}<extra></extra>",
    ))
    style_chart(figure, height=253)
    figure.add_annotation(x=0.5, y=0.56, text=f"<b>{dataset.rows:,}</b><br><span style='font-size:12px'>transactions</span>",
                          showarrow=False, font={"size": 21, "color": TEXT})
    figure.update_layout(legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.02,
                                 "yanchor": "bottom", "font": {"size": 12}})
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def heldout_overview(summary: TestSummary) -> None:
    values = [summary.metrics[key] for key in METRICS]
    figure = go.Figure(go.Bar(
        x=values, y=list(METRICS.values()), orientation="h", text=[f"{value:.2%}" for value in values],
        textposition="inside", insidetextanchor="end", textfont={"color": "#081823", "size": 13},
        marker={"color": [BLUE, CYAN, CYAN, BLUE, CYAN], "cornerradius": 4},
        hovertemplate="%{y}: %{x:.4%}<extra></extra>", width=0.47,
    ))
    style_chart(figure, height=253)
    figure.update_xaxes(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%", gridcolor=GRID,
                        zeroline=False, tickfont={"color": MUTED})
    figure.update_yaxes(autorange="reversed", automargin=True, tickfont={"size": 12}, showgrid=False)
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def methodology() -> None:
    st.subheader("Project methodology")
    st.html('''<div class="fs-method">
        <div><strong>Prepare</strong><p>Stratify transactions into 70% training, 15% validation and 15% test data.</p></div>
        <div><strong>Select</strong><p>Fit on training data. Choose the model by validation average precision and the cutoff by validation F1.</p></div>
        <div><strong>Evaluate</strong><p>Apply the frozen pipeline and cutoff to the held-out test partition.</p></div>
    </div>''')
