"""Render saved figures and small report aggregates in the app theme."""

import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .data_loader import load_report_file
from .theme import BLUE, CYAN, FRAUD, GRID, LEGITIMATE, MUTED, style_chart


def plot(figure: go.Figure, *, height: int = 340) -> None:
    style_chart(figure, height=height)
    st.plotly_chart(figure, width="stretch", theme=None, config={"displaylogo": False})


def saved_png(path: Path, caption: str) -> None:
    try:
        st.image(load_report_file(path), caption=caption, width="stretch")
    except (OSError, ValueError):
        st.caption(f"{caption} · Saved chart unavailable.")


@st.cache_data(show_spinner=False, max_entries=4)
def _plotly_spec(payload: bytes, chart_id: str) -> tuple[list[dict], dict]:
    # Restore the serialized data and layout without running the embedded JavaScript.
    source = payload.decode("utf-8")
    marker = re.search(r'Plotly\.newPlot\(\s*"' + re.escape(chart_id) + r'"\s*,\s*', source)
    if marker is None:
        raise ValueError("The saved interactive chart has no matching Plotly data.")
    decoder = json.JSONDecoder()
    chart = source[marker.end():]
    traces, end = decoder.raw_decode(chart)
    layout, _ = decoder.raw_decode(chart[end:].lstrip().removeprefix(",").lstrip())
    if not isinstance(traces, list) or not traces or not isinstance(layout, dict):
        raise ValueError("The saved interactive chart is incomplete.")
    return traces, layout


def saved_scatter(path: Path) -> go.Figure:
    traces, layout = _plotly_spec(load_report_file(path), "amount-vs-time")
    figure = go.Figure(traces, layout)
    figure.update_layout(title=None, legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"})
    for trace, color in zip(figure.data, (BLUE, FRAUD), strict=True):
        trace.marker.color = color
    figure.update_xaxes(gridcolor=GRID)
    figure.update_yaxes(gridcolor=GRID)
    return figure


def saved_curves(path: Path) -> tuple[go.Figure, go.Figure]:
    traces, layout = _plotly_spec(load_report_file(path), "heldout-evaluation-curves")
    figures = []
    comparison_colors = [BLUE, "#d5b6ff", FRAUD, "#ffce80", CYAN]
    for suffix in ("", "2"):
        xref = f"x{suffix}"
        series = [{**trace, "xaxis": "x", "yaxis": "y", "showlegend": True}
                  for trace in traces if trace.get("xaxis", "x") == xref]
        if not series:
            raise ValueError("The saved curve has no model traces.")
        figure = go.Figure(series)
        comparison_index = 0
        for trace in figure.data:
            if trace.legendrank == 0:
                trace.line.color = LEGITIMATE
                trace.name += " · Phase 4"
            else:
                trace.line.color = comparison_colors[comparison_index % len(comparison_colors)]
                comparison_index += 1
        for shape in layout.get("shapes", []):
            if shape.get("xref") == xref:
                figure.add_shape({**shape, "xref": "x", "yref": "y", "line": {"color": MUTED, "dash": "dot"}})
        for annotation in layout.get("annotations", []):
            if annotation.get("xref") == xref:
                figure.add_annotation({**annotation, "xref": "x", "yref": "y"})
        figure.update_xaxes(title=layout[f"xaxis{suffix}"]["title"]["text"], range=[0, 1],
                            tickformat=".0%", gridcolor=GRID)
        figure.update_yaxes(title=layout[f"yaxis{suffix}"]["title"]["text"], range=[0, 1],
                            tickformat=".0%", gridcolor=GRID)
        figure.update_layout(legend={"orientation": "h", "y": -0.26, "font": {"size": 11}})
        figures.append(figure)
    return figures[0], figures[1]


def correlation_heatmap(correlations: dict, *, both_classes: bool) -> go.Figure:
    matrix = pd.DataFrame.from_dict(correlations["features"], orient="index", dtype=float)
    if matrix.empty or set(matrix.index) != set(matrix.columns):
        raise ValueError("The saved feature correlation matrix is incomplete.")
    matrix = matrix.loc[matrix.index, matrix.index]
    target = correlations["with_class"]
    matrix["Class"] = pd.Series(target, dtype=float)
    matrix.loc["Class"] = {**target, "Class": 1.0 if both_classes else None}
    figure = go.Figure(go.Heatmap(
        x=matrix.columns.tolist(), y=matrix.index.tolist(), z=matrix.to_numpy(), zmin=-1, zmax=1,
        colorscale=[[0, BLUE], [0.5, "#14263d"], [1, FRAUD]], colorbar={"title": "Pearson r", "thickness": 12},
        hovertemplate="%{y} × %{x}<br>Pearson r %{z:.4f}<extra></extra>", hoverongaps=False,
    ))
    figure.update_xaxes(tickangle=-65, nticks=len(matrix), tickfont={"size": 10}, automargin=True)
    figure.update_yaxes(autorange="reversed", nticks=len(matrix), tickfont={"size": 10}, automargin=True)
    return figure


def horizontal_bars(names: list[str], values: list[float], *, axis: str, color: str = CYAN) -> go.Figure:
    figure = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=color,
                              hovertemplate="%{y}<br>%{x:.4f}<extra></extra>"))
    figure.update_xaxes(title=axis, gridcolor=GRID, zerolinecolor=MUTED)
    figure.update_yaxes(autorange="reversed", automargin=True)
    return figure


def confusion_figure(counts: list[list[int]]) -> go.Figure:
    tn, fp = counts[0]
    fn, tp = counts[1]
    figure = go.Figure(go.Heatmap(
        x=["Genuine", "Fraud"], y=["Genuine", "Fraud"], z=[[1, 0], [0, 1]], customdata=counts,
        text=[[f"TN<br>{tn:,}", f"FP<br>{fp:,}"], [f"FN<br>{fn:,}", f"TP<br>{tp:,}"]], texttemplate="%{text}",
        colorscale=[[0, "#642d3c"], [1, "#145343"]], showscale=False, xgap=4, ygap=4,
        textfont={"size": 17, "color": "#edf4ff"},
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{text}<extra></extra>",
    ))
    figure.update_xaxes(title="Predicted class", side="bottom")
    figure.update_yaxes(title="Actual class", autorange="reversed")
    return figure
