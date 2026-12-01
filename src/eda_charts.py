"""Render the training EDA charts and an interactive scatter view."""

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .preprocessing import FEATURE_COLUMNS, SPLIT_SEED, _staged_path

NAVY = "#172D49"
BLUE = "#28659D"
RED = "#B73547"
MUTED = "#485F77"
GRID = "#DCE5EE"
CLASSES = ((0, "Genuine", BLUE), (1, "Fraudulent", RED))
CLASS_COLORS = {name: color for _, name, color in CLASSES}
DPI = 240
SCATTER_GENUINE_LIMIT = 5_000
PCA_COLUMNS = FEATURE_COLUMNS[1:-1]

THEME = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "axes.edgecolor": GRID,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
}


def _figure(title: str, subtitle: str, *, size: tuple[float, float] = (9.8, 5.7)) -> Figure:
    figure = Figure(figsize=size, facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.11, 0.94, title, fontsize=23, weight="bold", va="top")
    figure.text(0.11, 0.863, subtitle, fontsize=11, color=MUTED, va="top")
    figure.subplots_adjust(left=0.13, right=0.95, top=0.80, bottom=0.18)
    return figure


def _note(figure: Figure, text: str) -> None:
    figure.text(0.11, 0.052, text, fontsize=9.5, color=MUTED, va="bottom")


def _amount_ticks(maximum: float) -> np.ndarray:
    ticks = np.array([0, 1, 10, 100, 1_000, 10_000, 100_000])
    return ticks[ticks <= maximum]


def _label_amount_axis(ax: Axes, maximum: float, *, vertical: bool = False) -> None:
    ticks = _amount_ticks(maximum)
    positions = np.log1p(ticks)
    labels = [f"{tick:,}" for tick in ticks]
    display_limit = max(1.0, np.log1p(maximum) * 1.04)
    if vertical:
        ax.set_yticks(positions, labels)
        ax.set_ylabel("Amount (log(1 + Amount) spacing)")
        ax.set_ylim(-0.021 * display_limit, display_limit)
    else:
        ax.set_xticks(positions, labels)
        ax.set_xlabel("Amount (log(1 + Amount) spacing)")
        ax.set_xlim(0, display_limit)


def _class_distribution(distribution: dict[str, Any]) -> Figure:
    figure = _figure("Transaction counts by class", "Training split · Exact transaction counts")
    ax = figure.subplots()
    ax.yaxis.grid(False)
    for position, (_, name, color) in enumerate(CLASSES):
        count = distribution[f"{name.lower()}_count"]
        ax.barh(position, count, height=0.44, color=color)
        ax.annotate(f"{count:,}", (count, position), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", weight="bold", color=color)
    ax.set_yticks([0, 1], [name for _, name, _ in CLASSES])
    ax.invert_yaxis()
    ax.set_xlim(0, max(distribution["genuine_count"], distribution["fraudulent_count"]) * 1.23)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Transactions (linear scale)")
    return figure


def _fraud_percentage(distribution: dict[str, Any]) -> Figure:
    fraud_rate = distribution["fraud_percentage"]
    genuine_rate = distribution["genuine_percentage"]
    figure = _figure("Fraud prevalence", "Training split · Percentage of all transactions", size=(9.8, 6.4))
    overview, detail = figure.subplots(nrows=2)
    figure.subplots_adjust(hspace=0.95)
    overview.barh(0, genuine_rate, height=0.48, color=BLUE, label=f"Genuine  {genuine_rate:.4f}%")
    overview.barh(0, fraud_rate, left=genuine_rate, height=0.48, color=RED,
                  label=f"Fraudulent  {fraud_rate:.4f}%")
    overview.set(xlim=(0, 100), ylim=(-0.65, 0.65), yticks=[], title="Full 0–100% scale")
    overview.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    overview.legend(loc="lower left", bbox_to_anchor=(0, 0), ncols=2, fontsize=10)
    detail.barh(0, fraud_rate, height=0.45, color=RED)
    detail.annotate(f"{fraud_rate:.4f}%", (fraud_rate, 0), xytext=(8, 0), textcoords="offset points",
                    va="center", color=RED, weight="bold")
    limit = max(1.0, fraud_rate * 1.35)
    detail.set(xlim=(0, limit), ylim=(-0.65, 0.65), yticks=[], title=f"Fraud detail · 0–{limit:g}% scale")
    detail.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}%"))
    _note(figure, f"{distribution['fraudulent_count']:,} fraud cases among {distribution['rows']:,} training transactions.")
    return figure


def _amount_distribution(amount: pd.Series, median: float) -> Figure:
    observed = amount.dropna()
    figure = _figure("Transaction amount distribution", f"Training split · {len(observed):,} observed amounts")
    ax = figure.subplots()
    sns.histplot(x=np.log1p(observed), bins=60, color=BLUE, linewidth=0, alpha=0.88, ax=ax)
    ax.axvline(np.log1p(median), color=NAVY, linestyle="--", linewidth=1.8, label=f"Median  {median:,.2f}")
    _label_amount_axis(ax, observed.max())
    ax.set_ylabel("Transactions per bin")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper right")
    _note(figure, "Bins have equal width on the transformed scale. Tick labels show amounts in original units.")
    return figure


def _amount_by_class(amount: pd.Series, labels: pd.Series) -> Figure:
    observations = pd.DataFrame({"Amount": amount, "Class": labels.map({label: name for label, name, _ in CLASSES})})
    observations = observations.dropna(subset=["Amount"])
    counts = observations["Class"].value_counts()
    ordered_classes = [name for _, name, _ in CLASSES if name in counts]
    figure = _figure("Transaction amounts by class", "Training split · Quartiles and 1.5×IQR whiskers")
    figure.subplots_adjust(left=0.26)
    ax = figure.subplots()
    sns.boxplot(data=observations, x="Amount", y="Class", hue="Class", order=ordered_classes,
                palette=CLASS_COLORS, legend=False, showfliers=False, saturation=0.85,
                medianprops={"color": NAVY, "linewidth": 2}, ax=ax)
    maximum = max(1.0, ax.get_xlim()[1])
    ax.set_xlim(0, maximum)
    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ticks = _amount_ticks(maximum)
    ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
    ax.set_yticks(np.arange(len(ordered_classes)), [f"{name}\nn={counts[name]:,}" for name in ordered_classes])
    ax.set_xlabel("Amount (log(1 + Amount) spacing)")
    ax.set_ylabel("")
    ax.yaxis.grid(False)
    _note(figure, "Boxes and whiskers use all observed amounts. Individual points outside the whiskers are omitted.")
    return figure


def _hist_by_class(ax: Axes, values: pd.Series, labels: pd.Series, bins: np.ndarray) -> None:
    for code, name, color in CLASSES:
        observed = values.loc[labels.eq(code)].dropna()
        if not observed.empty:
            sns.histplot(x=observed, bins=bins, stat="percent", element="step", fill=False,
                         color=color, linewidth=1.65, label=name, ax=ax)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))


def _time_distribution(time: pd.Series, labels: pd.Series) -> Figure:
    hours = time / 3600
    last_hour = max(2.0, 2 * np.ceil(hours.max() / 2))
    bins = np.arange(0, last_hour + 2, 2)
    figure = _figure("Transaction timing by class", "Training split · Shared two-hour bins")
    ax = figure.subplots()
    _hist_by_class(ax, hours, labels, bins)
    ax.set_ylim(bottom=0)
    ax.set(xlim=(0, last_hour), xlabel="Hours since the first recorded transaction", ylabel="Share within class per bin")
    ax.legend(loc="upper right", ncols=2)
    _note(figure, "Each class is normalized to its own observed transaction count.")
    return figure


def _correlation_heatmap(stats: dict[str, Any]) -> Figure:
    correlations = stats["correlations"]
    matrix = pd.DataFrame.from_dict(correlations["features"], orient="index", dtype=float)
    matrix["Class"] = pd.Series(correlations["with_class"], dtype=float)
    counts = stats["class_distribution"]
    class_diagonal = 1.0 if counts["genuine_count"] and counts["fraudulent_count"] else np.nan
    matrix.loc["Class"] = {**correlations["with_class"], "Class": class_diagonal}
    figure = _figure("Training correlation matrix", "Pearson correlations for 30 features and the binary Class label",
                     size=(12.0, 11.4))
    figure.subplots_adjust(left=0.11, bottom=0.12, right=0.94, top=0.82)
    ax = figure.subplots()
    colors = LinearSegmentedColormap.from_list("training_correlations", [BLUE, "#FFFFFF", RED])
    sns.heatmap(matrix, vmin=-1, vmax=1, center=0, cmap=colors, square=True,
                cbar_kws={"label": "Pearson r", "shrink": 0.76, "ticks": [-1, -0.5, 0, 0.5, 1]},
                xticklabels=True, yticklabels=True, ax=ax)
    ax.tick_params(axis="both", labelsize=9, length=0)
    for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        if tick.get_text() == "Class":
            tick.set_weight("bold")
            tick.set_color(NAVY)
    _note(figure, "Pearson r describes linear association.")
    return figure


def _top_correlations(ranking: list[dict[str, Any]]) -> Figure:
    figure = _figure("Features most correlated with fraud", "Training split · Ranked by absolute Pearson r",
                     size=(9.8, 6.7))
    ax = figure.subplots()
    ax.yaxis.grid(False)
    ax.axvline(0, color=NAVY, linewidth=1)
    for index, item in enumerate(ranking):
        value = item["correlation"]
        color = BLUE if value < 0 else RED
        ax.barh(index, value, height=0.58, color=color)
        ax.annotate(f"{value:+.3f}", (value, index), xytext=(-6 if value < 0 else 6, 0),
                    textcoords="offset points", ha="right" if value < 0 else "left", va="center", color=color)
    ax.set_yticks(np.arange(len(ranking)), [item["feature"] for item in ranking])
    ax.invert_yaxis()
    ax.set(xlim=(-1, 1), xlabel="Pearson r with Class")
    _note(figure, "Class is coded 0 for genuine and 1 for fraudulent. Pearson r describes linear association.")
    return figure


def _pca_distributions(features: pd.DataFrame, labels: pd.Series, selection: list[str]) -> Figure:
    figure = _figure("Selected PCA component distributions",
                     "Training split · Components ranked by absolute Pearson correlation with Class",
                     size=(11.6, 9.0))
    axes = figure.subplots(nrows=2, ncols=2, sharey=True)
    figure.subplots_adjust(hspace=0.55, wspace=0.30, bottom=0.20, top=0.80)
    for ax, column in zip(axes.flat, selection, strict=False):
        values = features[column]
        bins = np.histogram_bin_edges(values.dropna(), bins=42)
        _hist_by_class(ax, values, labels, bins)
        ax.set(title=column, xlabel="Anonymized PCA score")
    axes[0, 0].set_ylim(bottom=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share within class per bin")
    for ax in list(axes.flat)[len(selection):]:
        ax.set_visible(False)
    legend = [Line2D([], [], color=color, linewidth=2, label=name) for _, name, color in CLASSES]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.51, 0.088), ncols=2)
    _note(figure, "Within each panel, both classes use shared bins and are normalized to their own observed counts.")
    return figure


def _amount_outliers(amount: pd.Series, stats: dict[str, Any]) -> Figure:
    figure = _figure("Transaction amount outliers", "Training split · Outliers are amounts outside the 1.5×IQR fences",
                     size=(11.2, 5.8))
    box, counts = figure.subplots(ncols=2, gridspec_kw={"width_ratios": [1.2, 1]})
    figure.subplots_adjust(wspace=0.58, left=0.11, right=0.91, bottom=0.22, top=0.76)
    upper = stats["upper_fence"]
    lower = stats["lower_fence"]
    sns.boxplot(x=amount.dropna(), showfliers=False, color=BLUE, width=0.45,
                medianprops={"color": NAVY, "linewidth": 2}, ax=box)
    box.axvline(upper, color=RED, linestyle="--", linewidth=1.7, label=f"Upper fence  {upper:,.2f}")
    box.set(xlim=(0, max(1, upper * 1.12)), xlabel="Amount (linear detail)", title="Central range and upper fence")
    box.set_yticks([])
    box.legend(loc="upper left", fontsize=10)

    outside = stats["outlier_count"]
    within = stats["observed_count"] - outside
    counts.barh([0, 1], [within, outside], height=0.45, color=[BLUE, RED])
    for position, count in enumerate((within, outside)):
        counts.annotate(f"{count:,}", (count, position), xytext=(6, 0), textcoords="offset points", va="center")
    counts.set_yticks([0, 1], ["Within fences", "Outside fences"])
    counts.invert_yaxis()
    counts.yaxis.grid(False)
    counts.set(xlim=(0, max(within, outside) * 1.30), xlabel="Transactions", title="Outlier counts")
    counts.xaxis.set_major_locator(MaxNLocator(nbins=3))
    counts.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _note(figure, f"Lower fence {lower:,.2f}. The boxplot omits flier points; the counts include all observed amounts.")
    return figure


def _scatter_sample(features: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    observed = features.loc[:, ["Time", "Amount"]].assign(Class=labels).dropna()
    genuine = observed.loc[observed["Class"].eq(0)]
    sampled_genuine = genuine.sample(n=min(len(genuine), SCATTER_GENUINE_LIMIT), random_state=SPLIT_SEED)
    return pd.concat([sampled_genuine, observed.loc[observed["Class"].eq(1)]])


def _sample_caption(sample: pd.DataFrame) -> str:
    genuine = int(sample["Class"].eq(0).sum())
    fraudulent = int(sample["Class"].eq(1).sum())
    return f"Training split · {genuine:,} sampled genuine, all {fraudulent:,} fraud cases with observed coordinates · Seed {SPLIT_SEED}"


def _amount_time_scatter(sample: pd.DataFrame) -> Figure:
    figure = _figure("Transaction amount versus time", _sample_caption(sample), size=(10.6, 6.3))
    ax = figure.subplots()
    for code, name, color in CLASSES:
        rows = sample.loc[sample["Class"].eq(code)]
        ax.scatter(rows["Time"] / 3600, np.log1p(rows["Amount"]), label=name,
                   alpha=0.24 if code == 0 else 0.78, s=9 if code == 0 else 18,
                   color=color, edgecolors="none")
    _label_amount_axis(ax, sample["Amount"].max(), vertical=True)
    ax.set(xlim=(0, max(1.0, sample["Time"].max() / 3600 * 1.025)), xlabel="Hours since the first recorded transaction")
    ax.legend(loc="upper right", ncols=2, facecolor="white", frameon=True, edgecolor=GRID)
    _note(figure, "Sampling changes the displayed class mix. Amount tick labels show original units.")
    return figure


def _write_interactive_scatter(sample: pd.DataFrame, path: Path) -> None:
    figure = go.Figure()
    for code, name, color in CLASSES:
        rows = sample.loc[sample["Class"].eq(code)]
        figure.add_trace(go.Scattergl(
            x=rows["Time"] / 3600, y=np.log1p(rows["Amount"]), customdata=rows["Amount"],
            name=name, mode="markers", marker={"color": color, "size": 5 if code == 0 else 7,
                                                 "opacity": 0.30 if code == 0 else 0.80},
            hovertemplate="Elapsed time: %{x:.2f} h<br>Amount: %{customdata:,.2f}<extra>%{fullData.name}</extra>",
        ))
    ticks = _amount_ticks(sample["Amount"].max())
    display_limit = max(1.0, np.log1p(sample["Amount"].max()) * 1.04)
    figure.update_layout(
        template="plotly_white", font={"family": "Arial, sans-serif", "color": NAVY, "size": 14},
        title={"text": "<b>Transaction amount versus time</b>", "font": {"size": 26},
               "subtitle": {"text": _sample_caption(sample), "font": {"size": 13, "color": MUTED}}},
        xaxis={"title": "Hours since the first recorded transaction", "rangemode": "tozero", "gridcolor": GRID},
        yaxis={"title": "Amount (log(1 + Amount) spacing)", "tickmode": "array",
               "tickvals": np.log1p(ticks), "ticktext": [f"{tick:,}" for tick in ticks],
               "range": [-0.021 * display_limit, display_limit], "gridcolor": GRID},
        legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right", "yanchor": "bottom"},
        height=640, margin={"l": 100, "r": 35, "t": 125, "b": 100},
    )
    figure.add_annotation(text="Sampling changes the displayed class mix. Hover to see amounts in original units.",
                          xref="paper", yref="paper", x=0, y=-0.19, showarrow=False,
                          xanchor="left", font={"size": 12, "color": MUTED})
    figure.write_html(path, full_html=True, include_plotlyjs=True, div_id="amount-vs-time",
                      config={"displaylogo": False, "responsive": True})


def _training_figures(
    features: pd.DataFrame, labels: pd.Series, stats: dict[str, Any], sample: pd.DataFrame
) -> Iterator[tuple[str, Figure]]:
    amount = features["Amount"]
    ranking = stats["correlations"]["top_10_by_absolute_class_correlation"]
    selection = [item["feature"] for item in ranking if item["feature"] in PCA_COLUMNS][:4]
    if not selection:
        raise ValueError("No PCA component has a defined training correlation with Class.")
    yield "01_class_distribution.png", _class_distribution(stats["class_distribution"])
    yield "02_fraud_percentage.png", _fraud_percentage(stats["class_distribution"])
    yield "03_transaction_amount_distribution.png", _amount_distribution(amount, stats["numeric_statistics"]["Amount"]["median"])
    yield "04_amount_by_class_boxplot.png", _amount_by_class(amount, labels)
    yield "05_transaction_time_distribution.png", _time_distribution(features["Time"], labels)
    yield "06_correlation_heatmap.png", _correlation_heatmap(stats)
    yield "07_top_features_correlated_with_fraud.png", _top_correlations(ranking)
    yield "08_selected_pca_feature_distributions.png", _pca_distributions(features, labels, selection)
    yield "09_amount_outlier_boxplot.png", _amount_outliers(amount, stats["amount_iqr_outliers"])
    yield "10_amount_vs_time_scatter.png", _amount_time_scatter(sample)


def render_training_charts(
    features: pd.DataFrame, labels: pd.Series, stats: dict[str, Any], output_dir: Path
) -> list[Path]:
    """Write the ten PNGs and an offline interactive version of the scatter plot."""
    for column in ("Time", "Amount"):
        observed = features[column].dropna()
        if observed.empty or observed.lt(0).any():
            raise ValueError(f"Charting requires observed, nonnegative {column} values.")
    sample = _scatter_sample(features, labels)
    if sample.empty:
        raise ValueError("The scatter chart requires rows with both Time and Amount observed.")

    paths = []
    with mpl.rc_context(THEME), ExitStack() as pending:
        for name, figure in _training_figures(features, labels, stats, sample):
            destination = output_dir / name
            staged = pending.enter_context(_staged_path(destination))
            figure.savefig(staged, format="png", dpi=DPI, facecolor=figure.get_facecolor())
            figure.clear()
            paths.append(destination)
        interactive = output_dir / "10_amount_vs_time_scatter.html"
        _write_interactive_scatter(sample, pending.enter_context(_staged_path(interactive)))
        paths.append(interactive)
    return paths
