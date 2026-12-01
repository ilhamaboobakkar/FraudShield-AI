"""Render held-out model evaluation from the verified prediction cache."""

import json
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_curve

from .preprocessing import SPLIT_REPORT_PATH, _staged_path

EVALUATION_DIR = SPLIT_REPORT_PATH.parent / "evaluation"
DPI = 240
NAVY = "#172D49"
BLUE = "#28659D"
GREEN = "#147659"
RED = "#B73547"
MUTED = "#475F76"
GRID = "#DCE5EE"
PALE_GREEN = "#DDEFE8"
PALE_RED = "#F7E2E5"
MODEL_NAMES = {
    "weighted_random_forest": "Class-weighted Random Forest",
    "random_forest": "Standard Random Forest",
    "tuned_random_forest": "Tuned Random Forest",
    "logistic_regression": "Standard Logistic Regression",
    "weighted_logistic_regression": "Class-weighted Logistic Regression",
    "smote_logistic_regression": "SMOTE Logistic Regression",
    "smote_random_forest": "SMOTE Random Forest",
}
THEME = {
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": NAVY,
    "axes.labelcolor": NAVY, "axes.titlecolor": NAVY, "axes.edgecolor": GRID,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.75, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "legend.fontsize": 10,
}


@dataclass(frozen=True)
class ModelScores:
    name: str
    label: str
    threshold: float
    metrics: dict[str, Any]
    scores: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    recall: np.ndarray
    precision: np.ndarray


@dataclass(frozen=True)
class ChartData:
    models: list[ModelScores]
    labels: np.ndarray

    @property
    def selected(self) -> ModelScores:
        return self.models[0]

    @property
    def prevalence(self) -> float:
        return float(self.labels.mean())


def _verified_bytes(directory: Path, filename: str, manifest: dict[str, Any]) -> bytes:
    payload = (directory / filename).read_bytes()
    if sha256(payload).hexdigest() != manifest["output_sha256"][filename]:
        raise ValueError(f"{filename} checksum differs from the evaluation manifest. Rerun --test first.")
    return payload


def load_chart_data(directory: Path) -> ChartData:
    """Check cached rows, frozen decisions and curve areas against the saved reports."""
    manifest = json.loads((directory / "evaluation_metadata.json").read_bytes())
    report = json.loads(_verified_bytes(directory, "test_metrics.json", manifest))
    selected = manifest["selected_model"]
    dataset = manifest["test_dataset"]
    models = report["models"]
    frozen = {entry["model"]: entry for entry in manifest["tested_models"]}
    if (report["status"] != "completed" or report["evaluation_split"] != "test"
            or manifest["evaluation_split"] != "test" or report["positive_label"] != 1
            or report["confusion_matrix_labels"] != [0, 1] or report["selected_model"] != selected
            or report["test_dataset"] != dataset or selected not in models or set(models) != set(frozen)):
        raise ValueError("The metrics and manifest do not describe the same completed held-out evaluation.")

    predictions = pd.read_csv(BytesIO(_verified_bytes(directory, "test_predictions.csv", manifest)),
                              float_precision="round_trip")
    required = {"source_row_id", "actual_label", "predicted_label", "fraud_score", "model"}
    if (set(predictions.columns) != required or predictions["model"].isna().any()
            or set(predictions["model"]) != set(models)):
        raise ValueError("The prediction cache has an unexpected schema or model roster.")

    grouped = predictions.groupby("model", sort=False)
    reference = grouped.get_group(selected)
    labels = reference["actual_label"].to_numpy()
    row_ids = reference["source_row_id"].to_numpy()
    if (labels.dtype.kind not in "iu" or set(np.unique(labels)) != {0, 1} or row_ids.dtype.kind not in "iu"
            or len(labels) != dataset["rows"] or int(labels.sum()) != dataset["fraud_rows"]
            or len(labels) - int(labels.sum()) != dataset["genuine_rows"] or not reference["source_row_id"].is_unique):
        raise ValueError("Cached test row IDs or class counts do not match the held-out metadata.")

    data = []
    for name in (selected, *(name for name in frozen if name != selected)):
        details = models[name]
        descriptor = {key: details[key] for key in frozen[name]}
        threshold = details["threshold"]
        if descriptor != frozen[name] or details["selected"] is not (name == selected) or not 0 <= threshold <= 1:
            raise ValueError(f"The saved model description or cutoff is inconsistent for {name}.")
        rows = grouped.get_group(name)
        scores = rows["fraud_score"].to_numpy()
        predicted = rows["predicted_label"].to_numpy()
        if (not np.array_equal(rows["source_row_id"], row_ids) or not np.array_equal(rows["actual_label"], labels)
                or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()
                or not np.array_equal(predicted, scores >= threshold)):
            raise ValueError(f"Cached scores or decisions are invalid or misaligned for {name}.")

        metrics = details["metrics"]
        matrix = confusion_matrix(labels, predicted, labels=[0, 1])
        count_names = ("true_negatives", "false_positives", "false_negatives", "true_positives")
        if (not np.array_equal(matrix, metrics["confusion_matrix"])
                or not np.array_equal(matrix.ravel(), [metrics[key] for key in count_names])):
            raise ValueError(f"Cached decisions do not reproduce the confusion counts for {name}.")
        for key in ("precision", "recall", "f1", "balanced_accuracy", "roc_auc", "average_precision", "trapezoidal_pr_auc"):
            if not 0 <= metrics[key] <= 1:
                raise ValueError(f"The held-out metric {key} is invalid for {name}.")

        fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
        precision, recall, _ = precision_recall_curve(labels, scores, pos_label=1)
        observed = (auc(fpr, tpr), average_precision_score(labels, scores), auc(recall, precision))
        recorded = [metrics[key] for key in ("roc_auc", "average_precision", "trapezoidal_pr_auc")]
        if not np.allclose(observed, recorded, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Cached scores do not reproduce the reported curve metrics for {name}.")
        # This drops only intermediate points at the same recall when rendering the PR line.
        precision, recall, _ = precision_recall_curve(labels, scores, pos_label=1, drop_intermediate=True)
        data.append(ModelScores(name, MODEL_NAMES.get(name, name.replace("_", " ")), threshold, metrics,
                                scores, fpr, tpr, recall, precision))
    return ChartData(data, labels)


def _figure(
    data: ChartData, title: str, *, size: tuple[float, float] = (11.5, 6.0),
    left: float = 0.11, right: float = 0.95, bottom: float = 0.18,
) -> Figure:
    figure = Figure(figsize=size, facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.06, 0.953, title, fontsize=23, weight="bold", va="top")
    figure.text(0.06, 0.865, f"Held-out test · {data.selected.label} selected in Phase 4",
                color=MUTED, fontsize=11, va="top")
    figure.subplots_adjust(left=left, right=right, top=0.79, bottom=bottom)
    return figure


def _note(figure: Figure, text: str) -> None:
    figure.text(0.06, 0.04, text, color=MUTED, fontsize=10, va="bottom")


def _emphasize_selected(labels: list[mpl.text.Text]) -> None:
    labels[0].set_color(GREEN)
    labels[0].set_fontweight("bold")


def _confusion(data: ChartData, *, normalized: bool) -> Figure:
    model = data.selected
    matrix = np.asarray(model.metrics["confusion_matrix"], dtype=int)
    classes = ("Genuine (0)", "Fraud (1)")
    title = "Confusion matrix by actual class" if normalized else "Selected model confusion matrix"
    figure = _figure(data, title, size=(9.5, 6.4), left=0.22, right=0.89, bottom=0.20)
    axes = figure.subplots()
    if normalized:
        values = matrix / matrix.sum(axis=1, keepdims=True)
        labels = np.array([[f"{value:.2%}" for value in row] for row in values])
        sns.heatmap(values, ax=axes, annot=labels, fmt="", vmin=0, vmax=1, cmap="Blues", square=True,
                    cbar_kws={"label": "Share of actual class", "format": PercentFormatter(1)},
                    xticklabels=classes, yticklabels=classes, linewidths=3, linecolor="white",
                    annot_kws={"fontsize": 17, "weight": "bold"})
        _note(figure, "Each row sums to 100%. Fraud recall is the lower-right cell.")
    else:
        labels = [[f"{code}\n{count:,}" for code, count in zip(keys, counts, strict=True)]
                  for keys, counts in zip((("TN", "FP"), ("FN", "TP")), matrix, strict=True)]
        sns.heatmap(np.eye(2), ax=axes, annot=labels, fmt="", cbar=False, vmin=0, vmax=1,
                    cmap=ListedColormap([PALE_RED, PALE_GREEN]), square=True, linewidths=3, linecolor="white",
                    xticklabels=classes, yticklabels=classes, annot_kws={"fontsize": 17, "weight": "bold", "color": NAVY})
        _note(figure, f"{len(data.labels):,} transactions · Frozen score cutoff {model.threshold:.10g} · Green cells are correct decisions.")
    axes.set(xlabel="Predicted class", ylabel="Actual class")
    axes.tick_params(axis="both", length=0)
    axes.tick_params(axis="y", labelrotation=0)
    return figure


def _model_comparison(data: ChartData) -> Figure:
    headings = ("Balanced\naccuracy", "ROC-AUC", "Average\nprecision", "F1")
    keys = ("balanced_accuracy", "roc_auc", "average_precision", "f1")
    values = [[model.metrics[key] for key in keys] for model in data.models]
    figure = _figure(data, "Held-out model comparison", left=0.30, right=0.95)
    axes = figure.subplots()
    sns.heatmap(values, ax=axes, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1,
                yticklabels=[model.label for model in data.models], xticklabels=headings,
                linewidths=1.5, linecolor="white", cbar_kws={"label": "Metric value"},
                annot_kws={"fontsize": 13, "weight": "bold"})
    axes.tick_params(axis="both", length=0, labelrotation=0)
    _emphasize_selected(axes.get_yticklabels())
    _note(figure, "Balanced accuracy and F1 use each model’s frozen cutoff. ROC-AUC and average precision use the scores.")
    return figure


def _curve_styles(data: ChartData) -> Iterator[tuple[ModelScores, str, str]]:
    comparisons = ((BLUE, "--"), (NAVY, "-"), (RED, "-."), ("#5780A5", ":"), ("#82414C", "--"), ("#4D637C", "-."))
    yield data.selected, GREEN, "-"
    for index, model in enumerate(data.models[1:]):
        color, style = comparisons[index % len(comparisons)]
        yield model, color, style


def _curve_label(model: ModelScores, *, pr: bool) -> str:
    metrics = model.metrics
    if pr:
        return f"{model.label} (AP {metrics['average_precision']:.4f} · Trapezoidal PR-AUC {metrics['trapezoidal_pr_auc']:.4f})"
    return f"{model.label} (AUC {metrics['roc_auc']:.4f})"


def _roc(data: ChartData) -> Figure:
    figure = _figure(data, "Receiver operating characteristic curves", size=(12.5, 7.0), left=0.09, bottom=0.33)
    full, zoom = figure.subplots(ncols=2, gridspec_kw={"wspace": 0.27})
    for model, color, style in _curve_styles(data):
        for axes in (full, zoom):
            axes.plot(model.fpr, model.tpr, color=color, linestyle=style,
                      linewidth=2.6 if model is data.selected else 1.6, label=_curve_label(model, pr=False),
                      zorder=4 if model is data.selected else 3)
    for axes in (full, zoom):
        axes.plot([0, 1], [0, 1], color=MUTED, alpha=0.55, linestyle=":", label="No skill")
        axes.set(xlabel="False-positive rate", ylabel="True-positive rate", ylim=(0, 1))
        axes.grid(alpha=0.72)
    full.set(xlim=(0, 1), title="Full range")
    zoom.set(xlim=(0, 0.02), title="Low false-positive range")
    zoom.set_xticks(np.linspace(0, 0.02, 5))
    zoom.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    handles, labels = full.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.09), ncols=2, fontsize=10)
    _note(figure, "The zoom shows the 0–2% false-positive range. Class 1 is the positive class.")
    return figure


def _pr(data: ChartData) -> Figure:
    figure = _figure(data, "Precision–recall curves", size=(13.4, 6.4), left=0.09, right=0.58)
    axes = figure.subplots()
    for model, color, style in _curve_styles(data):
        axes.plot(model.recall, model.precision, color=color, linestyle=style,
                  linewidth=2.6 if model is data.selected else 1.6, label=_curve_label(model, pr=True),
                  zorder=4 if model is data.selected else 3)
    axes.axhline(data.prevalence, color=MUTED, linestyle=":", linewidth=1.7,
                 label=f"No skill (test fraud prevalence {data.prevalence:.4%})")
    axes.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes.grid(alpha=0.72)
    # A two-line entry leaves room for full model labels alongside both area measures.
    handles, labels = axes.get_legend_handles_labels()
    labels = [label.replace(" (AP ", "\nAP ").removesuffix(")") if " (AP " in label else label for label in labels]
    axes.legend(handles, labels, loc="center left", bbox_to_anchor=(1.03, 0.51), fontsize=9.2, labelspacing=0.95)
    _note(figure, "Average precision (AP) weights precision by recall increments. Trapezoidal PR-AUC integrates the curve linearly.")
    return figure


def _grouped_bars(
    data: ChartData, title: str, series: tuple[tuple[str, str, str], ...], *, counts: bool = False, digits: int = 3,
) -> Figure:
    figure = _figure(data, title, size=(12, max(5.4, 3.0 + 0.57 * len(data.models))), left=0.30, bottom=0.20)
    axes = figure.subplots()
    positions = np.arange(len(data.models))
    height = 0.78 / len(series)
    maximum = 0
    for index, (key, label, color) in enumerate(series):
        values = [model.metrics[key] for model in data.models]
        maximum = max(maximum, max(values))
        offset = (index - (len(series) - 1) / 2) * height
        bars = axes.barh(positions + offset, values, height=height * 0.88, color=color, label=label)
        for bar, value in zip(bars, values, strict=True):
            mid = bar.get_y() + bar.get_height() / 2
            if counts:
                axes.annotate(f"{value:,}", (value, mid), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
            else:
                inside = value >= 0.15
                axes.annotate(f"{value:.{digits}f}", (value, mid), xytext=(-5 if inside else 4, 0),
                              textcoords="offset points", va="center", ha="right" if inside else "left",
                              color="white" if inside else NAVY, fontsize=9)
    axes.set_yticks(positions, labels=[model.label for model in data.models])
    _emphasize_selected(axes.get_yticklabels())
    axes.invert_yaxis()
    axes.set_xlim(0, max(1, maximum * 1.19) if counts else 1)
    if counts:
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_xlabel("Transactions" if counts else "Metric value")
    axes.grid(axis="x", alpha=0.72)
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=len(series), fontsize=10)
    if counts:
        _note(figure, "False positives are genuine transactions flagged for review. False negatives are missed fraud cases.")
    elif len(series) == 3:
        _note(figure, "Precision, recall and F1 are computed for Class 1 at each model’s frozen validation cutoff.")
    else:
        _note(figure, "Average precision and trapezoidal PR-AUC summarize the same curve using different calculations.")
    return figure


def _score_distribution(data: ChartData) -> Figure:
    figure = _figure(data, "Fraud score distribution by actual class", size=(11.5, 6.4))
    axes = figure.subplots()
    model = data.selected
    bins = np.linspace(0, 1, 31)
    for code, label, color in ((0, "Genuine", BLUE), (1, "Fraud", RED)):
        values = model.scores[data.labels == code]
        counts, _ = np.histogram(values, bins=bins)
        axes.stairs(counts / len(values), bins, linewidth=2.2, color=color, label=f"{label} (n={len(values):,})")
        axes.stairs(counts / len(values), bins, color=color, fill=True, alpha=0.11)
    axes.axvline(model.threshold, color=GREEN, linestyle="--", linewidth=1.7,
                 label=f"Frozen cutoff {model.threshold:.6g}")
    axes.set(xlim=(0, 1), ylim=(0, 1), xlabel="Model-estimated Class 1 score", ylabel="Share within actual class")
    axes.yaxis.set_major_formatter(PercentFormatter(1))
    axes.grid(axis="y", alpha=0.72)
    axes.legend(loc="upper right")
    _note(figure, "Equal-width bins, normalized within each actual class. Scores are uncalibrated model estimates.")
    return figure


def _fraud_summary(data: ChartData) -> Figure:
    figure = _figure(data, "Fraud detection summary", size=(11.5, 6.4), left=0.10, bottom=0.18)
    axes = figure.subplots()
    metrics = data.selected.metrics
    tp, fn, fp = (metrics[key] for key in ("true_positives", "false_negatives", "false_positives"))
    rows = [
        (1, "Actual fraud cases", tp + fn, fn, "Detected", "Missed"),
        (0, "Model alerts", tp + fp, fp, "Fraud cases", "Genuine transactions"),
    ]
    for position, title, total, errors, true_name, false_name in rows:
        axes.text(0, position + 0.35, f"{title} (n={total:,})", fontsize=13, weight="bold", va="bottom")
        if total == 0:
            axes.text(0, position, "No alerts at the frozen cutoff", va="center", color=MUTED)
            continue
        share = tp / total
        axes.barh(position, share, height=0.43, color=GREEN)
        axes.barh(position, 1 - share, left=share, height=0.43, color=RED)
        axes.text(0, position - 0.32, f"{true_name} {tp:,} ({share:.2%})", va="top", color=GREEN, fontsize=11)
        axes.text(1, position - 0.32, f"{false_name} {errors:,} ({1 - share:.2%})",
                  ha="right", va="top", color=RED, fontsize=11)
    axes.set(xlim=(0, 1), ylim=(-0.62, 1.60), xlabel="Share of the indicated group")
    axes.set_yticks([])
    axes.spines["left"].set_visible(False)
    axes.xaxis.set_major_formatter(PercentFormatter(1))
    axes.grid(axis="x", alpha=0.65)
    _note(figure, f"{len(data.labels):,} test transactions · {int(data.labels.sum()):,} labelled fraud ({data.prevalence:.4%}) · Frozen cutoff {data.selected.threshold:.10g}")
    return figure


def _write_offline_curves(data: ChartData, path: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=1, cols=2, subplot_titles=("Receiver operating characteristic", "Precision–recall"))
    dashes = {"-": "solid", "--": "dash", "-.": "dashdot", ":": "dot"}
    for model, color, style in _curve_styles(data):
        line = {"color": color, "dash": dashes[style], "width": 3 if model is data.selected else 2}
        figure.add_trace(go.Scatter(x=model.fpr, y=model.tpr, mode="lines", line=line, name=model.label,
                                    legendgroup=model.name, legendrank=0 if model is data.selected else 1,
                                    hovertemplate=(f"{model.label}<br>ROC-AUC {model.metrics['roc_auc']:.4f}"
                                                   "<br>FPR %{x:.3%}<br>TPR %{y:.3%}<extra></extra>")), row=1, col=1)
        figure.add_trace(go.Scatter(x=model.recall, y=model.precision, mode="lines", line=line, name=model.label,
                                    legendgroup=model.name, showlegend=False,
                                    hovertemplate=(f"{model.label}<br>AP {model.metrics['average_precision']:.4f}"
                                                   f"<br>Trapezoidal PR-AUC {model.metrics['trapezoidal_pr_auc']:.4f}"
                                                   "<br>Recall %{x:.3%}<br>Precision %{y:.3%}<extra></extra>")), row=1, col=2)
    figure.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line={"color": MUTED, "dash": "dot"}, row=1, col=1)
    figure.add_shape(type="line", x0=0, x1=1, y0=data.prevalence, y1=data.prevalence,
                     line={"color": MUTED, "dash": "dot"}, row=1, col=2)
    figure.add_annotation(text=f"No skill · prevalence {data.prevalence:.4%}", x=0.04, y=data.prevalence,
                          showarrow=False, yshift=14, xanchor="left", row=1, col=2)
    for column, x, y in [(1, "False-positive rate", "True-positive rate"), (2, "Recall", "Precision")]:
        figure.update_xaxes(title_text=x, range=[0, 1], gridcolor=GRID, row=1, col=column)
        figure.update_yaxes(title_text=y, range=[0, 1], gridcolor=GRID, row=1, col=column)
    figure.update_layout(template="plotly_white", font={"family": "Arial, sans-serif", "color": NAVY},
                         title={"text": "Held-out test evaluation curves", "subtitle": {
                             "text": f"{data.selected.label} selected in Phase 4 · Hover to inspect curve values"}},
                         legend={"orientation": "h", "y": -0.20, "groupclick": "togglegroup"},
                         height=620, margin={"l": 72, "r": 36, "t": 130, "b": 140})
    figure.write_html(path, include_plotlyjs=True, full_html=True, div_id="heldout-evaluation-curves",
                      config={"displaylogo": False, "responsive": True})


def _figures(data: ChartData) -> Iterator[tuple[str, Figure]]:
    yield "01_best_model_confusion_matrix.png", _confusion(data, normalized=False)
    yield "02_normalized_confusion_matrix.png", _confusion(data, normalized=True)
    yield "03_model_comparison.png", _model_comparison(data)
    yield "04_roc_curves.png", _roc(data)
    yield "05_precision_recall_curves.png", _pr(data)
    yield "06_precision_recall_f1_comparison.png", _grouped_bars(data, "Precision, recall and F1 by model", (
        ("precision", "Precision", BLUE), ("recall", "Recall", GREEN), ("f1", "F1", NAVY),
    ))
    yield "07_false_positive_false_negative_comparison.png", _grouped_bars(data, "False positives and missed fraud", (
        ("false_positives", "False positives", BLUE), ("false_negatives", "False negatives", RED),
    ), counts=True)
    yield "08_average_precision_comparison.png", _grouped_bars(data, "Average precision and trapezoidal PR-AUC", (
        ("average_precision", "Average precision", GREEN), ("trapezoidal_pr_auc", "Trapezoidal PR-AUC", NAVY),
    ), digits=4)
    yield "09_prediction_score_distribution.png", _score_distribution(data)
    yield "10_fraud_detection_summary.png", _fraud_summary(data)


def render_evaluation_charts(directory: Path = EVALUATION_DIR) -> list[Path]:
    """Export PNGs and an offline curve viewer using only Step 1 outputs."""
    try:
        data = load_chart_data(directory)
    except (KeyError, TypeError) as error:
        raise ValueError("Evaluation metadata is incomplete. Run python -m src.evaluate --test first.") from error
    output = directory / "charts"
    paths = []
    with mpl.rc_context(THEME), ExitStack() as pending:
        for filename, figure in _figures(data):
            destination = output / filename
            try:
                staged = pending.enter_context(_staged_path(destination))
                figure.savefig(staged, format="png", dpi=DPI, facecolor="white")
            finally:
                figure.clear()
                plt.close(figure)
            paths.append(destination)
        interactive = output / "roc_precision_recall_interactive.html"
        _write_offline_curves(data, pending.enter_context(_staged_path(interactive)))
        paths.append(interactive)
    return paths
