"""Compare candidate decision thresholds using validation data."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .evaluate import evaluate_binary_scores

DEFAULT_THRESHOLD = 0.5


def analyze_thresholds(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Sweep all score cutoffs and select the highest threshold tied for maximum F1."""
    if labels.ndim != 1 or scores.shape != labels.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Threshold analysis needs aligned, one-dimensional scores and both validation classes.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Validation scores must be finite and between 0 and 1.")

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final PR point represents no predicted positives and has no threshold.
    precision, recall = precision[:-1], recall[:-1]
    fraud_count = np.count_nonzero(labels)
    predicted_fraud = len(scores) - np.searchsorted(np.sort(scores), thresholds)
    true_positives = np.rint(recall * fraud_count).astype(np.intp)
    # Counts make equal F1 values compare exactly even when precision and recall differ.
    f1 = 2 * true_positives / (fraud_count + predicted_fraud)
    best = len(f1) - 1 - int(np.argmax(f1[::-1]))
    curve = pd.DataFrame({
        "operating_point": "curve",
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": 5 * true_positives / (4 * fraud_count + predicted_fraud),
        "predicted_fraud": predicted_fraud,
    })
    summary = {}
    for decision, threshold in [("default", DEFAULT_THRESHOLD), ("optimized", float(thresholds[best]))]:
        metrics = evaluate_binary_scores(labels, scores, threshold=threshold)
        (_, false_positives), (_, true_positives) = metrics["confusion_matrix"]
        metrics["predicted_fraud"] = true_positives + false_positives
        metrics["f2"] = 5 * true_positives / (4 * fraud_count + metrics["predicted_fraud"])
        metrics["threshold"] = threshold
        summary[decision] = metrics

    selected = pd.DataFrame([
        {"operating_point": name, **{key: value for key, value in metrics.items() if key in curve.columns}}
        for name, metrics in summary.items()
    ])
    return pd.concat([selected, curve], ignore_index=True)[curve.columns], summary


def save_threshold_chart(comparison: pd.DataFrame, analysis: pd.DataFrame, path: Path) -> None:
    """Show the F1 comparison and the winning candidate's validation PR curve."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 5.7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    bars, pr = figure.subplots(ncols=2, gridspec_kw={"width_ratios": [1.1, 1]})
    names = comparison["model"].str.replace("_", " ").str.title().str.replace("Smote", "SMOTE")
    rows = np.arange(len(names))
    bars.barh(rows - 0.18, comparison["default_f1"], height=0.33, label="Threshold 0.5", color="#406C91")
    bars.barh(rows + 0.18, comparison["optimized_f1"], height=0.33, label="Maximum validation F1", color="#A93D53")
    bars.set_yticks(rows, labels=names)
    bars.invert_yaxis()
    bars.set(xlim=(0, 1), xlabel="F1-score", title="F1 before and after threshold selection")
    bars.set_axisbelow(True)
    bars.grid(axis="x", alpha=0.22)
    bars.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncols=2, fontsize=9, frameon=False)

    winner = comparison.iloc[0]["model"]
    candidate = analysis[analysis["model"].eq(winner)]
    curve = candidate[candidate["operating_point"].eq("curve")]
    pr.step(np.r_[curve["recall"], 0], np.r_[curve["precision"], 1], where="post", color="#172F49")
    for decision, color, marker in [("default", "#406C91", "o"), ("optimized", "#A93D53", "D")]:
        point = candidate[candidate["operating_point"].eq(decision)].iloc[0]
        pr.scatter(point["recall"], point["precision"], color=color, marker=marker, s=65,
                   label=f"{decision.title()} cutoff {point['threshold']:.4g}", zorder=3, clip_on=False)
    pr.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision", title=f"{names.iloc[0]} on validation")
    pr.grid(alpha=0.22)
    pr.legend(loc="lower left", frameon=False)
    figure.suptitle("Validation threshold optimization", fontsize=17, color="#172F49")
    figure.savefig(path, dpi=220, format="png")
