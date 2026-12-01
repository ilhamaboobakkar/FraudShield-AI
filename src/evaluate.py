"""Metrics for binary fraud scores on a caller-supplied partition."""

import argparse
import logging
from collections.abc import Sequence
from pickle import UnpicklingError
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary_scores(
    labels: ArrayLike, scores: ArrayLike, *, threshold: float = 0.5
) -> dict[str, float | list[list[int]]]:
    """Use Class 1 as fraud, with predicted fraud at or above the threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("The classification threshold must be between 0 and 1.")
    predictions = np.asarray(scores) >= threshold
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def evaluate_test_scores(
    labels: ArrayLike, scores: ArrayLike, *, threshold: float, prediction_time_seconds: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calculate full binary test metrics with Class 1 as the positive class."""
    actual, values = np.asarray(labels), np.asarray(scores)
    if (actual.ndim != 1 or actual.shape != values.shape or actual.dtype.kind not in "iuf"
            or set(np.unique(actual)) != {0, 1}):
        raise ValueError("Test metrics require aligned, one-dimensional scores and both labels 0 and 1.")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Test scores must be finite numeric values between 0 and 1.")
    if not np.isfinite(prediction_time_seconds) or prediction_time_seconds < 0:
        raise ValueError("Prediction execution time must be a finite, non-negative number.")

    metrics = evaluate_binary_scores(actual, values, threshold=threshold)
    predicted = (values >= threshold).astype(int)
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    precision, recall, _ = precision_recall_curve(actual, values, pos_label=1)
    metrics.update({
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "specificity": tn / (tn + fp),
        "f2": float(fbeta_score(actual, predicted, beta=2, pos_label=1, zero_division=0)),
        "trapezoidal_pr_auc": float(auc(recall, precision)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(actual, predicted)),
        "true_negatives": tn, "false_positives": fp, "false_negatives": fn, "true_positives": tp,
        "false_positive_rate": fp / (tn + fp), "false_negative_rate": fn / (fn + tp),
        "prediction_time_seconds": float(prediction_time_seconds),
    })
    details = classification_report(actual, predicted, labels=[0, 1], target_names=["Genuine", "Fraud"],
                                    output_dict=True, zero_division=0)
    return metrics, details


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate frozen models or chart the cached held-out results.")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--test", action="store_true", help="Run the held-out test evaluation.")
    actions.add_argument("--charts", action="store_true", help="Render charts from the cached test evaluation.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        if args.charts:
            from .evaluation_charts import render_evaluation_charts

            for path in render_evaluation_charts():
                print(path)
        else:
            from .heldout_evaluation import run_test_evaluation

            run_test_evaluation()
    except (ValueError, OSError, EOFError, UnpicklingError) as error:
        action = "Chart generation" if args.charts else "Test evaluation"
        logging.getLogger(__name__).error("%s failed. %s", action, error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
