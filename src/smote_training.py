"""Training-only SMOTE, class balance reporting, and reference comparisons."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin

from .feature_preprocessing import build_preprocessing_pipeline
from .model_config import LOGISTIC_EXPERIMENTS
from .preprocessing import SPLIT_SEED


def _class_counts(labels: pd.Series) -> dict[str, int]:
    values = pd.Series(labels)
    return {"genuine": int(values.eq(0).sum()), "fraud": int(values.eq(1).sum())}


class AdaptiveSMOTE(BaseEstimator):
    """Set the neighbor count and record observed counts for each training fit."""

    def __init__(self, *, sampling_strategy: float = 0.1, random_state: int = SPLIT_SEED, k_neighbors: int = 5):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.k_neighbors = k_neighbors

    def fit_resample(self, features: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
        if not 0 < self.sampling_strategy <= 1:
            raise ValueError("The SMOTE minority-to-majority target ratio must be in (0, 1].")
        if type(self.k_neighbors) is not int or self.k_neighbors < 1:
            raise ValueError("SMOTE k_neighbors must be a positive integer.")

        before = _class_counts(labels)
        minority = min(before.values())
        majority = max(before.values())
        if minority == 0 or sum(before.values()) != len(labels):
            raise ValueError("SMOTE requires both Class labels 0 and 1 in the training rows.")

        effective_neighbors = None
        resampled_features, resampled_labels = features, labels
        # Match SMOTE's integer sample count and skip folds already at the target.
        if int(majority * self.sampling_strategy - minority) > 0:
            if minority < 2:
                raise ValueError("SMOTE needs at least two minority training rows to synthesize new samples.")
            effective_neighbors = min(self.k_neighbors, minority - 1)
            sampler = SMOTE(
                random_state=self.random_state, sampling_strategy=self.sampling_strategy, k_neighbors=effective_neighbors
            )
            resampled_features, resampled_labels = sampler.fit_resample(features, labels)

        after = _class_counts(resampled_labels)
        self.resampling_report_ = {
            "split": "train",
            "before": before,
            "after": after,
            "synthetic_rows": len(resampled_labels) - len(labels),
            "sampling_strategy": self.sampling_strategy,
            "sampling_strategy_meaning": (
                "Target minority-to-majority count ratio after resampling. A value of 0.1 targets "
                "one minority row per ten majority rows, subject to integer rounding."
            ),
            "minority_to_majority_ratio_before": minority / majority,
            "minority_to_majority_ratio_after": min(after.values()) / max(after.values()),
            "configured_k_neighbors": self.k_neighbors,
            "effective_k_neighbors": effective_neighbors,
            "status": "applied" if effective_neighbors is not None else "no_synthetic_rows_needed",
        }
        return resampled_features, resampled_labels


def build_smote_pipeline(classifier: ClassifierMixin) -> Pipeline:
    """Resample after fitting preprocessing, exclusively during pipeline fit."""
    preprocessing = build_preprocessing_pipeline()
    # imblearn rejects nested Pipelines as intermediate steps.
    return Pipeline([
        *preprocessing.steps,
        ("smote", AdaptiveSMOTE()),
        ("classifier", classifier),
    ])


def load_logistic_reference_metrics(path: Path, provenance: dict[str, Any], threshold: float) -> dict[str, Any]:
    """Use existing validation metrics only when their input fingerprints agree."""
    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise ValueError("Run the logistic comparison before SMOTE to create the baseline validation report.") from error

    reference = json.loads(content)
    if (not isinstance(reference, dict) or reference.get("data") != provenance or reference.get("evaluation_split") != "validation"
            or reference.get("threshold") != threshold or reference.get("status") != "completed"):
        raise ValueError("The saved Logistic Regression report must match the verified splits and validation threshold.")
    try:
        metrics = {name: reference["models"][name]["validation_metrics"] for name in LOGISTIC_EXPERIMENTS}
    except (KeyError, TypeError) as error:
        raise ValueError("The Logistic Regression report is missing the standard or class-weighted validation metrics.") from error
    return {"reference_report": path.name, "reference_report_sha256": sha256(content).hexdigest(), "metrics": metrics}


def save_class_balance_chart(resampling: dict[str, Any], path: Path) -> None:
    """Plot the actual fraud share before and after training resampling."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    counts = [resampling["before"], resampling["after"]]
    totals = [sum(group.values()) for group in counts]
    shares = [group["fraud"] / total for group, total in zip(counts, totals, strict=True)]
    figure = Figure(figsize=(8.4, 5.2), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    bars = axes.bar(["Original training rows", "After SMOTE"], shares, width=0.45, color=["#24649A", "#A93D53"])
    annotations = [
        f"{share:.2%}\n{group['fraud']:,} of {total:,} rows"
        for group, total, share in zip(counts, totals, shares, strict=True)
    ]
    axes.bar_label(bars, labels=annotations, padding=8, fontsize=11)
    axes.set_ylim(0, max(shares) * 1.30)
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes.set_ylabel("Fraud share of training rows", fontsize=11)
    axes.set_title("Training class balance before and after SMOTE", loc="left", color="#172F49", fontsize=16, pad=14)
    axes.set_axisbelow(True)
    axes.grid(axis="y", alpha=0.23)
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=220, format="png")
