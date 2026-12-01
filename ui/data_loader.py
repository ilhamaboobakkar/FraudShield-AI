"""Load small local reports and cache the verified inference pipeline by content."""

import json
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
from typing import Any

import pandas as pd
import streamlit as st

from src.predict import BEST_MODEL_FILE, MODEL_METADATA_FILE, FraudPredictor, predictor_from_artifact

from .theme import PROJECT_ROOT

EDA_DIR = PROJECT_ROOT / "outputs" / "eda"
EVALUATION_DIR = PROJECT_ROOT / "outputs" / "evaluation"
TRAINING_DIR = PROJECT_ROOT / "outputs" / "training"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACT_ERRORS = (OSError, ValueError, EOFError, UnpicklingError, ImportError)
METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score",
    "average_precision": "Average precision",
}
MODEL_NAMES = {
    "weighted_random_forest": "Class-weighted Random Forest", "random_forest": "Standard Random Forest",
    "tuned_random_forest": "Tuned Random Forest", "logistic_regression": "Standard Logistic Regression",
    "weighted_logistic_regression": "Class-weighted Logistic Regression",
    "smote_logistic_regression": "SMOTE Logistic Regression",
}


@dataclass(frozen=True)
class DatasetSummary:
    rows: int
    genuine: int
    fraud: int

    @property
    def fraud_share(self) -> float:
        return self.fraud / self.rows


@dataclass(frozen=True)
class TestSummary:
    model: str
    rows: int
    threshold: float
    artifact_sha256: str
    metrics: dict[str, float]


@dataclass(frozen=True)
class ModelSummary:
    predictor: FraudPredictor
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DemoTransaction:
    id: str
    source_row_id: int
    source_label: int
    features: dict[str, float]


@st.cache_data(show_spinner=False, max_entries=16)
def _json_report(filename: str, payload: bytes) -> dict[str, Any]:
    report = json.loads(payload)
    if not isinstance(report, dict):
        raise ValueError(f"{filename} must contain a JSON object.")
    return report


@st.cache_data(show_spinner=False, max_entries=40)
def _read_report_file(path: Path, revision: tuple[int, int, int, int]) -> bytes:
    return path.read_bytes()


def _file_revision(path: Path) -> tuple[int, int, int, int]:
    version = path.stat()
    return version.st_mtime_ns, version.st_ctime_ns, version.st_size, version.st_ino


def load_report_file(path: Path) -> bytes:
    return _read_report_file(path, _file_revision(path))


def load_json_report(path: Path) -> dict[str, Any]:
    return _json_report(path.name, load_report_file(path))


@st.cache_data(show_spinner=False, max_entries=8)
def _csv_report(payload: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(payload), float_precision="round_trip")


def load_csv_report(path: Path) -> pd.DataFrame:
    return _csv_report(load_report_file(path))


@st.cache_resource(show_spinner=False, max_entries=2)
def _cached_predictor(artifact: Path, revision: tuple[int, int, int, int], metadata: bytes) -> FraudPredictor:
    # Checksum validation still runs before deserialization on every cache miss.
    return predictor_from_artifact(artifact.read_bytes(), _json_report(MODEL_METADATA_FILE, metadata))


def load_model() -> ModelSummary:
    metadata = load_report_file(MODELS_DIR / MODEL_METADATA_FILE)
    artifact = MODELS_DIR / BEST_MODEL_FILE
    return ModelSummary(_cached_predictor(artifact, _file_revision(artifact), metadata),
                        _json_report(MODEL_METADATA_FILE, metadata))


def load_demo_transactions(metadata: dict[str, Any]) -> list[DemoTransaction]:
    report = load_json_report(PROJECT_ROOT / "assets" / "demo_transactions.json")
    order = metadata["feature_names"]
    if (report.get("source_partition") != "train" or report.get("feature_names") != order
            or report.get("training_split_sha256") != metadata.get("training_split_fingerprint")
            or report.get("model_artifact_sha256") != metadata["artifact_sha256"]
            or report.get("classification_threshold") != metadata["classification_threshold"]):
        raise ValueError("The demo file does not match the current training split and model.")
    try:
        samples = [DemoTransaction(item["id"], item["source_row_id"], item["source_label"], item["features"])
                   for item in report["samples"]]
        if [sample.id for sample in samples] != ["genuine", "fraud", "near_threshold"]:
            raise ValueError("The demo file is missing its three expected examples.")
        for sample in samples:
            if (type(sample.source_row_id) is not int or sample.source_row_id < 0
                    or type(sample.source_label) is not int or sample.source_label not in (0, 1)
                    or list(sample.features) != order
                    or any(type(value) not in (int, float) or not isfinite(value) for value in sample.features.values())
                    or sample.features["Time"] < 0 or sample.features["Amount"] < 0):
                raise ValueError("The demo file contains an invalid label or feature row.")
        if ([samples[0].source_label, samples[1].source_label] != [0, 1]
                or len({sample.source_row_id for sample in samples}) != len(samples)):
            raise ValueError("The demo file must contain distinct genuine, fraud, and near-cutoff rows.")
    except (KeyError, TypeError) as error:
        raise ValueError("The demo file is missing required source or feature details.") from error
    return samples


def load_dataset() -> DatasetSummary:
    report = load_json_report(EDA_DIR / "eda_statistics.json")
    try:
        counts = report["source_dataset"]["class_distribution"]
        dataset = DatasetSummary(counts["rows"], counts["genuine_count"], counts["fraudulent_count"])
    except (KeyError, TypeError) as error:
        raise ValueError("The EDA report is missing its historical class counts.") from error
    if (any(type(count) is not int or count < 0 for count in (dataset.rows, dataset.genuine, dataset.fraud))
            or not dataset.rows or dataset.rows != dataset.genuine + dataset.fraud):
        raise ValueError("The historical dataset counts are inconsistent.")
    return dataset


def load_test_summary() -> TestSummary:
    report = load_json_report(EVALUATION_DIR / "test_metrics.json")
    try:
        model = report["selected_model"]
        details = report["models"][model]
        rows = report["test_dataset"]["rows"]
        threshold = details["threshold"]
        artifact_sha = details["artifact_sha256"]
        metrics = {key: details["metrics"][key] for key in METRICS}
        complete = report["status"] == "completed" and report["evaluation_split"] == "test" and details["selected"] is True
    except (KeyError, TypeError) as error:
        raise ValueError("The test report is missing the selected model or its held-out metrics.") from error
    if (not complete or type(rows) is not int or rows <= 0 or not isinstance(model, str)
            or not isinstance(artifact_sha, str) or len(artifact_sha) != 64
            or any(type(value) not in (float, int) or not isfinite(value) or not 0 <= value <= 1
                   for value in (*metrics.values(), threshold))):
        raise ValueError("The selected model’s held-out metrics or cutoff are invalid.")
    return TestSummary(model, rows, threshold, artifact_sha, metrics)


def load_model_comparison() -> pd.DataFrame:
    table = load_csv_report(EVALUATION_DIR / "model_comparison.csv")
    fields = ["model", "selected", *METRICS]
    if table.empty or not set(fields).issubset(table.columns):
        raise ValueError("The model comparison report is missing evaluation columns.")
    return table.loc[:, fields]


def load_partition_counts() -> pd.DataFrame:
    table = load_csv_report(EDA_DIR / "class_distribution.csv")
    fields = ["partition", "label", "count", "percentage"]
    if table.empty or not set(fields).issubset(table.columns):
        raise ValueError("The EDA distribution report is missing class counts.")
    return table.loc[:, fields]
