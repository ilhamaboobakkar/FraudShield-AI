"""Local inference with the finalized pipeline and its saved validation cutoff."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from re import fullmatch
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .model_utils import fraud_probabilities
from .preprocessing import DATASET_PATH, FEATURE_COLUMNS, validate_numeric_features

MODELS_DIR = DATASET_PATH.parents[1] / "models"
BEST_MODEL_FILE = "best_model.joblib"
MODEL_METADATA_FILE = "model_metadata.json"
CLASS_LABELS = {"0": "Genuine", "1": "Fraud"}
PREDICTION_LABELS = ["Predicted genuine", "Flagged for fraud review"]
SCORE_DEFINITION = "Uncalibrated model-estimated Class 1 score for review."


@dataclass(frozen=True)
class FraudPredictor:
    """Predict from the 30 anonymized features in their recorded order."""

    pipeline: Pipeline
    threshold: float

    def predict_one(self, features: Mapping[str, Any]) -> dict[str, float | int | str]:
        """Return a score, decision, and review label for one transaction."""
        if not isinstance(features, Mapping):
            raise ValueError("Provide one transaction as a mapping of feature names to numeric values.")
        values = {name: np.nan if value is None or value is pd.NA else value for name, value in features.items()}
        row = self.predict_batch(pd.DataFrame([values])).iloc[0]
        return {"fraud_score": float(row["fraud_score"]), "predicted_class": int(row["predicted_class"]),
                "label": str(row["label"])}

    def predict_batch(self, features: pd.DataFrame) -> pd.DataFrame:
        """Score rows in input order and preserve their DataFrame index."""
        if not isinstance(features, pd.DataFrame) or len(features) == 0:
            raise ValueError("Provide a DataFrame with at least one transaction.")
        if not features.columns.is_unique:
            raise ValueError("Feature names must be unique.")
        missing = [name for name in FEATURE_COLUMNS if name not in features.columns]
        extra_count = len(features.columns) - (len(FEATURE_COLUMNS) - len(missing))
        if missing or extra_count:
            missing_text = f" Missing features: {', '.join(missing)}." if missing else ""
            raise ValueError(f"Expected only the 30 documented transaction features.{missing_text} Extra columns: {extra_count}.")
        if tuple(features.columns) != FEATURE_COLUMNS:
            raise ValueError("Feature order must be Time, V1 through V28, then Amount.")
        validate_numeric_features(features)
        scores = fraud_probabilities(self.pipeline, features)
        classes = (scores >= self.threshold).astype(int)
        return pd.DataFrame({"fraud_score": scores, "predicted_class": classes,
                             "label": np.asarray(PREDICTION_LABELS)[classes]}, index=features.index)


def validate_model_metadata(metadata: dict[str, Any]) -> None:
    """Validate the stored scoring contract before opening the model artifact."""
    required = {
        "schema_version", "model_name", "algorithm", "model_version", "training_timestamp_utc", "feature_names",
        "expected_feature_count", "class_label_mapping", "classification_threshold", "validation_metrics",
        "training_dataset_fingerprint", "training_sample_counts", "preprocessing", "imbalance_strategy",
        "hyperparameters", "random_seed", "versions", "training_duration_seconds", "artifact", "artifact_sha256",
    }
    if not isinstance(metadata, dict) or required.difference(metadata):
        raise ValueError("Model metadata is missing required fields. Run python -m src.train --finalize.")
    if type(metadata["schema_version"]) is not int or metadata["schema_version"] != 1:
        raise ValueError("Unsupported model metadata schema version.")
    if (metadata["feature_names"] != list(FEATURE_COLUMNS)
            or metadata["expected_feature_count"] != len(FEATURE_COLUMNS)):
        raise ValueError("Model metadata feature names or order do not match the project's schema.")
    if metadata["class_label_mapping"] != CLASS_LABELS:
        raise ValueError("Model metadata must map classes 0 and 1 to Genuine and Fraud.")
    threshold = metadata["classification_threshold"]
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Model metadata threshold must be finite and between 0 and 1.")

    try:
        optimized = metadata["validation_metrics"]["optimized"]
        if optimized["threshold"] != threshold:
            raise ValueError("Model metadata threshold differs from the recorded validation threshold.")
        for key in ("accuracy", "precision", "recall", "f1", "f2", "roc_auc", "average_precision"):
            value = optimized[key]
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"Model metadata contains an invalid validation metric: {key}.")
        timestamp = datetime.fromisoformat(metadata["training_timestamp_utc"])
        if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0:
            raise ValueError("Model metadata training timestamp must be in UTC.")
        counts = metadata["training_sample_counts"]
        if (not all(type(counts[key]) is int and counts[key] > 0 for key in ("genuine", "fraud", "rows"))
                or counts["genuine"] + counts["fraud"] != counts["rows"]):
            raise ValueError("Model metadata has inconsistent training sample counts.")
    except (KeyError, TypeError) as error:
        raise ValueError("Model metadata contains incomplete validation or training information.") from error

    fit_seconds = metadata["training_duration_seconds"]
    if type(fit_seconds) not in (int, float) or not isfinite(fit_seconds) or fit_seconds < 0:
        raise ValueError("Model metadata training duration must be a finite, non-negative number.")
    if not isinstance(metadata["hyperparameters"], dict):
        raise ValueError("Model metadata hyperparameters must be an object.")
    if metadata["artifact"] != BEST_MODEL_FILE or any(
        not isinstance(metadata[key], str) or fullmatch(r"[0-9a-f]{64}", metadata[key]) is None
        for key in ("artifact_sha256", "training_dataset_fingerprint")
    ):
        raise ValueError("Model metadata contains an invalid artifact name or SHA-256 fingerprint.")


def predictor_from_artifact(artifact: bytes, metadata: dict[str, Any]) -> FraudPredictor:
    """Open bytes from a locally generated artifact after verifying metadata and checksum."""
    validate_model_metadata(metadata)
    if sha256(artifact).hexdigest() != metadata["artifact_sha256"]:
        raise ValueError("Best model checksum does not match model metadata. Run python -m src.train --finalize.")
    pipeline = joblib.load(BytesIO(artifact))
    if not isinstance(pipeline, Pipeline) or "classifier" not in pipeline.named_steps:
        raise ValueError("The artifact must contain a fitted preprocessing and classifier pipeline.")
    check_is_fitted(pipeline)
    classifier = pipeline.named_steps["classifier"]
    if (not callable(getattr(pipeline, "predict_proba", None))
            or tuple(getattr(pipeline, "feature_names_in_", ())) != FEATURE_COLUMNS
            or not np.array_equal(getattr(pipeline, "classes_", ()), [0, 1])
            or type(classifier).__name__ != metadata["algorithm"]
            or classifier.get_params(deep=False) != metadata["hyperparameters"]):
        raise ValueError("The fitted pipeline does not match the saved metadata.")
    return FraudPredictor(pipeline, float(metadata["classification_threshold"]))


def load_predictor(models_dir: Path = MODELS_DIR) -> FraudPredictor:
    """Load the trusted best-model and metadata files from a local model directory."""
    try:
        metadata = json.loads((models_dir / MODEL_METADATA_FILE).read_bytes())
        artifact = (models_dir / BEST_MODEL_FILE).read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError("Finalized model files are missing. Run python -m src.train --finalize.") from error
    return predictor_from_artifact(artifact, metadata)
