"""Verify development data and build the complete preprocessing/model pipeline."""

import json
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.pipeline import Pipeline

from .feature_preprocessing import _validate_split_schema, build_preprocessing_pipeline
from .model_config import build_classifier
from .preprocessing import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    PROCESSED_DIR,
    SPLIT_FRACTIONS,
    SPLIT_INDICES_FILE,
    SPLIT_REPORT_PATH,
    SPLIT_SEED,
    TransactionSplit,
    clean_transactions,
    validate_imputation_training_features,
)


@dataclass(frozen=True)
class TrainingData:
    """Validated development splits with fingerprints for the training record."""

    train: TransactionSplit
    validation: TransactionSplit
    provenance: dict[str, Any]


def build_training_pipeline(model: str, profile: str, *, jobs: int = 1) -> Pipeline:
    """Build an unfitted pipeline for the specified training profile."""
    return build_classifier_pipeline(build_classifier(model, profile, jobs=jobs))


def build_classifier_pipeline(classifier: ClassifierMixin) -> Pipeline:
    """Compose a fresh Phase 2 preprocessor with the given classifier."""
    return Pipeline([
        ("preprocessing", build_preprocessing_pipeline()),
        ("classifier", classifier),
    ])


def fraud_probabilities(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return the validated Class 1 probability for every feature row."""
    probabilities = pipeline.predict_proba(features)
    if (not np.array_equal(pipeline.classes_, [0, 1])
            or probabilities.shape != (len(features), 2)
            or not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
            or not np.allclose(probabilities.sum(axis=1), 1.0)):
        raise ValueError("The fitted pipeline did not produce valid probabilities for Classes 0 and 1.")
    return probabilities[:, 1]


def load_training_data(
    dataset_path: Path = DATASET_PATH,
    processed_dir: Path = PROCESSED_DIR,
    split_report_path: Path = SPLIT_REPORT_PATH,
) -> TrainingData:
    """Verify the Phase 2 artifacts and load only the training and validation bundles."""
    report_bytes = split_report_path.read_bytes()
    metadata = json.loads(report_bytes)
    try:
        source = metadata["source"]
        source_rows = source["rows"]
        seed = metadata["random_state"]
        columns = metadata["feature_columns"]
        target = metadata["target_column"]
        retained_rows = metadata["retained_rows"]
        fractions = metadata["target_fractions"]
        row_id_overlap = metadata["source_row_id_overlap"]
        crossing_groups = metadata["duplicates"]["crossing_groups"]
        split_counts = {name: metadata["splits"][name]["rows"] for name in SPLIT_FRACTIONS}
        expected_sha = source["sha256"]
    except (KeyError, TypeError) as error:
        raise ValueError("The Phase 2 split report is missing required integrity metadata.") from error
    if columns != list(FEATURE_COLUMNS) or target != "Class" or seed != SPLIT_SEED:
        raise ValueError("The Phase 2 report has an unexpected feature schema, target, or random seed.")
    if fractions != SPLIT_FRACTIONS or row_id_overlap != 0 or crossing_groups != 0:
        raise ValueError("The Phase 2 report must describe the expected split fractions and zero cross-split overlap.")
    if (not all(type(count) is int and count > 0 for count in (source_rows, retained_rows, *split_counts.values()))
            or sum(split_counts.values()) != retained_rows or retained_rows > source_rows):
        raise ValueError("The Phase 2 report contains inconsistent source or split row counts.")

    ids, indices_sha = _read_split_indices(processed_dir / SPLIT_INDICES_FILE, split_counts, source_rows)
    selected = np.sort(np.concatenate([ids["train"], ids["validation"]]))
    # The numeric Kaggle CSV has one transaction per line. Skip held-out rows
    # before pandas parses any feature or target value from the source.
    keep = np.zeros(source_rows + 1, dtype=bool)
    keep[0] = True
    keep[selected + 1] = True
    with dataset_path.open("rb") as stream:
        source_sha = file_digest(stream, "sha256").hexdigest()
        if source_sha != expected_sha:
            raise ValueError("The source CSV fingerprint differs from the Phase 2 split report.")
        stream.seek(0)
        source_data = pd.read_csv(stream, low_memory=False, skiprows=lambda row: row >= len(keep) or not keep[row])
    if len(source_data) != len(selected):
        raise ValueError("The source CSV did not return the expected training and validation rows.")
    source_data.index = selected
    source_data, _ = clean_transactions(source_data)
    if len(source_data) != len(selected):
        raise ValueError("The development indices point to source rows with invalid Class labels.")

    bundles: dict[str, TransactionSplit] = {}
    bundle_details = {}
    for name in ("train", "validation"):
        path = processed_dir / f"{name}.joblib"
        with path.open("rb") as stream:
            bundle_sha = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            bundle = joblib.load(stream)
        _validate_split_schema(name, bundle)
        if not np.array_equal(bundle["X"].index.to_numpy(), ids[name]):
            raise ValueError(f"The {name} bundle row IDs do not match the Phase 2 indices.")
        if name == "train":
            validate_imputation_training_features(bundle["X"])
        _verify_bundle_values(name, bundle, source_data.loc[ids[name]], metadata["splits"][name])
        bundles[name] = bundle
        bundle_details[name] = {
            "file": path.name,
            "sha256": bundle_sha,
            "rows": len(bundle["y"]),
            "genuine_rows": int(bundle["y"].eq(0).sum()),
            "fraud_rows": int(bundle["y"].eq(1).sum()),
        }

    combined_duplicates = int(source_data.loc[:, list(FEATURE_COLUMNS)].duplicated().sum())
    within_split_duplicates = sum(int(bundle["X"].duplicated().sum()) for bundle in bundles.values())
    if combined_duplicates != within_split_duplicates:
        raise ValueError("Identical feature rows cross the training and validation boundary.")

    return TrainingData(bundles["train"], bundles["validation"], {
        "source_file": dataset_path.name,
        "source_sha256": source_sha,
        "split_report_sha256": sha256(report_bytes).hexdigest(),
        "indices_sha256": indices_sha,
        "bundles": bundle_details,
    })


def _read_split_indices(
    path: Path, split_counts: dict[str, int], source_rows: int
) -> tuple[dict[str, np.ndarray], str]:
    with path.open("rb") as stream:
        fingerprint = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        try:
            archive = np.load(stream, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError("The Phase 2 split indices must be an NPZ archive.")
            with archive:
                indices = {name: archive[name] for name in split_counts}
        except (KeyError, BadZipFile, EOFError) as error:
            raise ValueError("The Phase 2 index archive is damaged or missing a partition.") from error

    for name, rows in indices.items():
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) != split_counts[name]
                or (rows < 0).any() or (rows >= source_rows).any()):
            raise ValueError(f"The {name} indices do not match the Phase 2 row count or source bounds.")
    combined = np.concatenate(list(indices.values()))
    if len(np.unique(combined)) != len(combined):
        raise ValueError("The Phase 2 indices contain duplicate or overlapping source row IDs.")
    return indices, fingerprint


def _verify_bundle_values(
    name: str, bundle: TransactionSplit, source_rows: pd.DataFrame, split_details: dict[str, Any]
) -> None:
    labels = bundle["y"]
    if set(labels.unique()) != {0, 1}:
        raise ValueError(f"The {name} split must contain both Class labels.")
    try:
        counts = split_details["class_distribution"]
        expected = (counts["genuine"]["count"], counts["fraudulent"]["count"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"The Phase 2 report is missing {name} class counts.") from error
    if (int(labels.eq(0).sum()), int(labels.eq(1).sum())) != expected:
        raise ValueError(f"The {name} Class counts do not match the Phase 2 report.")
    try:
        pd.testing.assert_frame_equal(
            bundle["X"], source_rows.loc[:, list(FEATURE_COLUMNS)], check_dtype=False, check_exact=True, check_names=False
        )
        pd.testing.assert_series_equal(labels, source_rows["Class"], check_dtype=False, check_exact=True, check_names=False)
    except AssertionError as error:
        raise ValueError(f"The {name} bundle feature values or labels differ from the source CSV.") from error
