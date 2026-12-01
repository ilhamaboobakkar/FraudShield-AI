"""Finalized pipeline integrity and single/batch inference contract."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.finalize import finalize_model
from src.predict import BEST_MODEL_FILE, MODEL_METADATA_FILE, load_predictor, predictor_from_artifact, validate_model_metadata
from src.preprocessing import FEATURE_COLUMNS, write_splits
from src.train import run_training
from src.tuning import run_tuning


@pytest.fixture(scope="module")
def finalized(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Path], pd.DataFrame]:
    root = tmp_path_factory.mktemp("finalized_model")
    positions = np.linspace(0, 10, 120)
    frame = pd.DataFrame({name: np.cos(positions + index) for index, name in enumerate(FEATURE_COLUMNS)})
    frame["Class"] = (np.arange(len(frame)) % 5 == 0).astype(int)
    paths = {"dataset_path": root / "transactions.csv", "processed_dir": root / "processed",
             "split_report_path": root / "split_report.json", "models_dir": root / "models",
             "training_dir": root / "training"}
    frame.to_csv(paths["dataset_path"], index=False)
    write_splits(paths["dataset_path"], paths["processed_dir"], paths["split_report_path"])
    run_training("logistic", "fast", **paths)
    run_tuning("fast", jobs=1, **paths)
    finalize_model(**paths)
    validation = joblib.load(paths["processed_dir"] / "validation.joblib")
    return paths, validation["X"]


def _metadata(models: Path) -> dict:
    return json.loads((models / MODEL_METADATA_FILE).read_text(encoding="utf-8"))


def test_finalization_reproduces_selection_without_fitting(finalized, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, _ = finalized
    models = paths["models_dir"]
    metadata = _metadata(models)
    best = (models / BEST_MODEL_FILE).read_bytes()

    def refuse_fit(*args, **kwargs):
        pytest.fail("Finalization must reuse the fitted pipeline.")

    monkeypatch.setattr(Pipeline, "fit", refuse_fit)
    report = finalize_model(check_only=True, **paths)
    assert report["selection"]["model"] == metadata["model_name"]
    assert report["selection"]["threshold"] == metadata["classification_threshold"]
    assert best == (models / metadata["source_artifact"]).read_bytes()
    assert best == (models / BEST_MODEL_FILE).read_bytes()
    assert _metadata(models) == metadata


def test_single_batch_and_reload_are_reproducible(finalized) -> None:
    paths, features = finalized
    predictor = load_predictor(paths["models_dir"])
    X = features.iloc[:6].copy()
    first = predictor.predict_batch(X)
    second = load_predictor(paths["models_dir"]).predict_batch(X)

    pd.testing.assert_frame_equal(first, second)
    assert first.index.equals(X.index)
    assert first.columns.tolist() == ["fraud_score", "predicted_class", "label"]
    assert first["fraud_score"].between(0, 1).all()
    assert set(first["label"]).issubset({"Predicted genuine", "Flagged for fraud review"})
    single = predictor.predict_one(X.iloc[0].to_dict())
    assert single["fraud_score"] == pytest.approx(first.iloc[0]["fraud_score"])
    assert single["predicted_class"] == first.iloc[0]["predicted_class"]
    assert single["label"] == first.iloc[0]["label"]
    assert features.iloc[:6].equals(X)


def test_predictions_use_saved_cutoff_and_allow_numeric_missing_values(finalized) -> None:
    paths, features = finalized
    models = paths["models_dir"]
    metadata = _metadata(models)
    predictor = load_predictor(models)
    batch = predictor.predict_batch(features)
    threshold = metadata["classification_threshold"]
    np.testing.assert_array_equal(batch["predicted_class"], batch["fraud_score"] >= threshold)
    assert predictor.threshold == threshold

    row = features.iloc[0].to_dict()
    row["Amount"] = None
    assert 0 <= predictor.predict_one(row)["fraud_score"] <= 1


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: frame.drop(columns="V1"), "Missing features: V1"),
        (lambda frame: frame[frame.columns[::-1]], "Feature order"),
        (lambda frame: frame.assign(Amount="12.34"), "real numeric"),
        (lambda frame: frame.assign(Time=True), "real numeric"),
        (lambda frame: frame.assign(Amount=np.inf), "infinite"),
        (lambda frame: frame.assign(extra="unrelated"), "Extra columns: 1"),
        (lambda frame: frame.rename(columns={"V2": "V1"}), "unique"),
        (lambda frame: frame.iloc[:0], "at least one transaction"),
    ],
)
def test_reject_invalid_batch_inputs(finalized, mutate, message: str) -> None:
    paths, features = finalized
    predictor = load_predictor(paths["models_dir"])
    with pytest.raises(ValueError, match=message):
        predictor.predict_batch(mutate(features.iloc[:2]))


def test_reject_invalid_single_input(finalized) -> None:
    paths, _ = finalized
    predictor = load_predictor(paths["models_dir"])
    with pytest.raises(ValueError, match="mapping"):
        predictor.predict_one([0.0] * len(FEATURE_COLUMNS))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("schema_version", 2, "schema version"),
        ("feature_names", list(reversed(FEATURE_COLUMNS)), "feature names or order"),
        ("classification_threshold", float("nan"), "threshold must be finite"),
        ("artifact_sha256", "invalid", "SHA-256"),
        ("class_label_mapping", {"1": "Genuine"}, "map classes"),
    ],
)
def test_model_metadata_validation(finalized, key: str, value, message: str) -> None:
    paths, _ = finalized
    metadata = _metadata(paths["models_dir"])
    metadata[key] = value
    with pytest.raises(ValueError, match=message):
        validate_model_metadata(metadata)


def test_checksum_is_verified_before_deserialization(finalized, monkeypatch: pytest.MonkeyPatch) -> None:
    paths, _ = finalized
    metadata = _metadata(paths["models_dir"])

    def refuse_load(*args, **kwargs):
        pytest.fail("An artifact with the wrong checksum must never be deserialized.")

    monkeypatch.setattr(joblib, "load", refuse_load)
    with pytest.raises(ValueError, match="checksum"):
        predictor_from_artifact(b"corrupt artifact", metadata)


def test_missing_model_returns_an_explicit_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="--finalize"):
        load_predictor(tmp_path)
