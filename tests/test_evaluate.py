"""Audit the held-out evaluation contract on deterministic, local fixtures."""

import json
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ResamplingPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import evaluate_test_scores
from src.finalize import finalize_model
from src.heldout_evaluation import PREDICTION_COLUMNS, run_test_evaluation
from src.predict import load_predictor
from src.preprocessing import FEATURE_COLUMNS, write_splits
from src.smote_training import AdaptiveSMOTE
from src.train import run_training
from src.tuning import run_tuning


@pytest.fixture(scope="module")
def fitted_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("heldout_audit")
    positions = np.arange(180, dtype=float)
    frame = pd.DataFrame({key: np.sin(positions + offset) for offset, key in enumerate(FEATURE_COLUMNS)})
    frame["Time"] = positions
    frame["Class"] = (positions % 30 == 0).astype(int)
    paths = {
        "dataset_path": root / "fixture.csv", "processed_dir": root / "processed",
        "split_report_path": root / "split_report.json", "models_dir": root / "models",
        "training_dir": root / "training",
    }
    frame.to_csv(paths["dataset_path"], index=False)
    write_splits(paths["dataset_path"], paths["processed_dir"], paths["split_report_path"])
    run_training("logistic", "fast", **paths)
    run_training("smote", "fast", **paths)
    run_tuning("fast", jobs=1, **paths)
    finalize_model(**paths)
    return paths


def test_binary_metrics_count_fraud_as_positive_and_use_score_rankings() -> None:
    metrics, classes = evaluate_test_scores(
        [0, 0, 1, 1], [0.1, 0.5, 0.6, 0.4], threshold=0.5, prediction_time_seconds=0.01
    )
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert [metrics[key] for key in ("accuracy", "precision", "recall", "f1", "f2")] == [0.5] * 5
    # ROC-AUC for those thresholded labels would be 0.5.
    assert metrics["roc_auc"] == 0.75
    assert metrics["average_precision"] == pytest.approx(5 / 6)
    assert metrics["trapezoidal_pr_auc"] == pytest.approx(19 / 24)
    assert classes["Fraud"]["support"] == 2


def test_threshold_is_inclusive_at_the_exact_cutoff() -> None:
    labels = [0, 0, 1, 1, 1]
    scores = [np.nextafter(0.5, 0), 0.49, 0.5, 0.6, np.nextafter(0.5, 0)]
    metrics, _ = evaluate_test_scores(labels, scores, threshold=0.5, prediction_time_seconds=0)
    assert metrics["confusion_matrix"] == [[2, 0], [1, 2]]
    assert metrics["precision"] == 1
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(4 / 5)
    assert metrics["f2"] == pytest.approx(5 / 7)


def test_zero_predicted_positives_produce_defined_metrics() -> None:
    with catch_warnings(record=True) as warnings:
        simplefilter("always")
        metrics, classes = evaluate_test_scores([0, 1], [0.2, 0.3], threshold=0.9, prediction_time_seconds=0)
    assert not warnings
    assert metrics["confusion_matrix"] == [[1, 0], [1, 0]]
    assert all(metrics[key] == 0 for key in ("precision", "recall", "f1", "f2"))
    assert classes["Fraud"]["precision"] == 0


@pytest.mark.parametrize(
    ("labels", "scores", "threshold", "message"),
    [
        ([0, 1], [0.2], 0.5, "aligned"),
        ([0, 2], [0.2, 0.3], 0.5, "both labels"),
        ([0, 1], [0.2, float("inf")], 0.5, "finite numeric"),
        ([0, 1], [0.2, 1.1], 0.5, "between 0 and 1"),
        ([0, 1], [0.2, 0.3], 1.1, "threshold"),
    ],
)
def test_evaluation_rejects_invalid_inputs(labels, scores, threshold: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_test_scores(labels, scores, threshold=threshold, prediction_time_seconds=0)


def test_evaluation_exports_complete_outputs_with_all_fitting_disabled(
    fitted_artifacts: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("A fitting, tuning, or resampling method ran during held-out inference.")

    for owner, method in (
        (Pipeline, "fit"), (Pipeline, "fit_transform"), (ResamplingPipeline, "fit"),
        (ResamplingPipeline, "fit_resample"), (ColumnTransformer, "fit"), (ColumnTransformer, "fit_transform"),
        (SimpleImputer, "fit"), (StandardScaler, "fit"), (AdaptiveSMOTE, "fit_resample"),
        (SMOTE, "fit_resample"), (RandomizedSearchCV, "fit"),
    ):
        monkeypatch.setattr(owner, method, forbidden)

    result = run_test_evaluation(evaluation_dir=tmp_path, **fitted_artifacts)
    manifest = json.loads((tmp_path / "evaluation_metadata.json").read_bytes())
    assert result["status"] == "completed" and not result["cache_used"]
    assert "smote_logistic_regression" in result["models"]
    assert set(manifest["output_sha256"]) == {
        "test_metrics.json", "model_comparison.csv", "classification_report.csv",
        "confusion_matrix.csv", "test_predictions.csv",
    }
    for name, digest in manifest["output_sha256"].items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    predictions = pd.read_csv(tmp_path / "test_predictions.csv", float_precision="round_trip")
    assert tuple(predictions.columns) == PREDICTION_COLUMNS
    assert predictions.groupby("model").size().eq(result["test_dataset"]["rows"]).all()
    for name, details in result["models"].items():
        rows = predictions.loc[predictions["model"].eq(name)]
        np.testing.assert_array_equal(rows["predicted_label"], rows["fraud_score"] >= details["threshold"])


def test_evaluation_rejects_a_corrupt_model_artifact(fitted_artifacts: dict[str, Path], tmp_path: Path) -> None:
    models = tmp_path / "models"
    copytree(fitted_artifacts["models_dir"], models)
    with (models / "best_model.joblib").open("ab") as stream:
        stream.write(b"fixture corruption")
    paths = {**fitted_artifacts, "models_dir": models}
    with pytest.raises(ValueError, match="artifact checksum"):
        run_test_evaluation(evaluation_dir=tmp_path / "evaluation", **paths)
    assert not (tmp_path / "evaluation").exists()


def test_evaluation_rejects_a_changed_source_fingerprint(fitted_artifacts: dict[str, Path], tmp_path: Path) -> None:
    changed = tmp_path / fitted_artifacts["dataset_path"].name
    changed.write_bytes(fitted_artifacts["dataset_path"].read_bytes() + b"\n")
    paths = {**fitted_artifacts, "dataset_path": changed}
    with pytest.raises(ValueError, match="fingerprints differ"):
        run_test_evaluation(evaluation_dir=tmp_path / "evaluation", **paths)
    assert not (tmp_path / "evaluation").exists()


def test_missing_model_files_raise_an_explicit_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Finalized model files are missing"):
        load_predictor(tmp_path)
