"""Tests for training-only resampling and the saved SMOTE experiments."""

import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline

from src.evaluate import evaluate_binary_scores
from src.model_utils import load_training_data
from src.preprocessing import FEATURE_COLUMNS, write_splits
from src.smote_training import AdaptiveSMOTE, load_logistic_reference_metrics
from src.train import run_training


@pytest.fixture
def imbalanced_split_paths(tmp_path: Path) -> dict[str, Path]:
    positions = np.arange(180, dtype=float)
    frame = pd.DataFrame({column: np.sin(positions + offset) for offset, column in enumerate(FEATURE_COLUMNS)})
    frame["Time"] = positions
    frame["Class"] = (positions % 30 == 0).astype(int)
    frame.loc[::17, ["V1", "Amount"]] = np.nan

    source = tmp_path / "transactions.csv"
    processed = tmp_path / "processed"
    report = tmp_path / "split_report.json"
    frame.to_csv(source, index=False)
    write_splits(source, processed, report)
    return {"dataset_path": source, "processed_dir": processed, "split_report_path": report}


def test_smote_lowers_neighbors_when_only_two_minority_rows_exist() -> None:
    features = pd.DataFrame({"feature": np.arange(42, dtype=float)})
    labels = pd.Series([0] * 40 + [1] * 2)
    sampler = AdaptiveSMOTE()

    _, resampled_labels = sampler.fit_resample(features, labels)

    assert sampler.k_neighbors == 5
    assert sampler.resampling_report_["effective_k_neighbors"] == 1
    assert sampler.resampling_report_["after"] == {"genuine": 40, "fraud": 4}
    assert resampled_labels.value_counts().to_dict() == {0: 40, 1: 4}


def test_smote_skips_sampling_when_target_is_met() -> None:
    features = pd.DataFrame({"feature": np.arange(22, dtype=float)})
    labels = pd.Series([0] * 20 + [1] * 2)
    sampler = AdaptiveSMOTE()
    result_features, result_labels = sampler.fit_resample(features, labels)

    pd.testing.assert_frame_equal(result_features, features)
    pd.testing.assert_series_equal(result_labels, labels)
    assert sampler.resampling_report_["status"] == "no_synthetic_rows_needed"
    assert sampler.resampling_report_["synthetic_rows"] == 0


def test_smote_rejects_a_single_minority_row_when_synthesis_is_needed() -> None:
    features = pd.DataFrame({"feature": np.arange(51, dtype=float)})
    labels = pd.Series([0] * 50 + [1])

    with pytest.raises(ValueError, match="at least two minority training rows"):
        AdaptiveSMOTE().fit_resample(features, labels)


def test_smote_logistic_resamples_only_training_and_preserves_other_splits(
    imbalanced_split_paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = load_training_data(**imbalanced_split_paths)
    models, training = tmp_path / "models", tmp_path / "training"
    reference = run_training("logistic", "fast", models_dir=models, training_dir=training, **imbalanced_split_paths)
    processed = imbalanced_split_paths["processed_dir"]
    protected_paths = [imbalanced_split_paths["dataset_path"], *processed.iterdir()]
    before_files = {path: sha256(path.read_bytes()).hexdigest() for path in protected_paths}
    real_resample = AdaptiveSMOTE.fit_resample
    real_load = joblib.load
    opened_bundles = []
    resampled_sizes = []

    def check_resample(sampler, features, labels):
        assert tuple(features.columns) == FEATURE_COLUMNS
        assert features.index.equals(data.train["X"].index)
        pd.testing.assert_series_equal(labels, data.train["y"])
        assert np.isfinite(features.to_numpy()).all()
        resampled = real_resample(sampler, features, labels)
        resampled_sizes.append(len(resampled[1]))
        return resampled

    def record_load(stream):
        opened_bundles.append(Path(stream.name).name)
        return real_load(stream)

    monkeypatch.setattr(AdaptiveSMOTE, "fit_resample", check_resample)
    with monkeypatch.context() as run_patch:
        run_patch.setattr(joblib, "load", record_load)
        result = run_training("smote", "fast", models_dir=models, training_dir=training, **imbalanced_split_paths)

    assert opened_bundles == ["train.joblib", "validation.joblib"]
    assert before_files == {path: sha256(path.read_bytes()).hexdigest() for path in protected_paths}
    assert json.loads((training / "smote_results.json").read_text(encoding="utf-8")) == result
    assert (training / "class_balance_comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for name, detail in reference["models"].items():
        assert result["validation_comparison"]["metrics"][name] == detail["validation_metrics"]

    name = "smote_logistic_regression"
    detail = result["models"][name]
    resampling = detail["resampling"]
    assert resampling["before"] == {"genuine": 122, "fraud": 4}
    assert resampling["after"] == {"genuine": 122, "fraud": 12}
    assert resampling["effective_k_neighbors"] == 3
    assert resampled_sizes == [134]

    pipeline = joblib.load(models / f"{name}.joblib")
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["validate_training_features", "columns", "smote", "classifier"]
    assert pipeline.named_steps["classifier"].class_weight is None
    assert pipeline.named_steps["smote"].resampling_report_ == resampling
    with np.load(training / "smote_validation_scores.npz", allow_pickle=False) as scores:
        predictions = pipeline.predict_proba(data.validation["X"])[:, 1]
        np.testing.assert_array_equal(scores["source_row_id"], data.validation["X"].index)
        np.testing.assert_array_equal(scores["y_true"], data.validation["y"])
        np.testing.assert_allclose(scores[name], predictions)
        assert detail["validation_metrics"] == evaluate_binary_scores(scores["y_true"], scores[name])
    assert resampled_sizes == [134]


def test_smote_rejects_metrics_from_a_different_split(tmp_path: Path) -> None:
    reference = tmp_path / "logistic_regression_results.json"
    reference.write_text(json.dumps({"status": "completed", "data": {"split": "different"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="must match the verified splits"):
        load_logistic_reference_metrics(reference, {"split": "current"}, 0.5)


def test_optional_smote_forest_is_fit_with_no_class_weights(
    imbalanced_split_paths: dict[str, Path], tmp_path: Path
) -> None:
    models, training = tmp_path / "models", tmp_path / "training"
    result = run_training(
        "smote_random_forest", "fast", jobs=1, models_dir=models, training_dir=training, **imbalanced_split_paths
    )

    experiment = result["models"]["smote_random_forest"]
    assert experiment["resampling"]["synthetic_rows"] == 8
    pipeline = joblib.load(models / "smote_random_forest.joblib")
    assert pipeline.named_steps["classifier"].class_weight is None
    assert pipeline.named_steps["classifier"].n_estimators == 50
