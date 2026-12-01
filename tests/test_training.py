"""Tests for training configuration, split verification, and pipelines."""

import json
from hashlib import sha256
from pathlib import Path
from warnings import warn

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate_binary_scores
from src.model_config import build_classifier, build_forest_classifier
from src.model_utils import build_training_pipeline, load_training_data
from src.preprocessing import FEATURE_COLUMNS, SPLIT_INDICES_FILE, write_splits
from src.train import run_training


@pytest.fixture
def split_paths(tmp_path: Path) -> dict[str, Path]:
    positions = np.arange(120, dtype=float)
    frame = pd.DataFrame({column: positions + offset for offset, column in enumerate(FEATURE_COLUMNS)})
    frame["Class"] = (positions % 5 == 0).astype(int)
    frame.loc[::11, ["Time", "V1", "Amount"]] = np.nan

    source = tmp_path / "transactions.csv"
    processed = tmp_path / "processed"
    report = tmp_path / "split_report.json"
    frame.to_csv(source, index=False)
    write_splits(source, processed, report)
    return {"dataset_path": source, "processed_dir": processed, "split_report_path": report}


@pytest.mark.parametrize("model", ["logistic-regression", "random-forest"])
def test_training_profiles_are_seeded_and_build_unfitted_pipelines(model: str) -> None:
    pipeline = build_training_pipeline(model, "fast", jobs=2)
    fast = pipeline.named_steps["classifier"]
    full = build_classifier(model, "full", jobs=2)

    assert fast.random_state == full.random_state == 42
    assert isinstance(pipeline.named_steps["preprocessing"], Pipeline)
    assert not hasattr(fast, "classes_")
    if model == "random-forest":
        assert fast.n_jobs == full.n_jobs == 2
        assert fast.n_estimators < full.n_estimators
        assert fast.max_depth < full.max_depth
        assert fast.max_samples == 0.4
    else:
        assert fast.max_iter < full.max_iter
        assert full.tol < fast.tol


@pytest.mark.parametrize(
    ("model", "profile", "jobs", "error"),
    [
        ("unknown", "fast", 1, "Unknown model"),
        ("random-forest", "unknown", 1, "Unknown profile"),
        ("random-forest", "fast", 0, "positive integer"),
    ],
)
def test_invalid_configuration_is_rejected(model: str, profile: str, jobs: int, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        build_classifier(model, profile, jobs=jobs)


def test_data_loader_verifies_only_development_data(
    split_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    with np.load(split_paths["processed_dir"] / SPLIT_INDICES_FILE, allow_pickle=False) as archive:
        test_ids = archive["test"]
        development_ids = np.concatenate([archive["train"], archive["validation"]])
    real_load = joblib.load
    real_read_csv = pd.read_csv
    opened: list[str] = []

    def record_load(stream):
        opened.append(Path(stream.name).name)
        assert opened[-1] in {"train.joblib", "validation.joblib"}
        return real_load(stream)

    def check_source_filter(stream, *, skiprows, **kwargs):
        assert not skiprows(0)
        assert all(skiprows(int(source_id) + 1) for source_id in test_ids)
        assert all(not skiprows(int(source_id) + 1) for source_id in development_ids)
        return real_read_csv(stream, skiprows=skiprows, **kwargs)

    monkeypatch.setattr(joblib, "load", record_load)
    monkeypatch.setattr(pd, "read_csv", check_source_filter)
    data = load_training_data(**split_paths)

    assert opened == ["train.joblib", "validation.joblib"]
    assert tuple(data.train["X"].columns) == FEATURE_COLUMNS
    assert len(data.train["y"]) == 84
    assert len(data.validation["y"]) == 18
    assert data.provenance["source_sha256"] == sha256(split_paths["dataset_path"].read_bytes()).hexdigest()
    assert data.provenance["bundles"]["train"]["fraud_rows"] == int(data.train["y"].sum())


def test_changed_source_fingerprint_is_rejected(split_paths: dict[str, Path]) -> None:
    with split_paths["dataset_path"].open("ab") as stream:
        stream.write(b"\n")

    with pytest.raises(ValueError, match="source CSV fingerprint"):
        load_training_data(**split_paths)


def test_overlapping_source_ids_are_rejected(split_paths: dict[str, Path]) -> None:
    path = split_paths["processed_dir"] / SPLIT_INDICES_FILE
    with np.load(path, allow_pickle=False) as archive:
        indices = {name: archive[name] for name in archive.files}
    indices["test"][0] = indices["train"][0]
    np.savez_compressed(path, **indices)

    with pytest.raises(ValueError, match="overlapping source row IDs"):
        load_training_data(**split_paths)


def test_changed_training_values_are_rejected(split_paths: dict[str, Path]) -> None:
    path = split_paths["processed_dir"] / "train.joblib"
    bundle = joblib.load(path)
    bundle["X"].loc[bundle["X"].index[0], "V2"] += 1
    joblib.dump(bundle, path)

    with pytest.raises(ValueError, match="train bundle feature values or labels differ"):
        load_training_data(**split_paths)


def test_check_only_verifies_without_fitting_or_writing(
    split_paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_fit(*args, **kwargs):
        pytest.fail("Check-only mode attempted to fit a pipeline.")

    monkeypatch.setattr(Pipeline, "fit", unexpected_fit)
    models = tmp_path / "models"
    training = tmp_path / "training"
    result = run_training(
        "logistic-regression", "fast", check_only=True, models_dir=models, training_dir=training, **split_paths
    )

    assert result["status"] == "verified"
    assert set(result["timing_seconds"]) == {"data_verification"}
    assert not models.exists() and not training.exists()


@pytest.mark.parametrize("model", ["logistic-regression", "random-forest"])
def test_training_fits_only_training_rows_and_saves_pipeline(
    model: str, split_paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = load_training_data(**split_paths)
    real_fit = Pipeline.fit
    classifier_fits = []

    def check_fit(pipeline, X, y=None, **kwargs):
        if "classifier" in pipeline.named_steps:
            pd.testing.assert_frame_equal(X, data.train["X"])
            pd.testing.assert_series_equal(y, data.train["y"])
            classifier_fits.append(len(X))
        return real_fit(pipeline, X, y, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", check_fit)
    models = tmp_path / "models"
    training = tmp_path / "training"
    result = run_training(model, "fast", models_dir=models, training_dir=training, **split_paths)

    assert classifier_fits == [len(data.train["X"])]
    assert result["status"] == "completed"
    assert result["validation_inference_check"] == "passed"
    assert result["timing_seconds"]["fit"] > 0
    report = training / f"{result['run_id']}.json"
    assert json.loads(report.read_text(encoding="utf-8")) == result
    pipeline = joblib.load(models / result["model_artifact"])
    preprocessor = pipeline.named_steps["preprocessing"]
    time = preprocessor.named_steps["columns"].named_transformers_["time"]
    assert time.named_steps["imputer"].statistics_[0] == data.train["X"]["Time"].median()
    assert list(preprocessor.get_feature_names_out()) == list(FEATURE_COLUMNS)
    probabilities = pipeline.predict_proba(data.validation["X"])
    assert probabilities.shape == (len(data.validation["X"]), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_binary_metrics_use_inclusive_threshold_and_score_rankings() -> None:
    metrics = evaluate_binary_scores([0, 0, 1, 1], [0.1, 0.5, 0.6, 0.4])

    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["accuracy"] == metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.5
    assert metrics["roc_auc"] == 0.75
    assert metrics["average_precision"] == pytest.approx(5 / 6)


def test_logistic_experiments_persist_pipelines_and_aligned_validation_scores(
    split_paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = load_training_data(**split_paths)
    real_fit = LogisticRegression.fit
    class_weights = []

    def check_fit(classifier, X, y, **kwargs):
        assert X.index.equals(data.train["X"].index)
        pd.testing.assert_series_equal(y, data.train["y"])
        class_weights.append(classifier.class_weight)
        return real_fit(classifier, X, y, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", check_fit)
    models, training = tmp_path / "models", tmp_path / "training"
    result = run_training("logistic", "fast", models_dir=models, training_dir=training, **split_paths)

    assert class_weights == [None, "balanced"]
    assert result["threshold"] == 0.5
    assert result["evaluation_split"] == "validation"
    report = training / "logistic_regression_results.json"
    assert json.loads(report.read_text(encoding="utf-8")) == result
    scores_path = training / "logistic_regression_validation_scores.npz"
    assert sha256(scores_path.read_bytes()).hexdigest() == result["validation_scores"]["sha256"]

    with np.load(scores_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["source_row_id"], data.validation["X"].index)
        np.testing.assert_array_equal(archive["y_true"], data.validation["y"])
        for name, class_weight in [("logistic_regression", None), ("weighted_logistic_regression", "balanced")]:
            experiment = result["models"][name]
            artifact = models / f"{name}.joblib"
            assert sha256(artifact.read_bytes()).hexdigest() == experiment["artifact_sha256"]
            pipeline = joblib.load(artifact)
            classifier = pipeline.named_steps["classifier"]
            assert (classifier.solver, classifier.max_iter, classifier.random_state) == ("lbfgs", 1000, 42)
            assert classifier.class_weight == class_weight
            preprocessor = pipeline.named_steps["preprocessing"]
            assert list(preprocessor.get_feature_names_out()) == list(FEATURE_COLUMNS)
            time = preprocessor.named_steps["columns"].named_transformers_["time"]
            assert time.named_steps["imputer"].statistics_[0] == data.train["X"]["Time"].median()
            probabilities = pipeline.predict_proba(data.validation["X"])[:, 1]
            np.testing.assert_allclose(archive[name], probabilities)
            assert experiment["validation_metrics"] == evaluate_binary_scores(archive["y_true"], archive[name])
            assert experiment["training_time_seconds"] > 0


def test_logistic_experiments_capture_convergence_warnings(
    split_paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real_fit = LogisticRegression.fit
    message = "Convergence warning injected by the unit test."

    def fit_with_warning(classifier, X, y, **kwargs):
        result = real_fit(classifier, X, y, **kwargs)
        if classifier.class_weight == "balanced":
            warn(message, ConvergenceWarning, stacklevel=2)
        return result

    monkeypatch.setattr(LogisticRegression, "fit", fit_with_warning)
    run_training("logistic", "fast", models_dir=tmp_path, training_dir=tmp_path, **split_paths)

    report = json.loads((tmp_path / "logistic_regression_results.json").read_text(encoding="utf-8"))
    assert report["models"]["logistic_regression"]["convergence_warnings"] == []
    assert report["models"]["weighted_logistic_regression"]["convergence_warnings"] == [message]
    assert any(message in record.getMessage() for record in caplog.records)


def test_forest_profiles_support_explicit_worker_and_full_depth_settings() -> None:
    fast = build_forest_classifier("fast", None, jobs=1)
    full = build_forest_classifier("full", "balanced_subsample", jobs=3, max_depth=16)
    assert (fast.n_estimators, fast.max_depth, fast.n_jobs) == (50, 12, 1)
    assert (full.n_estimators, full.max_depth, full.n_jobs) == (150, 16, 3)
    assert build_forest_classifier("full", None).max_depth == 20
    with pytest.raises(ValueError, match="only for the full Random Forest profile"):
        build_forest_classifier("fast", None, max_depth=13)
    with pytest.raises(ValueError, match="positive integer"):
        build_forest_classifier("full", None, jobs=0)


def test_forest_experiments_persist_predictions_and_feature_importances(
    split_paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = load_training_data(**split_paths)
    real_fit = RandomForestClassifier.fit
    fitted_class_weights = []

    def check_fit(classifier, X, y, **kwargs):
        assert X.index.equals(data.train["X"].index)
        assert tuple(X.columns) == FEATURE_COLUMNS
        pd.testing.assert_series_equal(y, data.train["y"])
        fitted_class_weights.append(classifier.class_weight)
        return real_fit(classifier, X, y, **kwargs)

    monkeypatch.setattr(RandomForestClassifier, "fit", check_fit)
    models, training = tmp_path / "models", tmp_path / "training"
    result = run_training("random_forest", "fast", models_dir=models, training_dir=training, **split_paths)
    assert fitted_class_weights == [None, "balanced_subsample"]
    assert result["threshold"] == 0.5
    assert result["evaluation_split"] == "validation"
    assert json.loads((training / "random_forest_results.json").read_text(encoding="utf-8")) == result

    importance = pd.read_csv(training / "random_forest_feature_importance.csv", float_precision="round_trip")
    assert tuple(importance["feature"]) == FEATURE_COLUMNS
    assert (training / "random_forest_feature_importance.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    with np.load(training / "random_forest_validation_scores.npz", allow_pickle=False) as scores:
        np.testing.assert_array_equal(scores["source_row_id"], data.validation["X"].index)
        np.testing.assert_array_equal(scores["y_true"], data.validation["y"])
        for name, class_weight in [("random_forest", None), ("weighted_random_forest", "balanced_subsample")]:
            experiment = result["models"][name]
            artifact = models / f"{name}.joblib"
            assert sha256(artifact.read_bytes()).hexdigest() == experiment["artifact_sha256"]
            pipeline = joblib.load(artifact)
            classifier = pipeline.named_steps["classifier"]
            assert classifier.class_weight == class_weight
            assert (classifier.n_estimators, classifier.max_depth, classifier.n_jobs) == (50, 12, 2)
            assert (classifier.min_samples_split, classifier.min_samples_leaf) == (5, 2)
            assert (classifier.max_features, classifier.random_state) == ("sqrt", 42)
            assert tuple(classifier.feature_names_in_) == FEATURE_COLUMNS
            np.testing.assert_allclose(importance[name], classifier.feature_importances_)
            np.testing.assert_allclose(scores[name], pipeline.predict_proba(data.validation["X"])[:, 1])
            assert experiment["validation_metrics"] == evaluate_binary_scores(scores["y_true"], scores[name])
            assert experiment["training_time_seconds"] > 0


def test_finalize_cli_dispatches_without_running_model_training(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import finalize, train

    calls = []

    def finalize_only(*, check_only: bool):
        calls.append(check_only)
        return {"status": "verified"}

    monkeypatch.setattr(finalize, "run_finalization", finalize_only)
    assert train.main(["--finalize", "--check-only"]) == 0
    assert calls == [True]


def test_streamlit_dashboard_and_navigation_render() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
    assert not app.exception
    assert [link.value for link in app.sidebar.page_link] == [
        "Dashboard", "Single Transaction Prediction", "Batch CSV Analysis", "Data Analytics", "Model Performance",
        "About Project",
    ]
    assert {section.value for section in app.subheader} >= {"Historical dataset", "Held-out performance"}
