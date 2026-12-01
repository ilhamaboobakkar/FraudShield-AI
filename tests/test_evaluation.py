"""Test metrics, frozen thresholds and cached evaluation on small fixtures."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import heldout_evaluation
from src.evaluate import evaluate_test_scores
from src.finalize import finalize_model
from src.preprocessing import FEATURE_COLUMNS, write_splits
from src.train import run_training
from src.tuning import run_tuning


def test_test_metrics_use_class_one_and_separate_ap_from_trapezoidal_auc() -> None:
    metrics, report = evaluate_test_scores([0, 0, 1, 1], [0.1, 0.5, 0.6, 0.4], threshold=0.5,
                                           prediction_time_seconds=0.12)
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["balanced_accuracy"] == metrics["specificity"] == metrics["f2"] == 0.5
    assert metrics["average_precision"] == pytest.approx(5 / 6)
    assert metrics["trapezoidal_pr_auc"] == pytest.approx(19 / 24)
    assert metrics["matthews_correlation_coefficient"] == 0
    assert report["Fraud"]["recall"] == 0.5
    assert report["Genuine"]["support"] == 2


def test_test_metrics_handle_no_positive_predictions_and_reject_bad_scores() -> None:
    metrics, _ = evaluate_test_scores([0, 1], [0.1, 0.3], threshold=0.5, prediction_time_seconds=0)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == metrics["f2"] == 0
    assert metrics["false_positive_rate"] == 0 and metrics["false_negative_rate"] == 1
    with pytest.raises(ValueError, match="both labels"):
        evaluate_test_scores([0, 0], [0.1, 0.3], threshold=0.5, prediction_time_seconds=0)
    with pytest.raises(ValueError, match="finite numeric"):
        evaluate_test_scores([0, 1], [0.1, np.nan], threshold=0.5, prediction_time_seconds=0)


def test_heldout_predictions_use_frozen_cutoffs_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    positions = np.linspace(0, 10, 120)
    frame = pd.DataFrame({name: np.cos(positions + offset) for offset, name in enumerate(FEATURE_COLUMNS)})
    frame["Class"] = (np.arange(len(frame)) % 5 == 0).astype(int)
    source, processed, splits = tmp_path / "source.csv", tmp_path / "processed", tmp_path / "split_report.json"
    models, training, evaluation = tmp_path / "models", tmp_path / "training", tmp_path / "evaluation"
    frame.to_csv(source, index=False)
    split_report = write_splits(source, processed, splits)
    paths = {"dataset_path": source, "processed_dir": processed, "split_report_path": splits,
             "models_dir": models, "training_dir": training}
    run_training("logistic", "fast", **paths)
    tuning = run_tuning("fast", jobs=1, **paths)
    finalized = finalize_model(**paths)
    winner = finalized["selection"]["model"]
    fallback = next(name for name in tuning["threshold_metrics"] if name != winner)
    del tuning["threshold_metrics"][fallback]
    (training / "hyperparameter_results.json").write_text(json.dumps(tuning), encoding="utf-8")

    protected = [source, *processed.iterdir(), *models.iterdir()]
    original_hashes = {path: sha256(path.read_bytes()).hexdigest() for path in protected}

    def no_fit(*args, **kwargs):
        pytest.fail("Evaluation must use fitted estimators.")

    monkeypatch.setattr(Pipeline, "fit", no_fit)
    first = heldout_evaluation.run_test_evaluation(evaluation_dir=evaluation, **paths)
    assert first["selected_model"] == winner
    assert first["models"][winner]["threshold"] == finalized["selection"]["threshold"]
    assert first["models"][fallback]["threshold"] == 0.5
    assert first["models"][fallback]["threshold_source"] == "default_0.5_no_frozen_threshold"
    assert not first["cache_used"]
    scores = pd.read_csv(evaluation / "test_predictions.csv", float_precision="round_trip")
    assert tuple(scores.columns) == heldout_evaluation.PREDICTION_COLUMNS
    assert len(scores) == len(first["models"]) * split_report["splits"]["test"]["rows"]
    assert original_hashes == {path: sha256(path.read_bytes()).hexdigest() for path in protected}

    monkeypatch.setattr(heldout_evaluation, "_infer", no_fit)
    second = heldout_evaluation.run_test_evaluation(evaluation_dir=evaluation, **paths)
    assert second["cache_used"]
    assert second["models"] == first["models"]
    metadata = json.loads((evaluation / "evaluation_metadata.json").read_bytes())
    assert metadata["prediction_cache"]["used"]
    for filename, digest in metadata["output_sha256"].items():
        assert sha256((evaluation / filename).read_bytes()).hexdigest() == digest
