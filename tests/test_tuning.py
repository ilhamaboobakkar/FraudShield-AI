"""Tests for grouped tuning, threshold optimization, and checkpoint reuse."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RandomizedSearchCV

from src.preprocessing import FEATURE_COLUMNS, write_splits
from src.thresholds import analyze_thresholds
from src.train import run_training
from src.tuning import build_training_folds, run_tuning


def test_threshold_tie_uses_highest_cutoff_and_zero_predictions_are_safe() -> None:
    labels = np.array([1, 0, 0, 1])
    scores = np.array([0.4, 0.3, 0.2, 0.1])

    analysis, metrics = analyze_thresholds(labels, scores)

    assert metrics["default"]["predicted_fraud"] == 0
    assert metrics["default"]["precision"] == metrics["default"]["f1"] == metrics["default"]["f2"] == 0
    assert metrics["optimized"]["threshold"] == 0.4
    assert metrics["optimized"]["f1"] == pytest.approx(2 / 3)
    assert metrics["optimized"]["f2"] == pytest.approx(5 / 9)
    assert len(analysis[analysis["operating_point"].eq("curve")]) == 4


def test_threshold_analysis_validates_score_dimensions_and_classes() -> None:
    with pytest.raises(ValueError, match="both validation classes"):
        analyze_thresholds(np.zeros(2), np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="finite"):
        analyze_thresholds(np.array([0, 1]), np.array([0.0, np.nan]))


def test_group_folds_are_reproducible_and_keep_duplicates_together() -> None:
    duplicated = np.repeat(np.arange(18, dtype=float), 2)
    features = pd.DataFrame({"a": duplicated, "b": np.where(duplicated % 2 == 0, np.nan, duplicated)})
    train = {"X": features, "y": pd.Series(np.repeat(np.arange(18) % 2, 2), name="Class")}

    first, audit = build_training_folds(train)
    second, _ = build_training_folds(train)

    assert audit["splitter"] == "StratifiedGroupKFold"
    assert audit["repeated_feature_groups"] == 18
    np.testing.assert_array_equal(np.sort(np.concatenate([score for _, score in first])), np.arange(len(features)))
    for (fit, score), (other_fit, other_score) in zip(first, second, strict=True):
        assert not set(features.iloc[fit]["a"]).intersection(features.iloc[score]["a"])
        np.testing.assert_array_equal(fit, other_fit)
        np.testing.assert_array_equal(score, other_score)


def test_fast_tuning_saves_results_and_reuses_matching_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    positions = np.linspace(0, 10, 120)
    transactions = pd.DataFrame({name: np.cos(positions + i) for i, name in enumerate(FEATURE_COLUMNS)})
    transactions["Class"] = (np.arange(len(positions)) % 5 == 0).astype(int)
    source, processed, splits = tmp_path / "source.csv", tmp_path / "processed", tmp_path / "split_report.json"
    models, outputs = tmp_path / "models", tmp_path / "training"
    transactions.to_csv(source, index=False)
    write_splits(source, processed, splits)
    paths = {"dataset_path": source, "processed_dir": processed, "split_report_path": splits,
             "models_dir": models, "training_dir": outputs}
    run_training("logistic", "fast", **paths)
    baseline = models / "logistic_regression.joblib"
    before = sha256(baseline.read_bytes()).hexdigest()

    result = run_tuning("fast", jobs=1, **paths)

    assert result["checkpoint"]["reused"] is False
    assert result["cross_validation"]["splitter"] == "StratifiedKFold"
    assert len(pd.read_csv(outputs / "cv_results.csv")) == 4
    comparison = pd.read_csv(outputs / "model_comparison.csv", float_precision="round_trip")
    assert result["selection"]["average_precision"] == max(comparison["average_precision"])
    assert (outputs / "threshold_optimization.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (models / "tuned_logistic_regression.joblib").is_file()
    assert json.loads((outputs / "hyperparameter_results.json").read_text(encoding="utf-8")) == result
    assert sha256(baseline.read_bytes()).hexdigest() == before

    def fail_if_refit(*args, **kwargs):
        pytest.fail("The completed search should have been reused.")

    monkeypatch.setattr(RandomizedSearchCV, "fit", fail_if_refit)
    resumed = run_tuning("fast", jobs=1, **paths)
    assert resumed["checkpoint"]["reused"] is True
    assert resumed["selection"] == result["selection"]
