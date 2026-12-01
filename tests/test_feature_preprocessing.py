"""Tests for feature order, finite output, and training-only fit statistics."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.feature_preprocessing import (
    PCA_COLUMNS,
    build_preprocessing_pipeline,
    preprocess_splits,
    run_feature_preprocessing,
)
from src.preprocessing import FEATURE_COLUMNS, TransactionSplit, write_preprocessing_report


@pytest.fixture
def splits() -> dict[str, TransactionSplit]:
    partitions = {}
    for name, ids in {"train": [1, 2, 3, 4], "validation": [10, 11], "test": [20, 21]}.items():
        index = pd.Index(ids, name="source_row_id")
        features = pd.DataFrame(
            {column: np.arange(len(index), dtype=float) + offset
             for offset, column in enumerate(FEATURE_COLUMNS)},
            index=index,
        )
        labels = pd.Series(np.arange(len(index)) % 2, index=index, name="Class")
        partitions[name] = TransactionSplit(X=features, y=labels)

    partitions["train"]["X"][["Time", "V1", "Amount"]] = [
        [10.0, 1.0, 4.0], [20.0, 3.0, 8.0], [30.0, 9.0, 12.0], [np.nan, np.nan, np.nan]
    ]
    partitions["validation"]["X"][["Time", "V1", "Amount"]] = [
        [1000.0, 900.0, 2000.0], [np.nan, np.nan, np.nan]
    ]
    partitions["test"]["X"][["Time", "V1", "Amount"]] = [
        [-1000.0, -900.0, -2000.0], [np.nan, np.nan, np.nan]
    ]
    partitions["test"]["X"]["V2"] = np.nan
    return partitions


def test_factory_returns_a_fresh_unfitted_pipeline(splits: dict[str, TransactionSplit]) -> None:
    pipeline = clone(build_preprocessing_pipeline())
    with pytest.raises(NotFittedError):
        pipeline.transform(splits["train"]["X"])


def test_preserves_order_shape_ids_labels_and_observed_pca_values(
    splits: dict[str, TransactionSplit],
) -> None:
    originals = {name: split["X"].copy() for name, split in splits.items()}
    pipeline, transformed = preprocess_splits(splits)

    assert pipeline.get_feature_names_out().tolist() == list(FEATURE_COLUMNS)
    for name, result in transformed.items():
        source = originals[name]
        assert result["X"].shape == source.shape
        assert result["X"].columns.tolist() == list(FEATURE_COLUMNS)
        assert result["X"].index.equals(source.index)
        assert np.isfinite(result["X"].to_numpy()).all()
        for column in PCA_COLUMNS:
            observed = source[column].notna()
            pd.testing.assert_series_equal(result["X"].loc[observed, column], source.loc[observed, column])
        pd.testing.assert_series_equal(result["y"], splits[name]["y"])
        pd.testing.assert_frame_equal(splits[name]["X"], source)


def test_validation_and_test_use_only_training_statistics(splits: dict[str, TransactionSplit]) -> None:
    pipeline, transformed = preprocess_splits(splits)
    columns = pipeline.named_steps["columns"].named_transformers_
    np.testing.assert_array_equal(columns["time"].named_steps["imputer"].statistics_, [20.0])
    np.testing.assert_array_equal(columns["amount"].named_steps["imputer"].statistics_, [8.0])
    np.testing.assert_allclose(columns["time"].named_steps["scaler"].scale_, [np.std([10, 20, 30, 20])])
    np.testing.assert_allclose(columns["amount"].named_steps["scaler"].scale_, [np.std([4, 8, 12, 8])])
    assert columns["pca"].statistics_[0] == 3.0

    for name, observed in {"validation": (1000.0, 2000.0), "test": (-1000.0, -2000.0)}.items():
        features = transformed[name]["X"]
        np.testing.assert_allclose(
            features[["Time", "Amount"]].iloc[0],
            (np.array(observed) - [20.0, 8.0]) / [np.std([10, 20, 30, 20]), np.std([4, 8, 12, 8])],
        )
        np.testing.assert_array_equal(features[["Time", "V1", "Amount"]].iloc[1], [0.0, 3.0, 0.0])
    assert transformed["test"]["X"]["V2"].tolist() == [3.5, 3.5]


def test_rejects_feature_with_no_training_observations(splits: dict[str, TransactionSplit]) -> None:
    splits["train"]["X"]["V7"] = np.nan
    with pytest.raises(ValueError, match="No observed training values for features: V7"):
        preprocess_splits(splits)


def test_rejects_overlapping_source_rows(splits: dict[str, TransactionSplit]) -> None:
    splits["test"]["X"].index = splits["validation"]["X"].index
    splits["test"]["y"].index = splits["validation"]["y"].index
    with pytest.raises(ValueError, match="Source row IDs overlap"):
        preprocess_splits(splits)


def test_report_updates_feature_results_and_preserves_cleaning_details(
    splits: dict[str, TransactionSplit], tmp_path: Path
) -> None:
    source = tmp_path / "transactions.csv"
    report_path = tmp_path / "preprocessing_report.json"
    pd.concat([split["X"].assign(Class=split["y"]) for split in splits.values()]).to_csv(source, index=False)
    cleaning = write_preprocessing_report(source, report_path)
    for name, split in splits.items():
        joblib.dump(split, tmp_path / f"{name}.joblib")

    details = run_feature_preprocessing(tmp_path, report_path)

    assert details["fit_partition"] == "train"
    assert details["feature_names"] == list(FEATURE_COLUMNS)
    assert details["splits"]["test"]["output_missing_values"] == 0
    assert details["splits"]["test"]["output_infinite_values"] == 0
    combined = {**cleaning, "feature_preprocessing": details}
    assert json.loads(report_path.read_text(encoding="utf-8")) == combined
    assert write_preprocessing_report(source, report_path) == combined
