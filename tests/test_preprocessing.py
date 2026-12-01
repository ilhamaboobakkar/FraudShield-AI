"""Unit tests for label filtering, feature validation, and median imputation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer

from src.check_dataset import REQUIRED_COLUMNS
from src.feature_preprocessing import build_preprocessing_pipeline
from src.preprocessing import (
    FEATURE_COLUMNS,
    clean_transactions,
    fit_feature_imputer,
    transform_features,
    validate_numeric_features,
    write_preprocessing_report,
)


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Use the project schema with records created only for these tests."""
    frame = pd.DataFrame(0.0, columns=list(REQUIRED_COLUMNS), index=range(10, 17))
    frame["Class"] = [0, 0, "1.0", None, 2, True, "typo"]
    frame.loc[12:13, "Amount"] = np.nan
    other_columns = [name for name in frame if name not in ("Amount", "Class")]
    return frame[["Amount", "Class", *other_columns]]


def test_rejects_invalid_labels_and_retains_duplicate_transactions(
    transactions: pd.DataFrame,
) -> None:
    original = transactions.copy(deep=True)

    cleaned, report = clean_transactions(transactions)

    assert cleaned.index.tolist() == [10, 11, 12]
    assert cleaned.columns.tolist() == transactions.columns.tolist()
    assert cleaned["Class"].tolist() == [0, 0, 1]
    assert cleaned["Class"].dtype == "int64"
    assert pd.isna(cleaned.loc[12, "Amount"])
    assert report["target_labels"] == {"missing": 1, "invalid": 3, "rejected_rows": 4}
    assert report["duplicates"]["exact_rows_after_first_occurrence"] == 1
    assert report["duplicates"]["removed_rows"] == 0
    assert report["missing_feature_values_before_label_filtering"]["Amount"] == 2
    assert report["missing_feature_values_after_label_filtering"]["Amount"] == 1
    pd.testing.assert_frame_equal(transactions, original)


def test_cleaning_requires_expected_columns(transactions: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Missing required columns: V28"):
        clean_transactions(transactions.drop(columns="V28"))


@pytest.mark.parametrize("values", [["123"], [True], [1 + 0j]])
def test_rejects_non_real_numeric_feature_types(values: list[object]) -> None:
    with pytest.raises(ValueError, match="real numeric values: Amount"):
        validate_numeric_features(pd.DataFrame({"Amount": values}))


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_rejects_infinite_features(value: float) -> None:
    with pytest.raises(ValueError, match="infinite values: Amount"):
        validate_numeric_features(pd.DataFrame({"Amount": [value, np.nan]}))


def test_validation_accepts_nullable_numeric_features() -> None:
    validate_numeric_features(pd.DataFrame({"Amount": pd.array([25, None], dtype="Int64")}))


def test_imputes_using_training_medians_for_each_held_out_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = pd.DataFrame({"Amount": [1.0, 3.0, np.nan], "V1": [10.0, 30.0, 50.0]})
    validation = pd.DataFrame({"Amount": [np.nan, 1000.0], "V1": [np.nan, 900.0]}, index=[7, 9])
    test = pd.DataFrame({"Amount": [-999.0, np.nan], "V1": [-999.0, np.nan]}, index=[11, 13])

    original_fit = SimpleImputer.fit
    fitted_rows = []

    def track_fit(estimator: SimpleImputer, features: pd.DataFrame) -> SimpleImputer:
        pd.testing.assert_frame_equal(features, train)
        fitted_rows.append(len(features))
        return original_fit(estimator, features)

    monkeypatch.setattr(SimpleImputer, "fit", track_fit)
    imputer = fit_feature_imputer(train)
    cleaned_validation = transform_features(validation, imputer)
    cleaned_test = transform_features(test, imputer)

    np.testing.assert_array_equal(imputer.statistics_, [2.0, 30.0])
    pd.testing.assert_frame_equal(
        cleaned_validation,
        pd.DataFrame({"Amount": [2.0, 1000.0], "V1": [30.0, 900.0]}, index=[7, 9]),
    )
    pd.testing.assert_frame_equal(
        cleaned_test,
        pd.DataFrame({"Amount": [-999.0, 2.0], "V1": [-999.0, 30.0]}, index=[11, 13]),
    )
    assert pd.isna(train.loc[2, "Amount"])
    assert pd.isna(validation.loc[7, "Amount"])
    assert pd.isna(test.loc[13, "Amount"])
    assert fitted_rows == [len(train)]


def test_fit_rejects_missing_training_column_statistics() -> None:
    with pytest.raises(ValueError, match="No observed training values for features: V1"):
        fit_feature_imputer(pd.DataFrame({"Amount": [1.0, 2.0], "V1": [np.nan, np.nan]}))


@pytest.mark.parametrize("column", ["Time", "V7", "Amount"])
def test_standalone_pipeline_rejects_fully_missing_training_features(column: str) -> None:
    train = pd.DataFrame(1.0, columns=FEATURE_COLUMNS, index=[1, 2])
    train[column] = np.nan
    pipeline = clone(build_preprocessing_pipeline())

    with pytest.raises(ValueError, match=f"No observed training values for features: {column}"):
        pipeline.fit(train)


def test_fit_rejects_labels_in_the_feature_frame() -> None:
    with pytest.raises(ValueError, match="Class is the target"):
        fit_feature_imputer(pd.DataFrame({"Amount": [1.0], "Class": [0]}))


def test_transform_requires_fit_and_matching_feature_order() -> None:
    features = pd.DataFrame({"Amount": [1.0], "V1": [2.0]})
    with pytest.raises(NotFittedError):
        transform_features(features, SimpleImputer(strategy="median"))

    imputer = fit_feature_imputer(features)
    with pytest.raises(ValueError, match="names and order must match"):
        transform_features(features[["V1", "Amount"]], imputer)
    pd.testing.assert_frame_equal(transform_features(features, imputer), features)


def test_report_writes_decisions_without_fitting_or_editing_the_csv(
    transactions: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "fixture.csv"
    output = tmp_path / "preprocessing_report.json"
    transactions.to_csv(source, index=False)
    original = source.read_bytes()

    def fail_if_fitted(*args: object, **kwargs: object) -> None:
        pytest.fail("Pre-split cleaning must not fit an imputer.")

    monkeypatch.setattr(SimpleImputer, "fit", fail_if_fitted)
    report = write_preprocessing_report(source, output)

    assert report == json.loads(output.read_text(encoding="utf-8"))
    assert report["input_rows"] == 7
    assert report["retained_rows"] == 3
    assert report["imputation"]["fitted"] is False
    assert report["imputation"]["features_with_missing_values"] == ["Amount"]
    assert report["imputation"]["status"] == "deferred_until_split"
    assert source.read_bytes() == original

    with pytest.raises(ValueError, match="different from the source CSV"):
        write_preprocessing_report(source, source)
