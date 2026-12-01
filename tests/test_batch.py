"""Batch upload, validation, vectorized scoring, and spreadsheet-safe export tests."""

import csv
from io import StringIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.predict import FraudPredictor
from src.preprocessing import FEATURE_COLUMNS
from ui.batch_data import MAX_ROWS, BatchInput, read_batch_csv, spreadsheet_csv
from ui.data_loader import ModelSummary
from ui.views.batch import _score_batch


def _csv_bytes(*rows: list | tuple) -> bytes:
    buffer = StringIO(newline="")
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _parse(payload: bytes) -> BatchInput:
    return read_batch_csv(payload, FEATURE_COLUMNS, max_bytes=50 * 1024**2)


def test_reorders_features_preserves_text_identifiers_and_separates_class() -> None:
    input_order = list(reversed(FEATURE_COLUMNS))
    header = ["Source Row ID", "Class", "Unrelated", *input_order]
    values = ["000042", "1", "excluded value", *range(30)]
    batch = _parse(b"\xef\xbb\xbf" + _csv_bytes(header, values))

    assert batch.features.columns.tolist() == list(FEATURE_COLUMNS)
    assert batch.features.iloc[0].tolist() == list(reversed(range(30)))
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in batch.features.dtypes)
    assert batch.identifiers["Source Row ID"].tolist() == ["000042"]
    assert batch.labels.tolist() == [1]
    assert batch.ignored_columns == 1
    assert batch.original_columns().columns.tolist() == ["Source Row ID", *FEATURE_COLUMNS, "Class"]


def test_generates_row_ids_when_absent_and_keeps_an_existing_index() -> None:
    values = [1] * len(FEATURE_COLUMNS)
    batch = _parse(_csv_bytes(FEATURE_COLUMNS, values, values))
    assert batch.identifiers["row_id"].tolist() == [1, 2]
    assert batch.labels is None

    batch = _parse(_csv_bytes(["", *FEATURE_COLUMNS], ["0009", *values]))
    assert batch.identifiers["Input index"].tolist() == ["0009"]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"", "empty"),
        (b"\xff\xff", "UTF-8"),
        (_csv_bytes(FEATURE_COLUMNS), "no transactions"),
        (b'Time,Amount\n"unclosed', "Malformed CSV"),
        (_csv_bytes(FEATURE_COLUMNS, [0]), "Malformed CSV"),
        (_csv_bytes(FEATURE_COLUMNS, [0] * 31), "Malformed CSV"),
        (_csv_bytes([*FEATURE_COLUMNS, " V1 "], [0] * 31), "Duplicate column headers"),
        (_csv_bytes(FEATURE_COLUMNS[:-1], [0] * 29), "Missing required columns Amount"),
    ],
)
def test_rejects_empty_malformed_or_incomplete_csv(payload: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _parse(payload)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("V1", "", "Missing or NaN value in V1"),
        ("V2", "NaN", "Missing or NaN value in V2"),
        ("V3", "inf", "Infinite value in V3"),
        ("V4", "bad", "Invalid numeric value in V4"),
        ("Time", -1, "Time must be zero or greater"),
        ("Amount", -1, "Amount must be zero or greater"),
        ("Class", "", "Missing or NaN value in Class"),
        ("Class", 2, "Class accepts only 0 or 1"),
        ("Class", 0.9, "Class accepts only 0 or 1"),
    ],
)
def test_rejects_invalid_values_with_column_and_row(column: str, value: str | int | float, message: str) -> None:
    header = [*FEATURE_COLUMNS, "Class"]
    values = [0] * len(header)
    values[header.index(column)] = value
    with pytest.raises(ValueError, match=f"{message}, data row 2"):
        _parse(_csv_bytes(header, [0] * len(header), values))


def test_rejects_text_booleans_in_numeric_columns() -> None:
    with pytest.raises(ValueError, match="Invalid numeric value in Class, data row 1"):
        _parse(_csv_bytes([*FEATURE_COLUMNS, "Class"], [*[0] * len(FEATURE_COLUMNS), "True"]))


def test_rejects_csv_over_size_or_row_limit() -> None:
    header = _csv_bytes(FEATURE_COLUMNS)
    row = _csv_bytes([0] * len(FEATURE_COLUMNS))
    with pytest.raises(ValueError, match="upload limit"):
        read_batch_csv(header + row, FEATURE_COLUMNS, max_bytes=1)
    with pytest.raises(ValueError, match="50,000-row limit"):
        _parse(header + row * (MAX_ROWS + 1))
    assert len(_parse(header + row * MAX_ROWS).features) == MAX_ROWS


def test_safe_export_escapes_formula_like_text_preserves_numeric_values() -> None:
    ids = ["=1+1", " +1", "-2", "@SUM(1,2)", "\tvalue", "\rvalue", "\nvalue", "＝1", "\ufeff=1", "0009"]
    table = pd.DataFrame({"row_id": ids, "V1": [-5.0] * len(ids)})
    exported = list(csv.DictReader(StringIO(spreadsheet_csv(table).decode("utf-8"), newline="")))
    assert [row["row_id"] for row in exported] == [*("'" + value for value in ids[:-1]), "0009"]
    assert [row["V1"] for row in exported] == ["-5.0"] * len(ids)
    assert table["row_id"].tolist() == ids


def test_batch_calls_pipeline_once_and_exports_using_saved_threshold() -> None:
    values = [0] * len(FEATURE_COLUMNS)
    batch = _parse(_csv_bytes(["row_id", *FEATURE_COLUMNS, "Class"], ["00001", *values, 0],
                              ["=1+1", *values, 1], ["00003", *values, 1]))
    pipeline = Mock(classes_=np.array([0, 1]))
    pipeline.predict_proba.return_value = np.array([[0.77, 0.23], [0.66, 0.34], [0.19, 0.81]])
    result = _score_batch(batch, ModelSummary(FraudPredictor(pipeline, 0.34), {}))

    pipeline.predict_proba.assert_called_once()
    pd.testing.assert_frame_equal(pipeline.predict_proba.call_args.args[0], batch.features)
    pipeline.fit.assert_not_called()
    assert result.table["Class"].tolist() == [0, 1, 1]
    assert result.table["fraud_score"].tolist() == [0.23, 0.34, 0.81]
    assert result.table["predicted_class"].tolist() == [0, 1, 1]
    assert result.table["threshold"].tolist() == [0.34] * 3
    exported = list(csv.DictReader(StringIO(result.all_csv.decode("utf-8"))))
    flagged = list(csv.DictReader(StringIO(result.flagged_csv.decode("utf-8"))))
    assert flagged == exported[1:]
    assert [row["row_id"] for row in exported] == ["00001", "'=1+1", "00003"]
    assert [row["prediction_label"] for row in exported] == ["Likely Legitimate", "Potential Fraud", "Potential Fraud"]
