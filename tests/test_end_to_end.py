"""Exercise state transitions and input boundaries with the frozen FraudShield model."""

import csv
import json
from hashlib import sha256
from io import StringIO

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.predict import CLASS_LABELS, load_predictor
from src.preprocessing import FEATURE_COLUMNS
from tests.test_app import _button, _run_page
from ui.batch_data import MAX_ROWS, spreadsheet_csv
from ui.data_loader import BEST_MODEL_FILE, EVALUATION_DIR, MODELS_DIR, MODEL_METADATA_FILE, load_demo_transactions
from ui.views.inference import _prediction_csv


@pytest.fixture(scope="module")
def model_and_examples():
    metadata = json.loads((MODELS_DIR / MODEL_METADATA_FILE).read_bytes())
    demos = load_demo_transactions(metadata)
    rows = pd.DataFrame([{"source_row_id": demo.source_row_id, **demo.features, "Class": demo.source_label}
                         for demo in demos])
    return load_predictor(), metadata, demos, rows


def _upload(app: AppTest, payload: bytes) -> None:
    if not getattr(app, "file_uploader", None):
        pytest.skip("This version of AppTest does not support file uploads.")
    app.file_uploader[0].set_value(("audit.csv", payload, "text/csv")).run()
    assert not app.exception, [item.message for item in app.exception]


def _csv_rows(payload: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(StringIO(payload.decode("utf-8"))))


def test_frozen_pipeline_matches_phase5_metadata_and_positive_class(model_and_examples) -> None:
    predictor, metadata, _, rows = model_and_examples
    artifact_digest = sha256((MODELS_DIR / BEST_MODEL_FILE).read_bytes()).hexdigest()
    report = json.loads((EVALUATION_DIR / "test_metrics.json").read_bytes())
    selected = report["models"][report["selected_model"]]

    assert report["selected_model"] == metadata["model_name"]
    assert selected["artifact_sha256"] == metadata["artifact_sha256"] == artifact_digest
    assert tuple(metadata["feature_names"]) == tuple(predictor.pipeline.feature_names_in_) == FEATURE_COLUMNS
    assert metadata["expected_feature_count"] == len(FEATURE_COLUMNS) == 30
    assert predictor.pipeline.classes_.tolist() == [0, 1]
    assert metadata["class_label_mapping"] == CLASS_LABELS == {"0": "Genuine", "1": "Fraud"}
    assert report["positive_label"] == 1
    assert predictor.threshold == selected["threshold"] == metadata["validation_metrics"]["optimized"]["threshold"]
    assert predictor.threshold == metadata["classification_threshold"]

    features = rows.loc[:, list(FEATURE_COLUMNS)]
    probabilities = predictor.pipeline.predict_proba(features)[:, 1]
    predictions = predictor.predict_batch(features)
    assert predictions["fraud_score"].tolist() == pytest.approx(probabilities.tolist(), abs=1e-14, rel=0)
    assert predictions["predicted_class"].tolist() == (predictions["fraud_score"] >= predictor.threshold).astype(int).tolist()


def test_switching_samples_discards_unsent_form_edits_and_preserves_submitted_values(model_and_examples) -> None:
    predictor, _, demos, _ = model_and_examples
    app = _run_page("single-transaction")
    _button(app, "Genuine example")
    app.text_input[0].set_value("12345.5")
    _button(app, "Fraud example")
    assert {field.key.rsplit("_", 1)[-1]: float(field.value) for field in app.text_input} == demos[1].features
    assert "single_transaction_result" not in app.session_state

    edited = {**demos[1].features, "Amount": demos[1].features["Amount"] + 1.25}
    app.text_input[1].set_value(str(edited["Amount"]))
    _button(app, "Analyze transaction")
    result = app.session_state["single_transaction_result"]
    expected = predictor.predict_one(edited)
    assert tuple(result.features) == FEATURE_COLUMNS
    assert result.features == edited and result.source is None
    assert result.score == pytest.approx(expected["fraud_score"], abs=1e-14, rel=0)
    assert result.predicted_class == expected["predicted_class"]
    export = next(csv.DictReader(StringIO(_prediction_csv(result))))
    assert export["training_source_row_id"] == ""
    assert export["training_source_label"] == ""
    app.run()
    assert not app.exception and app.session_state["single_transaction_result"] is result
    assert float(app.text_input[1].value) == edited["Amount"]

    _button(app, "Near-cutoff example")
    assert "single_transaction_result" not in app.session_state
    assert not app.get("download_button")
    assert {field.key.rsplit("_", 1)[-1]: float(field.value) for field in app.text_input} == demos[2].features


@pytest.mark.parametrize(("row_count", "labeled"), [(1, False), (3, True)], ids=["single-unlabeled", "multiple-labeled"])
def test_batch_exports_one_result_per_input_row(model_and_examples, row_count: int, labeled: bool) -> None:
    predictor, _, _, rows = model_and_examples
    upload = rows.head(row_count).assign(extra_note="ignored")
    if not labeled:
        upload = upload.drop(columns=["Class"])
    app = _run_page("batch-csv")
    _upload(app, spreadsheet_csv(upload.loc[:, upload.columns[::-1]]))
    assert any("Excluded 1 extra columns" in item.value for item in app.caption)
    assert list(app.dataframe[0].value.columns) == ["source_row_id", *FEATURE_COLUMNS, *(["Class"] if labeled else [])]
    _button(app, "Analyze CSV")

    result = app.session_state["batch_csv_result"]
    expected = predictor.predict_batch(upload.loc[:, list(FEATURE_COLUMNS)])
    all_rows, flags = _csv_rows(result.all_csv), _csv_rows(result.flagged_csv)
    assert len(all_rows) == len(result.table) == row_count
    assert not set(FEATURE_COLUMNS).intersection(result.table.columns)
    assert list(all_rows[0]) == ["source_row_id", *FEATURE_COLUMNS, *(["Class"] if labeled else []),
                                 "predicted_class", "prediction_label", "fraud_score", "threshold"]
    assert [[float(item[name]) for name in FEATURE_COLUMNS] for item in all_rows] == upload.loc[:, list(FEATURE_COLUMNS)].to_numpy().tolist()
    assert [item["source_row_id"] for item in all_rows] == upload["source_row_id"].astype(str).tolist()
    assert [int(item["predicted_class"]) for item in all_rows] == expected["predicted_class"].tolist()
    assert [float(item["fraud_score"]) for item in all_rows] == result.table["fraud_score"].tolist()
    assert result.table["fraud_score"].tolist() == pytest.approx(expected["fraud_score"].tolist(), abs=1e-14, rel=0)
    assert [float(item["threshold"]) for item in all_rows] == [predictor.threshold] * row_count
    assert flags == [item for item in all_rows if item["predicted_class"] == "1"]
    assert all(("Class" in item) == labeled and "extra_note" not in item for item in all_rows)
    assert any(title.value == "Uploaded-file evaluation" for title in app.subheader) == labeled


@pytest.mark.parametrize(("kind", "message"), [
    ("duplicate", "Duplicate column headers"),
    ("text", "Invalid numeric value in V1"),
    ("nan", "Missing or NaN value in V1"),
    ("infinity", "Infinite value in V1"),
    ("class", "Class accepts only 0 or 1"),
    ("row_limit", "50,000-row limit"),
    ("file_limit", "configured 1 MB upload limit"),
])
def test_batch_ui_rejects_invalid_values_and_oversized_uploads(
    model_and_examples, monkeypatch: pytest.MonkeyPatch, kind: str, message: str,
) -> None:
    _, _, _, rows = model_and_examples
    sample = rows.head(1)
    if kind == "duplicate":
        payload = spreadsheet_csv(pd.concat([sample, sample[["V1"]]], axis=1))
    elif kind == "row_limit":
        header, row = spreadsheet_csv(sample).splitlines(keepends=True)
        payload = header + row * (MAX_ROWS + 1)
    elif kind == "file_limit":
        original_get_option = st.get_option
        monkeypatch.setattr(st, "get_option", lambda key: 1 if key == "server.maxUploadSize" else original_get_option(key))
        payload = b"0" * (1024**2 + 1)
    else:
        invalid = {"text": {"V1": "bad"}, "nan": {"V1": "NaN"}, "infinity": {"V1": "inf"}, "class": {"Class": 2}}
        payload = spreadsheet_csv(sample.assign(**invalid[kind]))

    app = _run_page("batch-csv")
    _upload(app, payload)
    assert any(message in alert.value for alert in app.error)
    assert not any(button.label == "Analyze CSV" for button in app.button)
    assert "batch_csv_result" not in app.session_state


def test_replacing_a_scored_batch_clears_the_previous_result(model_and_examples) -> None:
    _, _, _, rows = model_and_examples
    app = _run_page("batch-csv")
    _upload(app, spreadsheet_csv(rows))
    _button(app, "Analyze CSV")
    assert "batch_csv_result" in app.session_state and len(app.get("download_button")) == 4

    _upload(app, spreadsheet_csv(rows.drop(columns=["V28"])))
    assert "batch_csv_result" not in app.session_state
    assert len(app.get("download_button")) == 2
    assert "Missing required columns V28" in app.error[0].value

    app.file_uploader[0].set_value(None).run()
    assert not app.exception and not app.error
    assert any("Upload a CSV to preview" in caption.value for caption in app.caption)
