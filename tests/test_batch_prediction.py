"""Integration tests for Batch CSV Analysis using the local saved model."""

import csv
import socket
from io import StringIO
from ipaddress import ip_address

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.predict import FraudPredictor
from ui import data_loader
from ui.batch_data import spreadsheet_csv


@pytest.fixture(scope="module")
def demo() -> tuple[data_loader.ModelSummary, pd.DataFrame]:
    if not (data_loader.MODELS_DIR / data_loader.BEST_MODEL_FILE).exists():
        pytest.skip("The local fitted model is required for this integration test.")
    model = data_loader.load_model()
    rows = [{"source_row_id": item.source_row_id, **item.features, "Class": item.source_label}
            for item in data_loader.load_demo_transactions(model.metadata)]
    return model, pd.DataFrame(rows)


def _upload(payload: bytes) -> AppTest:
    app = AppTest.from_string("from ui.views.batch import show_batch_analysis\nshow_batch_analysis()", default_timeout=20).run()
    if not getattr(app, "file_uploader", None):
        pytest.skip("This version of Streamlit's AppTest cannot upload files.")
    app.file_uploader[0].set_value(("upload.csv", payload, "text/csv")).run()
    assert not app.exception, [item.message for item in app.exception]
    return app


def test_batch_uses_one_local_prediction_and_exports_exact_results(demo, monkeypatch: pytest.MonkeyPatch) -> None:
    model, rows = demo
    order = model.metadata["feature_names"]
    expected = model.predictor.predict_batch(rows[order])
    pipeline = model.predictor.pipeline
    original_predict_batch = FraudPredictor.predict_batch
    scored_inputs = []

    def record_features(self, features):
        assert self.pipeline is pipeline
        scored_inputs.append(features.copy())
        return original_predict_batch(self, features)

    def local_connection(connect):
        def guarded(sock, address):
            # Windows AppTest uses a loopback socket pair for its asyncio event loop.
            if not isinstance(address, tuple) or not ip_address(address[0]).is_loopback:
                pytest.fail("Batch inference attempted to open a non-loopback connection.")
            return connect(sock, address)
        return guarded

    monkeypatch.setattr(FraudPredictor, "predict_batch", record_features)
    app = _upload(spreadsheet_csv(rows.loc[:, rows.columns[::-1]]))
    assert len(app.dataframe[0].value) == len(rows)
    assert not scored_inputs
    with monkeypatch.context() as local_only:
        local_only.setattr(socket.socket, "connect", local_connection(socket.socket.connect))
        local_only.setattr(socket.socket, "connect_ex", local_connection(socket.socket.connect_ex))
        app.button[0].click().run()
    assert not app.exception and not app.error
    result = app.session_state["batch_csv_result"]
    assert len(scored_inputs) == 1
    pd.testing.assert_frame_equal(scored_inputs[0], rows[order].astype(float), check_exact=True)
    # Independent parallel forest runs can sum the same trees in a different order.
    assert result.table["fraud_score"].tolist() == pytest.approx(expected["fraud_score"].tolist(), abs=1e-14, rel=0)
    assert result.table["predicted_class"].tolist() == expected["predicted_class"].tolist()
    assert result.table["threshold"].tolist() == [model.predictor.threshold] * len(rows)
    all_rows = list(csv.DictReader(StringIO(result.all_csv.decode("utf-8"))))
    flagged = list(csv.DictReader(StringIO(result.flagged_csv.decode("utf-8"))))
    assert [row["source_row_id"] for row in all_rows] == rows["source_row_id"].astype(str).tolist()
    assert [float(row["fraud_score"]) for row in all_rows] == result.table["fraud_score"].tolist()
    assert flagged == [row for row in all_rows if row["predicted_class"] == "1"]
    assert len(app.get("download_button")) == 4
    app.selectbox[0].set_value("Potential Fraud").run()
    assert not app.exception and app.session_state["batch_csv_result"] is result
    assert len(scored_inputs) == 1


@pytest.mark.parametrize(("kind", "message"), [
    ("missing", "Missing required columns V28"),
    ("empty", "The CSV file is empty"),
    ("malformed", "Malformed CSV"),
])
def test_batch_ui_rejects_invalid_csv(demo, kind: str, message: str) -> None:
    _, rows = demo
    data = {"missing": spreadsheet_csv(rows.drop(columns=["V28"])), "empty": b"", "malformed": b'Time,Amount\n"unclosed'}
    app = _upload(data[kind])
    assert any(message in item.value for item in app.error)
    assert not app.button
    assert "batch_csv_result" not in app.session_state
