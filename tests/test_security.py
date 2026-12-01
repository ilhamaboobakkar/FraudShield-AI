"""Regression checks for upload restrictions, error messages, and local configuration."""

import csv
import tomllib
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from src.predict import FraudPredictor
from src.preprocessing import FEATURE_COLUMNS
from tests.test_app import _button, _run_page
from ui import components, theme
from ui.batch_data import MAX_COLUMNS, ROW_LIMIT_ENV, CSVValidationError, read_batch_csv, spreadsheet_csv
from ui.data_loader import load_demo_transactions, load_model
from ui.views import batch, dashboard


@pytest.fixture(scope="module")
def bundled_csv() -> bytes:
    demos = load_demo_transactions(load_model().metadata)
    return spreadsheet_csv(pd.DataFrame([item.features for item in demos]))


def _upload(app, name: str, content: bytes) -> None:
    if not getattr(app, "file_uploader", None):
        pytest.skip("This version of AppTest does not support file uploads.")
    app.file_uploader[0].set_value((name, content, "text/csv")).run()
    assert not app.exception


def test_browser_error_details_are_disabled() -> None:
    config = tomllib.loads((theme.PROJECT_ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showErrorDetails"] == "none"


def test_deployment_config_leaves_bind_settings_to_the_host() -> None:
    config = tomllib.loads((theme.PROJECT_ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert {"address", "port"}.isdisjoint(config["server"])


def test_upload_rejects_non_csv_before_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _run_page("batch-csv")
    parse = Mock(side_effect=AssertionError("Non-CSV uploads must not reach the parser."))
    monkeypatch.setattr(batch, "read_batch_csv", parse)
    _upload(app, "sample.joblib", b"benign placeholder")
    parse.assert_not_called()
    assert any(".csv extension" in alert.value for alert in app.error)
    assert "batch_csv_result" not in app.session_state


def test_csv_content_is_parsed_as_text_only() -> None:
    with pytest.raises(CSVValidationError, match="binary data"):
        read_batch_csv(b"binary\0data", FEATURE_COLUMNS, max_bytes=100)


def test_csv_with_excessive_columns_is_rejected_without_echoing_headers() -> None:
    header = ",".join(f"untrusted_header_{n}" for n in range(MAX_COLUMNS + 1))
    with pytest.raises(CSVValidationError, match="256-column limit") as failure:
        read_batch_csv(header.encode(), FEATURE_COLUMNS, max_bytes=100_000)
    assert "untrusted_header" not in str(failure.value)


def test_lowered_row_limit_discards_cached_batch(bundled_csv: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROW_LIMIT_ENV, "3")
    app = _run_page("batch-csv")
    _upload(app, "demo.csv", bundled_csv)
    _button(app, "Analyze CSV")
    assert "batch_csv_result" in app.session_state

    monkeypatch.setenv(ROW_LIMIT_ENV, "2")
    app.run()
    assert not app.exception
    assert any("2-row limit" in alert.value for alert in app.error)
    assert "batch_csv_result" not in app.session_state


def test_invalid_limit_configuration_uses_safe_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROW_LIMIT_ENV, "example-sensitive-setting")
    app = _run_page("batch-csv")
    assert any(ROW_LIMIT_ENV in alert.value for alert in app.error)
    assert all("example-sensitive-setting" not in alert.value for alert in app.error)


def test_spreadsheet_export_handles_control_and_format_prefixes() -> None:
    fields = ["\u202e=1+1", " \x1f+1", "\u202f\u2066@SUM(1,2)", "normal text"]
    export = spreadsheet_csv(pd.DataFrame({"row_id": fields, "V1": [-1.0] * len(fields)}))
    rows = list(csv.DictReader(StringIO(export.decode("utf-8"))))
    assert [row["row_id"] for row in rows] == [*("'" + field for field in fields[:-1]), fields[-1]]
    assert [row["V1"] for row in rows] == ["-1.0"] * len(fields)


def test_parser_failure_hides_raw_exception(bundled_csv: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "read_batch_csv", Mock(side_effect=ValueError("example-sensitive-detail")))
    app = _run_page("batch-csv")
    _upload(app, "demo.csv", bundled_csv)
    assert any("could not be validated" in alert.value for alert in app.error)
    assert all("example-sensitive-detail" not in alert.value for alert in app.error)


def test_inference_failure_hides_exception_and_clears_result(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _run_page("single-transaction")
    _button(app, "Genuine example")
    _button(app, "Analyze transaction")
    assert "single_transaction_result" in app.session_state

    monkeypatch.setattr(FraudPredictor, "predict_one", Mock(side_effect=ValueError("example-sensitive-detail")))
    _button(app, "Analyze transaction")
    assert any("could not score" in alert.value for alert in app.error)
    assert all("example-sensitive-detail" not in alert.value for alert in app.error)
    assert "single_transaction_result" not in app.session_state
    assert not app.get("download_button")


def test_dashboard_hides_missing_artifact_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dashboard, "load_dataset", Mock(side_effect=FileNotFoundError("example-sensitive-path")))
    app = _run_page("")
    assert any("Historical statistics unavailable" in alert.value for alert in app.warning)
    assert all("example-sensitive-path" not in alert.value for alert in app.warning)


def test_missing_optional_branding_does_not_block_startup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(theme, "PROJECT_ROOT", tmp_path)
    for module in (theme, components):
        monkeypatch.setattr(module, "APP_ICON", tmp_path / "absent.png")
    app = _run_page("")
    assert any("<h1>FraudShield AI</h1>" in node.proto.body for node in app.get("html"))
