"""Exercise the FraudShield routes against the saved project artifacts."""

import csv
import json
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from src.predict import FraudPredictor
from ui import data_loader
from ui.views.inference import _prediction_csv

ROOT = Path(__file__).resolve().parents[1]
ROUTES = {
    "": "Dashboard",
    "single-transaction": "Single Transaction Prediction",
    "batch-csv": "Batch CSV Analysis",
    "data-analytics": "Data Analytics",
    "model-performance": "Model Performance",
    "about": "About Project",
}


def _run_page(route: str) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    # AppTest's public switch_page method takes a script path. These routes use callable pages.
    app._page_hash = calc_hash(route)
    app.run()
    assert not app.exception, [item.message for item in app.exception]
    return app


def _button(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception, [item.message for item in app.exception]


@pytest.fixture(scope="module")
def saved_model() -> data_loader.ModelSummary:
    if not (data_loader.MODELS_DIR / data_loader.BEST_MODEL_FILE).exists():
        pytest.skip("The local fitted model is required for this integration test.")
    return data_loader.load_model()


@pytest.mark.parametrize(("route", "label"), ROUTES.items(), ids=ROUTES.values())
def test_six_routes_render_with_sidebar_and_footer(route: str, label: str) -> None:
    app = _run_page(route)
    assert [element.proto.label for element in app.sidebar.get("page_link")] == list(ROUTES.values())
    assert any("<footer class=\"fs-footer\">" in node.proto.body for node in app.get("html"))
    if route:
        assert app.title[0].value == label
    else:
        assert any("<h1>FraudShield AI</h1>" in node.proto.body for node in app.get("html"))


def test_dashboard_uses_saved_counts_and_metrics(saved_model: data_loader.ModelSummary) -> None:
    app = _run_page("")
    eda = json.loads((data_loader.EDA_DIR / "eda_statistics.json").read_bytes())
    counts = eda["source_dataset"]["class_distribution"]
    cards = next(node.proto.body for node in app.get("html") if 'aria-label="Historical dataset statistics"' in node.proto.body)
    for field in ("rows", "genuine_count", "fraudulent_count"):
        assert f"{counts[field]:,}" in cards
    assert f"{counts['fraudulent_count'] / counts['rows']:.4%}" in cards

    report = json.loads((data_loader.EVALUATION_DIR / "test_metrics.json").read_bytes())
    name = report["selected_model"]
    official = report["models"][name]
    trace = json.loads(app.get("plotly_chart")[1].proto.spec)["data"][0]
    assert trace["x"] == [official["metrics"][key] for key in data_loader.METRICS]
    assert saved_model.metadata["model_name"] == name
    assert saved_model.predictor.threshold == official["threshold"]


def test_report_views_render_charts_and_about_guide() -> None:
    analytics = _run_page("data-analytics")
    if "analytics_sections" in analytics.session_state:
        analytics.session_state["analytics_sections"] = "Correlations & PCA"
        analytics.run()
    assert not analytics.exception
    assert any(json.loads(node.proto.spec)["data"][0]["type"] == "heatmap" for node in analytics.get("plotly_chart"))
    assert any("Selected PCA component distributions" == node.value for node in analytics.subheader)

    performance = _run_page("model-performance")
    official = data_loader.load_test_summary()
    trace = json.loads(performance.get("plotly_chart")[0].proto.spec)["data"][0]
    matrix = trace["customdata"]
    metrics = data_loader.load_json_report(data_loader.EVALUATION_DIR / "test_metrics.json")["models"][official.model]["metrics"]
    assert matrix == metrics["confusion_matrix"]
    assert trace["texttemplate"] == "%{text}"
    assert trace["text"] == [
        [f"{label}<br>{count:,}" for label, count in zip(row_labels, row_counts, strict=True)]
        for row_labels, row_counts in zip((("TN", "FP"), ("FN", "TP")), matrix, strict=True)
    ]
    cards = next(node.proto.body for node in performance.get("html") if "Selected model held-out test metrics" in node.proto.body)
    assert f"{metrics['average_precision']:.4f}" in cards
    assert f"{metrics['trapezoidal_pr_auc']:.4f}" in cards

    about = _run_page("about")
    assert any("academic prototype" in node.value for node in about.info)
    assert any(node.label == "College demo guide" for node in about.expander)
    assert any("kaggle.com/datasets/mlg-ulb/creditcardfraud" in node.value for node in about.markdown)


@pytest.mark.parametrize(("sample_index", "button"), [(0, "Genuine example"), (1, "Fraud example"), (2, "Near-cutoff example")])
def test_single_demo_predictions_and_export(
    saved_model: data_loader.ModelSummary, monkeypatch: pytest.MonkeyPatch, sample_index: int, button: str,
) -> None:
    demo = data_loader.load_demo_transactions(saved_model.metadata)[sample_index]
    expected = saved_model.predictor.predict_one(demo.features)
    real_predict_batch = FraudPredictor.predict_batch
    inputs = []

    def record_features(self, features):
        inputs.append(tuple(features.columns))
        return real_predict_batch(self, features)

    monkeypatch.setattr(FraudPredictor, "predict_batch", record_features)
    app = _run_page("single-transaction")
    assert len(app.text_input) == 30
    _button(app, button)
    assert float(app.text_input[0].value) == demo.features["Time"]
    _button(app, "Analyze transaction")
    result = app.session_state["single_transaction_result"]
    assert inputs == [tuple(saved_model.metadata["feature_names"])]
    assert tuple(result.features) == inputs[0] and result.features == demo.features
    # Parallel forest reduction order may vary in the last floating-point digit.
    assert result.score == pytest.approx(expected["fraud_score"], abs=1e-14, rel=0)
    assert result.predicted_class == expected["predicted_class"]
    assert result.predicted_class == (result.score >= result.threshold)
    assert result.threshold == saved_model.metadata["classification_threshold"]
    if demo.id == "near_threshold":
        assert abs(result.score - result.threshold) < 0.02
    assert result.source == demo
    assert len(app.get("download_button")) == 1
    csv_row = next(csv.DictReader(StringIO(_prediction_csv(result))))
    assert float(csv_row["fraud_score"]) == result.score
    assert int(csv_row["predicted_class"]) == result.predicted_class
    assert float(csv_row["classification_threshold"]) == result.threshold
    app.run()
    assert not app.exception and app.session_state["single_transaction_result"] is result
    assert len(inputs) == 1


def test_single_rejects_invalid_input(saved_model: data_loader.ModelSummary) -> None:
    app = _run_page("single-transaction")
    _button(app, "Analyze transaction")
    assert "Enter a value" in app.error[0].value
    _button(app, "Genuine example")
    app.text_input[0].set_value("-1")
    app.text_input[1].set_value("NaN")
    _button(app, "Analyze transaction")
    assert "finite number for Amount" in app.error[0].value
    assert "Time must be zero or greater" in app.error[0].value
    assert "single_transaction_result" not in app.session_state


def test_missing_model_produces_error_without_predictions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(data_loader, "MODELS_DIR", tmp_path)
    for route in ("single-transaction", "batch-csv"):
        app = _run_page(route)
        assert any("finalized model is unavailable" in node.value for node in app.warning)
        assert not app.get("download_button")


def test_saved_model_cache_and_no_fit_at_startup_or_inference(
    saved_model: data_loader.ModelSummary, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    for name in (data_loader.BEST_MODEL_FILE, data_loader.MODEL_METADATA_FILE):
        (tmp_path / name).write_bytes((data_loader.MODELS_DIR / name).read_bytes())
    monkeypatch.setattr(data_loader, "MODELS_DIR", tmp_path)
    artifact = tmp_path / data_loader.BEST_MODEL_FILE
    metadata = tmp_path / data_loader.MODEL_METADATA_FILE
    read_bytes = Path.read_bytes
    artifact_reads = []

    def track_model_read(path: Path) -> bytes:
        if path == artifact:
            artifact_reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", track_model_read)
    fit = Mock(side_effect=AssertionError("The app must use the fitted pipeline."))
    monkeypatch.setattr(Pipeline, "fit", fit)
    monkeypatch.setattr(RandomForestClassifier, "fit", fit)
    restore = Mock(wraps=data_loader.predictor_from_artifact)
    monkeypatch.setattr(data_loader, "predictor_from_artifact", restore)
    data_loader._cached_predictor.clear()
    try:
        _run_page("")
        predictor = data_loader.load_model().predictor
        assert predictor is data_loader.load_model().predictor
        single = _run_page("single-transaction")
        _button(single, "Fraud example")
        _button(single, "Analyze transaction")
        assert single.session_state["single_transaction_result"].predicted_class == 1
        restore.assert_called_once()
        assert artifact_reads == [artifact]
        fit.assert_not_called()

        metadata.write_bytes(read_bytes(metadata) + b"\n")
        assert data_loader.load_model().predictor is not predictor
        assert restore.call_count == 2
        assert artifact_reads == [artifact, artifact]

        artifact.write_bytes(read_bytes(artifact) + b"changed")
        with pytest.raises(ValueError, match="checksum"):
            data_loader.load_model()
        assert restore.call_count == 3
    finally:
        data_loader._cached_predictor.clear()
