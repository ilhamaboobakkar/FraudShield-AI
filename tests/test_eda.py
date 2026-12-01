"""Check the EDA inputs, training scope, statistics, and export workflow."""

import json
from hashlib import file_digest
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import eda, eda_charts
from src.preprocessing import FEATURE_COLUMNS, SPLIT_INDICES_FILE

PNG_FILES = (
    "01_class_distribution.png",
    "02_fraud_percentage.png",
    "03_transaction_amount_distribution.png",
    "04_amount_by_class_boxplot.png",
    "05_transaction_time_distribution.png",
    "06_correlation_heatmap.png",
    "07_top_features_correlated_with_fraud.png",
    "08_selected_pca_feature_distributions.png",
    "09_amount_outlier_boxplot.png",
    "10_amount_vs_time_scatter.png",
)


class EdaFixture(NamedTuple):
    source: Path
    processed: Path
    split_report: Path
    features: pd.DataFrame
    labels: pd.Series


@pytest.fixture
def inputs(tmp_path: Path) -> EdaFixture:
    labels = pd.Series([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1], name="Class")
    position = np.arange(len(labels), dtype=float)
    features = pd.DataFrame({column: np.sin(position + offset) for offset, column in enumerate(FEATURE_COLUMNS)})
    features["Time"] = 3600 * position
    features["Amount"] = position**2
    source = tmp_path / "creditcard.csv"
    features.assign(Class=labels).to_csv(source, index=False)

    processed = tmp_path / "processed"
    processed.mkdir()
    train = features.iloc[:12]
    train_labels = labels.iloc[:12]
    joblib.dump({"X": train, "y": train_labels}, processed / "train.joblib")
    np.savez_compressed(processed / SPLIT_INDICES_FILE, train=train.index.to_numpy())

    with source.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    splits = {}
    for name, section in (("train", labels.iloc[:12]), ("validation", labels.iloc[12:15]), ("test", labels.iloc[15:])):
        splits[name] = {
            "rows": len(section),
            "class_distribution": {"genuine": {"count": int(section.eq(0).sum())},
                                   "fraudulent": {"count": int(section.eq(1).sum())}},
        }
    split_report = tmp_path / "split_report.json"
    split_report.write_text(json.dumps({
        "source": {"sha256": digest}, "feature_columns": list(FEATURE_COLUMNS), "random_state": 42, "splits": splits
    }), encoding="utf-8")
    return EdaFixture(source, processed, split_report, train, train_labels)


@pytest.mark.parametrize(("values", "genuine", "fraud", "ratio"), [
    ([0, 0, 1], 2, 1, 2.0),
    ([0, 0, 0], 3, 0, None),
    ([1, 1], 0, 2, None),
])
def test_class_counts_and_fraud_prevalence(values, genuine, fraud, ratio) -> None:
    summary = eda.class_distribution(pd.Series(values))
    assert summary["genuine_count"] == genuine
    assert summary["fraudulent_count"] == fraud
    assert summary["fraud_percentage"] == pytest.approx(100 * fraud / len(values))
    assert summary["majority_to_minority_ratio"] == ratio


@pytest.mark.parametrize("values", [[0, 2], [0, np.nan], [0, np.inf], [False, True], ["0", "1"], []])
def test_invalid_class_labels_are_rejected(values) -> None:
    with pytest.raises(ValueError, match="Class must contain numeric"):
        eda.class_distribution(pd.Series(values))


def test_loads_only_saved_training_bundle(inputs: EdaFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    original_load = joblib.load
    opened = []

    def checked_load(path: Path):
        opened.append(path)
        assert path == inputs.processed / "train.joblib"
        return original_load(path)

    monkeypatch.setattr(eda.joblib, "load", checked_load)
    bundle = eda._load_training_split(inputs.processed)
    pd.testing.assert_frame_equal(bundle["X"], inputs.features)
    pd.testing.assert_series_equal(bundle["y"], inputs.labels)
    assert opened == [inputs.processed / "train.joblib"]


def test_summary_writes_reproducible_outputs_and_uses_training_only(inputs: EdaFixture, tmp_path: Path) -> None:
    before = inputs.source.read_bytes()
    first, second = tmp_path / "first", tmp_path / "second"
    summary = eda.run_summary(inputs.source, inputs.processed, inputs.split_report, first)
    assert eda.run_summary(inputs.source, inputs.processed, inputs.split_report, second) == summary
    assert inputs.source.read_bytes() == before
    assert summary["source_dataset"]["shape"] == {"rows": 18, "columns": 31}
    assert summary["training_eda"]["shape"] == {"rows": 12, "columns": 31}
    assert summary["source_dataset"]["class_distribution"]["fraudulent_count"] == 5
    assert summary["training_eda"]["class_distribution"]["fraudulent_count"] == 3
    assert summary["training_eda"]["numeric_statistics"]["Amount"]["max"] == inputs.features["Amount"].max()
    assert (first / "charts").is_dir()
    for filename in (eda.STATISTICS_FILE, eda.CLASS_DISTRIBUTION_FILE):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    table = pd.read_csv(first / eda.CLASS_DISTRIBUTION_FILE)
    assert len(table) == 8
    assert table.loc[table["class"].eq(1)].set_index("partition")["count"].to_dict() == {
        "full_dataset": 5, "train": 3, "validation": 1, "test": 1
    }


def test_training_statistics_ignore_missing_values_and_rank_pearson_correlations(inputs: EdaFixture) -> None:
    features = inputs.features.copy()
    features["V7"] = inputs.labels.astype(float)
    features.loc[0, "V7"] = np.nan
    stats = eda.training_statistics(features, inputs.labels)
    assert stats["missing_values_per_column"]["V7"] == 1
    assert stats["numeric_statistics"]["V7"]["observed_count"] == 11
    assert stats["correlations"]["with_class"]["V7"] == pytest.approx(1.0)
    assert stats["correlations"]["top_10_by_absolute_class_correlation"][0]["feature"] == "V7"
    assert eda.amount_iqr_outliers(pd.Series([1.0, 1.0, 1.0, 1.0, 100.0, np.nan]))["outlier_count"] == 1


def test_missing_csv_leaves_output_directory_uncreated(inputs: EdaFixture, tmp_path: Path) -> None:
    outputs = tmp_path / "missing-output"
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        eda.run_summary(tmp_path / "missing.csv", inputs.processed, inputs.split_report, outputs)
    assert not outputs.exists()


def test_summary_rejects_source_fingerprint_mismatch(inputs: EdaFixture, tmp_path: Path) -> None:
    inputs.source.write_bytes(inputs.source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        eda.run_summary(inputs.source, inputs.processed, inputs.split_report, tmp_path / "outputs")


@pytest.mark.parametrize("format", ["npy", "broken_zip", "wrong_ids"])
def test_training_loader_rejects_invalid_index_archives(inputs: EdaFixture, format: str) -> None:
    indices = inputs.processed / SPLIT_INDICES_FILE
    if format == "broken_zip":
        indices.write_bytes(b"PK\x03\x04broken")
    elif format == "npy":
        with indices.open("wb") as stream:
            np.save(stream, inputs.features.index.to_numpy())
    else:
        np.savez_compressed(indices, train=np.arange(12) + 1)
    with pytest.raises(ValueError, match="training index archive|saved training row IDs"):
        eda._load_training_split(inputs.processed)


def test_chart_export_writes_ten_readable_pngs_and_offline_html(inputs: EdaFixture, tmp_path: Path) -> None:
    output_dir = tmp_path / "charts"
    paths = eda.run_charts(inputs.processed, output_dir)
    assert tuple(path.name for path in paths) == (*PNG_FILES, "10_amount_vs_time_scatter.html")
    for path in paths[:-1]:
        with Image.open(path) as png:
            assert png.format == "PNG"
            assert min(png.info["dpi"]) >= 200
            assert png.width > 1000 and png.height > 1000
            png.verify()
    assert 'id="amount-vs-time"' in paths[-1].read_text(encoding="utf-8")


def test_scatter_sampling_is_reproducible_and_keeps_every_fraud(inputs: EdaFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eda_charts, "SCATTER_GENUINE_LIMIT", 4)
    first = eda_charts._scatter_sample(inputs.features, inputs.labels)
    second = eda_charts._scatter_sample(inputs.features, inputs.labels)
    pd.testing.assert_frame_equal(first, second)
    assert first.index[first["Class"].eq(1)].equals(inputs.labels.index[inputs.labels.eq(1)])
    assert int(first["Class"].eq(0).sum()) == 4
    assert "4 sampled genuine" in eda_charts._sample_caption(first)
    assert "Seed 42" in eda_charts._sample_caption(first)
