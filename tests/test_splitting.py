"""Tests for reproducible, stratified, duplicate-safe transaction splits."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    FEATURE_COLUMNS,
    split_transactions,
    verify_saved_splits,
    write_splits,
)


@pytest.fixture
def transactions() -> pd.DataFrame:
    source_ids = pd.Index(range(1000, 1200), name="source_row_id")
    positions = np.arange(200, dtype=float)
    frame = pd.DataFrame({column: positions for column in FEATURE_COLUMNS}, index=source_ids)
    frame["Class"] = [0] * 160 + [1] * 40
    frame.loc[1001:1017, list(FEATURE_COLUMNS)] = 0.0
    frame.loc[1161:1164, list(FEATURE_COLUMNS)] = 160.0
    frame.loc[1000:1017, "Amount"] = np.nan
    return frame


def test_split_sizes_and_class_proportions(transactions: pd.DataFrame) -> None:
    splits, report = split_transactions(transactions)

    assert report["random_state"] == 42
    assert {name: len(split["y"]) for name, split in splits.items()} == {
        "train": 140,
        "validation": 30,
        "test": 30,
    }
    assert all(split["y"].mean() == pytest.approx(0.20) for split in splits.values())


def test_reproducibility_preserves_raw_values_and_feature_order(transactions: pd.DataFrame) -> None:
    first, first_report = split_transactions(transactions)
    second, second_report = split_transactions(transactions[transactions.columns[::-1]])

    assert first_report == second_report
    for name, split in first.items():
        assert split["X"].columns.tolist() == list(FEATURE_COLUMNS)
        pd.testing.assert_frame_equal(split["X"], second[name]["X"], check_exact=True)
        pd.testing.assert_series_equal(split["y"], second[name]["y"], check_exact=True)
        original_rows = transactions.loc[split["X"].index]
        pd.testing.assert_frame_equal(split["X"], original_rows[list(FEATURE_COLUMNS)], check_exact=True)
        pd.testing.assert_series_equal(split["y"], original_rows["Class"], check_exact=True)


def test_source_ids_and_identical_rows_stay_in_one_partition(transactions: pd.DataFrame) -> None:
    splits, report = split_transactions(transactions)

    membership = pd.concat(
        [split["y"].rename("Class").to_frame().assign(split=name) for name, split in splits.items()]
    )
    assert membership.index.is_unique
    assert membership.index.sort_values().equals(transactions.index)
    for duplicate_ids in (range(1000, 1018), range(1160, 1165)):
        assert membership.loc[list(duplicate_ids), "split"].nunique() == 1
    assert report["duplicates"]["baseline_crossing_groups"] == 2
    assert report["duplicates"]["crossing_groups"] == 0
    assert report["source_row_id_overlap"] == 0


def test_split_rejects_duplicate_source_ids(transactions: pd.DataFrame) -> None:
    transactions.index = [0] * len(transactions)
    with pytest.raises(ValueError, match="unique, non-missing source row ID"):
        split_transactions(transactions)


def test_saved_splits_round_trip_and_detect_wrong_ids(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    source = tmp_path / "transactions.csv"
    processed = tmp_path / "processed"
    report_path = tmp_path / "split_report.json"
    transactions.loc[1042, "Class"] = 2
    transactions.to_csv(source, index=False)
    original = source.read_bytes()

    report = write_splits(source, processed, report_path)

    assert verify_saved_splits(source, processed, report_path) == report
    assert report["source"]["rejected_labels"] == 1
    assert source.read_bytes() == original
    indices_path = processed / "split_indices.npz"
    with np.load(indices_path, allow_pickle=False) as archive:
        indices = {name: archive[name] for name in archive.files}
    assert 42 not in np.concatenate(list(indices.values()))
    indices["train"][0] = indices["test"][0]
    np.savez_compressed(indices_path, **indices)
    with pytest.raises(ValueError, match="Saved source row IDs differ for the train split"):
        verify_saved_splits(source, processed, report_path)
