"""Exercise the dataset schema checks with a tiny in-memory fixture."""

import pandas as pd
import pytest

from src.check_dataset import validate_schema


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Provide two rows for schema tests without reading the project dataset."""
    data = {f"V{i}": [0.0, 0.0] for i in range(1, 29)}
    return pd.DataFrame({"Time": [0, 1], **data, "Amount": [10.0, 25.0], "Class": [0, 1]})


def test_valid_schema(transactions: pd.DataFrame) -> None:
    validate_schema(transactions)


def test_missing_column(transactions: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Missing required columns: V28"):
        validate_schema(transactions.drop(columns="V28"))


@pytest.mark.parametrize("labels", [[0, 2], [0, None], [False, True]])
def test_invalid_class_labels(
    transactions: pd.DataFrame, labels: list[int | bool | None]
) -> None:
    with pytest.raises(ValueError, match="Class must contain only 0"):
        validate_schema(transactions.assign(Class=labels))
