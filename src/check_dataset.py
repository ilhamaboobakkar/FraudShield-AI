"""Validate the local credit card transactions CSV and report its class balance."""

import sys
from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
REQUIRED_COLUMNS = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class")


def validate_schema(transactions: pd.DataFrame) -> None:
    """Raise ValueError if required columns, transaction rows, or labels are invalid."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in transactions]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}.")

    if transactions.empty:
        raise ValueError("The CSV has column headers but no transaction rows.")

    labels = transactions["Class"]
    if (
        not is_numeric_dtype(labels)
        or is_bool_dtype(labels)
        or not labels.isin([0, 1]).all()
    ):
        raise ValueError(
            "Class must contain only 0 (genuine) or 1 (fraud). "
            "Missing labels are invalid."
        )


def main(dataset_path: Path = DATASET_PATH) -> int:
    """Read and report on the CSV, returning a nonzero exit code on failure."""
    try:
        transactions = pd.read_csv(dataset_path)
        rows, columns = transactions.shape
        print(f"Rows: {rows:,}")
        print(f"Columns: {columns:,}")
        print(f"Missing values: {transactions.isna().sum().sum():,}")
        print(f"Duplicate rows: {transactions.duplicated().sum():,}")
        validate_schema(transactions)
    except FileNotFoundError:
        print(f"Dataset error: File not found at {dataset_path}.", file=sys.stderr)
        print("Place the Kaggle creditcard.csv in the data directory.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Dataset error: {error}", file=sys.stderr)
        return 1

    labels = transactions["Class"]
    genuine = int(labels.eq(0).sum())
    fraud = int(labels.eq(1).sum())
    print(f"Genuine transactions (Class 0): {genuine:,}")
    print(f"Fraudulent transactions (Class 1): {fraud:,}")
    print(f"Fraud percentage: {fraud / rows:.4%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
