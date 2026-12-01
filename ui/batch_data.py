"""Validate local CSV inputs and prepare spreadsheet-safe batch exports."""

import csv
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO, StringIO, TextIOWrapper
from os import environ

import numpy as np
import pandas as pd

MAX_ROWS = 50_000
MAX_COLUMNS = 256
ROW_LIMIT_ENV = "FRAUDSHIELD_MAX_BATCH_ROWS"
_ID_NAMES = {"id", "rowid", "sourcerowid", "transactionid", "inputrow", "index", "unnamed:0"}


class CSVValidationError(ValueError):
    """An input validation message that can be shown to the uploader."""


def batch_row_limit() -> int:
    try:
        limit = int(environ.get(ROW_LIMIT_ENV, str(MAX_ROWS)))
        if 1 <= limit <= MAX_ROWS:
            return limit
    except ValueError:
        pass
    raise ValueError(f"Set {ROW_LIMIT_ENV} to a whole number from 1 to {MAX_ROWS:,}.")


@dataclass(frozen=True)
class BatchInput:
    features: pd.DataFrame
    identifiers: pd.DataFrame
    labels: pd.Series | None
    ignored_columns: int

    def original_columns(self, limit: int | None = None) -> pd.DataFrame:
        frame = pd.concat([self.identifiers.iloc[:limit], self.features.iloc[:limit]], axis=1, copy=False)
        if self.labels is not None:
            frame["Class"] = self.labels.iloc[:limit]
        return frame


def _inspect_csv(payload: bytes, max_rows: int) -> tuple[list[str], int]:
    if not payload.strip():
        raise CSVValidationError("The CSV file is empty.")
    if b"\x00" in payload:
        raise CSVValidationError("The CSV contains binary data or an unsupported encoding. Save it as UTF-8.")

    with TextIOWrapper(BytesIO(payload), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next((row for row in reader if row), None)
            if header is None:
                raise CSVValidationError("The CSV file is empty.")
            if len(header) > MAX_COLUMNS:
                raise CSVValidationError(f"The CSV exceeds the {MAX_COLUMNS}-column limit.")
            header = [name.strip() for name in header]
            counts = Counter(name.casefold() for name in header)
            duplicates = [str(index) for index, name in enumerate(header, 1) if counts[name.casefold()] > 1]
            if duplicates:
                raise CSVValidationError(f"Duplicate column headers found at positions {', '.join(duplicates)}.")

            rows = 0
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise CSVValidationError(f"Malformed CSV at line {reader.line_num}. Expected {len(header)} fields, found {len(row)}.")
                rows += 1
                if rows > max_rows:
                    raise CSVValidationError(f"The CSV exceeds the {max_rows:,}-row limit.")
        except UnicodeDecodeError as error:
            raise CSVValidationError("Save the CSV as UTF-8 and try again.") from error
        except csv.Error as error:
            raise CSVValidationError(f"Malformed CSV near line {reader.line_num}. Check quoting and field lengths.") from error

    if not rows:
        raise CSVValidationError("The CSV has a header and no transactions.")
    return header, rows


def _numeric_column(column: pd.Series, name: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(column):
        raise CSVValidationError(f"Invalid numeric value in {name}, data row 1.")
    values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64)
    invalid = np.flatnonzero(~np.isfinite(values))
    if invalid.size:
        row = int(invalid[0])
        raw = str(column.iloc[row]).strip().casefold()
        if raw in {"", "na", "n/a", "nan", "null", "none"}:
            problem = "Missing or NaN value"
        elif np.isinf(values[row]):
            problem = "Infinite value"
        else:
            problem = "Invalid numeric value"
        raise CSVValidationError(f"{problem} in {name}, data row {row + 1:,}.")
    if name in ("Time", "Amount"):
        negative = np.flatnonzero(values < 0)
        if negative.size:
            raise CSVValidationError(f"{name} must be zero or greater, data row {int(negative[0]) + 1:,}.")
    return values


def read_batch_csv(payload: bytes, feature_order: Sequence[str], *, max_bytes: int, max_rows: int = MAX_ROWS) -> BatchInput:
    """Read UTF-8 CSV data in memory and return model-ready features in metadata order."""
    if len(payload) > max_bytes:
        raise CSVValidationError(f"The CSV exceeds the configured {max_bytes / 1024**2:g} MB upload limit.")
    header, rows = _inspect_csv(payload, max_rows)
    missing = [feature for feature in feature_order if feature not in header]
    if missing:
        raise CSVValidationError(f"Missing required columns {', '.join(missing)}.")
    identifiers = [name for name in header if re.sub(r"[\s_-]+", "", name.casefold()) in _ID_NAMES or not name]
    required = [*identifiers, *feature_order]
    if "Class" in header:
        required.append("Class")

    # A blank header is a common representation of an exported DataFrame index.
    # Give it a name so pandas can select it alongside the model features.
    if "" in identifiers:
        unnamed = "Input index"
        while unnamed in header:
            unnamed += "_"
        header[header.index("")] = unnamed
        identifiers[identifiers.index("")] = unnamed
        required[required.index("")] = unnamed
    try:
        table = pd.read_csv(BytesIO(payload), encoding="utf-8-sig", header=0, names=header, usecols=required,
                            dtype={name: str for name in identifiers}, keep_default_na=False, float_precision="round_trip",
                            skip_blank_lines=True)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        raise CSVValidationError("The CSV could not be parsed. Check its header, delimiters, and quoting.") from error
    if len(table) != rows:
        raise CSVValidationError("The CSV row count changed during parsing. Check for whitespace-only rows and quoting.")

    features = pd.DataFrame({name: _numeric_column(table[name], name) for name in feature_order})
    labels = None
    if "Class" in required:
        labels = _numeric_column(table["Class"], "Class")
        invalid = np.flatnonzero(~np.isin(labels, [0, 1]))
        if invalid.size:
            raise CSVValidationError(f"Class accepts only 0 or 1, data row {int(invalid[0]) + 1:,}.")
        labels = pd.Series(labels.astype(np.int8), name="Class")
    ids = table.loc[:, identifiers] if identifiers else pd.DataFrame({"row_id": np.arange(1, rows + 1)})
    return BatchInput(features, ids, labels, len(header) - len(required))


def _safe_csv_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    for char in normalized:
        category = unicodedata.category(char)
        if category == "Cc":
            return "'" + value
        if char.isspace() or category == "Cf":
            continue
        if char in "=+-@":
            return "'" + value
        break
    return value


def spreadsheet_csv(frame: pd.DataFrame) -> bytes:
    """Escape formula-like text and quote every field without changing in-app values."""
    # Replacing escaped columns leaves the shared numeric blocks untouched.
    safe = frame.copy(deep=False)
    for name in safe.select_dtypes(include=["object", "string"]):
        safe[name] = safe[name].map(lambda value: _safe_csv_text(value) if isinstance(value, str) else value)
    safe.columns = [_safe_csv_text(name) for name in safe.columns]
    buffer = StringIO(newline="")
    safe.to_csv(buffer, index=False, quoting=csv.QUOTE_ALL)
    return buffer.getvalue().encode("utf-8")
