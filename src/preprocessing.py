"""Inspect and clean transaction data without fitting on the full dataset."""

import argparse
import json
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypedDict

import joblib
import numpy as np
import pandas as pd
import sklearn
from pandas.api.types import is_any_real_numeric_dtype
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from .check_dataset import DATASET_PATH, REQUIRED_COLUMNS, validate_schema

REPORT_PATH = DATASET_PATH.parents[1] / "outputs" / "data_quality_report.json"
PREPROCESSING_REPORT_PATH = REPORT_PATH.with_name("preprocessing_report.json")
SPLIT_REPORT_PATH = REPORT_PATH.with_name("split_report.json")
PROCESSED_DIR = DATASET_PATH.parent / "processed"
FEATURE_COLUMNS = REQUIRED_COLUMNS[:-1]
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLIT_SEED = 42
SPLIT_INDICES_FILE = "split_indices.npz"
DUPLICATE_NOTE = (
    "Rows are counted as duplicates when all columns match an earlier row. "
    "Separate purchases can have the same recorded values. Deleting those rows "
    "could discard genuine purchases and change the observed class balance."
)


class TransactionSplit(TypedDict):
    X: pd.DataFrame
    y: pd.Series


def inspect_dataset(
    dataset_path: Path = DATASET_PATH, report_path: Path = REPORT_PATH
) -> dict[str, Any]:
    """Read the CSV, print a preview, and save and return the inspection results.

    A readable CSV with validation errors still gets a report. An unreadable CSV
    raises an exception before the report is written.
    """
    transactions = _read_dataset_for_report(dataset_path, report_path)
    rows, columns = transactions.shape
    features = transactions.drop(columns="Class", errors="ignore")
    numeric_features = features.select_dtypes(include="number")
    non_numeric_features = [
        column for column in features if column not in numeric_features
    ]
    categorical_features = features.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    non_finite_counts = {
        column: int((~np.isfinite(values)).sum())
        for column, values in numeric_features.items()
    }

    errors: list[str] = []
    class_distribution = None
    try:
        validate_schema(transactions)
    except ValueError as error:
        errors.append(str(error))
    else:
        class_distribution = _summarize_classes(transactions["Class"])

    if non_numeric_features:
        errors.append(f"Non-numeric feature columns: {', '.join(non_numeric_features)}.")
    columns_with_non_finite_values = [
        column for column, count in non_finite_counts.items() if count
    ]
    if columns_with_non_finite_values:
        errors.append(
            "Feature columns with missing or infinite values: "
            f"{', '.join(columns_with_non_finite_values)}."
        )

    if features.shape[1] == 0:
        encoding_note = "The CSV has no feature columns to assess for encoding."
    elif non_numeric_features:
        encoding_note = (
            "Review non-numeric features to distinguish categories from invalid values "
            "before deciding whether to encode them."
        )
    else:
        encoding_note = "All feature columns are numeric, so categorical encoding is unnecessary."

    report = {
        "dataset": dataset_path.name,
        "shape": {"rows": rows, "columns": columns},
        "columns": transactions.columns.tolist(),
        "dtypes": transactions.dtypes.astype(str).to_dict(),
        "missing_values_per_column": {
            column: int(count) for column, count in transactions.isna().sum().items()
        },
        "exact_duplicate_rows": int(transactions.duplicated().sum()),
        "duplicate_note": DUPLICATE_NOTE,
        "non_finite_values_per_numeric_feature": non_finite_counts,
        "non_numeric_features": non_numeric_features,
        "categorical_feature_candidates": categorical_features,
        "encoding_note": encoding_note,
        "class_distribution": class_distribution,
        "validation": {
            "passed": not errors,
            "missing_columns": [column for column in REQUIRED_COLUMNS if column not in transactions],
            "unexpected_columns": [column for column in transactions if column not in REQUIRED_COLUMNS],
            "errors": errors,
        },
    }

    _write_report(report, report_path)
    _print_summary(transactions, report)
    print(f"\nReport saved to {report_path}")
    return report


def validate_numeric_features(features: pd.DataFrame) -> None:
    """Require uniquely named, real numeric features and reject infinities.

    Missing values are allowed until an imputer fitted on training data can
    fill them.
    """
    if not features.columns.is_unique:
        raise ValueError("Feature column names must be unique.")
    if "Class" in features.columns:
        raise ValueError("Pass feature columns only. Class is the target.")
    if len(features.columns) == 0:
        raise ValueError("Provide at least one feature column.")
    if not all(isinstance(column, str) for column in features.columns):
        raise ValueError("Feature column names must be strings.")

    non_numeric = [
        column for column, values in features.items()
        if not is_any_real_numeric_dtype(values.dtype)
    ]
    if non_numeric:
        raise ValueError(f"Feature columns must be real numeric values: {', '.join(non_numeric)}.")

    infinite = [column for column, values in features.items() if np.isinf(values).any()]
    if infinite:
        raise ValueError(f"Feature columns contain infinite values: {', '.join(infinite)}.")


def clean_transactions(transactions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter invalid labels, validate retained features, and report cleaning decisions.

    This row-level cleaning is safe before a split. The returned frame preserves
    column order and row indices and leaves missing feature values for later imputation.
    """
    if not transactions.columns.is_unique:
        raise ValueError("Transaction column names must be unique.")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in transactions]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}.")

    labels = transactions["Class"]
    missing_labels = labels.isna()
    numeric_labels = labels
    if not is_any_real_numeric_dtype(labels.dtype):
        # CSV type inference can leave valid labels as text when a column contains typos.
        # Parsing strings also keeps booleans from being accepted as 0 or 1.
        numeric_labels = pd.to_numeric(labels.astype("string"), errors="coerce")
    valid_labels = numeric_labels.isin([0, 1])

    cleaned = transactions.loc[valid_labels].copy()
    cleaned["Class"] = numeric_labels.loc[valid_labels].astype("int64")
    retained_features = cleaned.drop(columns="Class")
    validate_numeric_features(retained_features)

    missing_before = {
        column: int(count) for column, count in transactions.isna().sum().drop("Class").items()
    }
    missing_after = {
        column: int(count) for column, count in retained_features.isna().sum().items()
    }
    features_to_impute = [column for column, count in missing_after.items() if count]
    report = {
        "input_rows": len(transactions),
        "retained_rows": len(cleaned),
        "feature_columns": retained_features.columns.tolist(),
        "missing_feature_values_before_label_filtering": missing_before,
        "missing_feature_values_after_label_filtering": missing_after,
        "target_label_policy": "Keep numeric 0 or 1, including equivalent numeric text.",
        "target_labels": {
            "missing": int(missing_labels.sum()),
            "invalid": int((~missing_labels & ~valid_labels).sum()),
            "rejected_rows": len(transactions) - len(cleaned),
        },
        "duplicates": {
            "exact_rows_after_first_occurrence": int(transactions.duplicated().sum()),
            "removed_rows": 0,
            "policy": "Retain repeated transactions.",
            "reason": DUPLICATE_NOTE,
        },
        "feature_validation": "Retained features have real numeric dtypes and no infinities.",
        "imputation": {
            "strategy": "median",
            "fit_on": "Training features only, after splitting.",
            "fitted": False,
            "features_with_missing_values": features_to_impute,
            "status": "deferred_until_split" if features_to_impute else "not_needed",
        },
    }
    return cleaned, report


def validate_imputation_training_features(training_features: pd.DataFrame) -> None:
    """Require observations in each training feature so its median can be learned."""
    validate_numeric_features(training_features)
    if training_features.empty:
        raise ValueError("Provide at least one training row to fit the imputer.")

    all_missing = training_features.columns[training_features.isna().all()].tolist()
    if all_missing:
        raise ValueError(f"No observed training values for features: {', '.join(all_missing)}.")


def fit_feature_imputer(training_features: pd.DataFrame) -> SimpleImputer:
    """Learn medians from the training split's features only."""
    validate_imputation_training_features(training_features)
    return SimpleImputer(strategy="median").fit(training_features)


def transform_features(features: pd.DataFrame, imputer: SimpleImputer) -> pd.DataFrame:
    """Fill missing features using the already fitted training medians."""
    validate_numeric_features(features)
    if imputer.strategy != "median":
        raise ValueError("Use a median imputer fitted on the training features.")
    check_is_fitted(imputer, attributes=("statistics_", "feature_names_in_"))
    if features.columns.tolist() != imputer.feature_names_in_.tolist():
        raise ValueError("Feature names and order must match those used to fit the imputer.")

    if not features.isna().any().any():
        return features.copy()

    values = imputer.transform(features)
    return pd.DataFrame(values, columns=features.columns, index=features.index)


def write_preprocessing_report(
    dataset_path: Path = DATASET_PATH, report_path: Path = PREPROCESSING_REPORT_PATH
) -> dict[str, Any]:
    """Run pre-split cleaning on the source CSV and persist only its report."""
    transactions = _read_dataset_for_report(dataset_path, report_path)
    _, report = clean_transactions(transactions)
    report = {"dataset": dataset_path.name, **report}
    try:
        previous_report = json.loads(report_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        previous_report = None
    if isinstance(previous_report, dict):
        feature_details = previous_report.pop("feature_preprocessing", None)
        if previous_report == report and feature_details is not None:
            report["feature_preprocessing"] = feature_details
    _write_report(report, report_path)
    return report


def split_transactions(
    transactions: pd.DataFrame,
) -> tuple[dict[str, TransactionSplit], dict[str, Any]]:
    """Split cleaned rows with stable source IDs and retain identical rows together."""
    if not transactions.columns.is_unique:
        raise ValueError("Transaction column names must be unique.")
    if transactions.index.nlevels != 1 or not transactions.index.is_unique or transactions.index.hasnans:
        raise ValueError("Each transaction must have a unique, non-missing source row ID.")
    validate_schema(transactions)
    features = transactions.loc[:, list(FEATURE_COLUMNS)]
    validate_numeric_features(features)
    labels = transactions["Class"]
    class_codes = labels.to_numpy(dtype=np.intp)

    # Exact equality across the features and label defines a group, including missing values.
    group_ids = (
        transactions.groupby(list(REQUIRED_COLUMNS), sort=False, dropna=False)
        .ngroup()
        .to_numpy(dtype=np.intp)
    )
    group_sizes = np.bincount(group_ids)
    group_classes = np.empty(len(group_sizes), dtype=np.intp)
    group_classes[group_ids] = class_codes
    if (np.bincount(group_classes, minlength=2) < 3).any():
        raise ValueError("Each class needs at least three distinct groups for three stratified splits.")

    positions = np.arange(len(transactions))
    train, holdout = train_test_split(
        positions, test_size=0.30, stratify=class_codes, random_state=SPLIT_SEED
    )
    validation, test = train_test_split(
        holdout, test_size=0.50, stratify=class_codes[holdout], random_state=SPLIT_SEED
    )
    baseline = (train, validation, test)
    quotas = np.array([np.bincount(class_codes[rows], minlength=2) for rows in baseline])
    if (quotas == 0).any():
        raise ValueError("The 70/15/15 stratified allocation must include both classes in each split.")

    baseline_crossings = _crossing_groups(group_ids, len(group_sizes), baseline)
    if baseline_crossings.any():
        row_assignments = _allocate_groups(group_classes, group_sizes, quotas)[group_ids]
        positions_by_split = tuple(
            np.flatnonzero(row_assignments == split_number)
            for split_number in range(len(SPLIT_FRACTIONS))
        )
    else:
        positions_by_split = tuple(np.sort(rows) for rows in baseline)

    crossings = _crossing_groups(group_ids, len(group_sizes), positions_by_split)
    if crossings.any():
        raise ValueError("Identical transactions were assigned to multiple splits.")
    splits = {
        name: TransactionSplit(X=features.iloc[rows], y=labels.iloc[rows])
        for name, rows in zip(SPLIT_FRACTIONS, positions_by_split, strict=True)
    }
    combined_index = splits["train"]["X"].index.append(
        [splits[name]["X"].index for name in ("validation", "test")]
    )
    if len(combined_index) != len(transactions) or not combined_index.is_unique:
        raise ValueError("Source row IDs must appear exactly once across the splits.")

    report = {
        "random_state": SPLIT_SEED,
        "target_fractions": SPLIT_FRACTIONS.copy(),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": "Class",
        "retained_rows": len(transactions),
        "source_row_id_overlap": 0,
        "duplicates": {
            "policy": "Keep all rows and assign identical features and labels to one split.",
            "method": (
                "Use two-stage stratification to set per-class row counts. If duplicates "
                "cross the baseline split, allocate repeated groups together and fill "
                "remaining per-class slots with singleton rows."
            ),
            "identical_groups": int((group_sizes > 1).sum()),
            "duplicate_rows_after_first_occurrence": len(transactions) - len(group_sizes),
            "baseline_crossing_groups": int(baseline_crossings.sum()),
            "baseline_rows_in_crossing_groups": int(group_sizes[baseline_crossings].sum()),
            "crossing_groups": int(crossings.sum()),
        },
        "splits": {
            name: {
                "rows": len(split["y"]),
                "fraction_of_retained_rows": len(split["y"]) / len(transactions),
                "class_distribution": _summarize_classes(split["y"]),
            }
            for name, split in splits.items()
        },
    }
    return splits, report


def _crossing_groups(
    group_ids: np.ndarray, group_count: int, positions_by_split: tuple[np.ndarray, ...]
) -> np.ndarray:
    split_memberships = np.zeros(group_count, dtype=np.int8)
    for positions in positions_by_split:
        split_memberships[np.unique(group_ids[positions])] += 1
    return split_memberships > 1


def _allocate_groups(
    group_classes: np.ndarray, group_sizes: np.ndarray, quotas: np.ndarray
) -> np.ndarray:
    """Place the largest repeated groups first, then fill exact quotas with singletons."""
    rng = np.random.default_rng(SPLIT_SEED)
    assignments = np.empty(len(group_sizes), dtype=np.intp)
    for label in (0, 1):
        remaining = quotas[:, label].copy()
        class_groups = np.flatnonzero(group_classes == label)
        repeated = rng.permutation(class_groups[group_sizes[class_groups] > 1])
        repeated = repeated[np.argsort(-group_sizes[repeated], kind="stable")]
        for group in repeated:
            weight = group_sizes[group]
            candidates = np.flatnonzero(remaining >= weight)
            if not candidates.size:
                raise ValueError(
                    f"Unable to allocate an identical Class {label} group of {weight} rows "
                    "within the stratified quotas. Review the group sizes and split fractions."
                )
            capacities = remaining[candidates]
            split_number = rng.choice(candidates, p=capacities / capacities.sum())
            assignments[group] = split_number
            remaining[split_number] -= weight

        singletons = rng.permutation(class_groups[group_sizes[class_groups] == 1])
        assignments[singletons] = np.repeat(np.arange(len(remaining)), remaining)
    return assignments


def write_splits(
    dataset_path: Path = DATASET_PATH,
    processed_dir: Path = PROCESSED_DIR,
    report_path: Path = SPLIT_REPORT_PATH,
) -> dict[str, Any]:
    """Save compressed split bundles, source indices, and the JSON report."""
    destinations = [processed_dir / f"{name}.joblib" for name in SPLIT_FRACTIONS]
    indices_path = processed_dir / SPLIT_INDICES_FILE
    resolved = {path.resolve() for path in [*destinations, indices_path, report_path]}
    if len(resolved) != len(destinations) + 2 or resolved.intersection(
        {dataset_path.resolve(), DATASET_PATH.resolve()}
    ):
        raise ValueError("Split artifacts and the report must have distinct paths outside the source CSV.")

    splits, report = _prepare_splits(dataset_path, report_path)
    # Stage each output so a failed serialization leaves previously saved outputs in place.
    # ExitStack publishes in reverse order, so the report is published last.
    with ExitStack() as pending:
        staged_report = pending.enter_context(_staged_path(report_path))
        for split, destination in zip(splits.values(), destinations, strict=True):
            staged_bundle = pending.enter_context(_staged_path(destination))
            joblib.dump(split, staged_bundle, compress=3)
        staged_indices = pending.enter_context(_staged_path(indices_path))
        with staged_indices.open("wb") as stream:
            indices = {name: split["X"].index.to_numpy() for name, split in splits.items()}
            np.savez_compressed(stream, **indices)
        staged_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def verify_saved_splits(
    dataset_path: Path = DATASET_PATH,
    processed_dir: Path = PROCESSED_DIR,
    report_path: Path = SPLIT_REPORT_PATH,
) -> dict[str, Any]:
    """Verify project-generated bundles and indices against a fresh split of the source."""
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_splits, expected_report = _prepare_splits(dataset_path, report_path)
    if saved_report != expected_report:
        raise ValueError("The saved split report does not match the source and split settings.")

    with np.load(processed_dir / SPLIT_INDICES_FILE, allow_pickle=False) as indices:
        if set(indices.files) != set(expected_splits):
            raise ValueError("The saved indices must cover train, validation, and test.")
        for name, expected in expected_splits.items():
            if not np.array_equal(indices[name], expected["X"].index.to_numpy()):
                raise ValueError(f"Saved source row IDs differ for the {name} split.")
            actual = joblib.load(processed_dir / f"{name}.joblib")
            try:
                pd.testing.assert_frame_equal(actual["X"], expected["X"], check_exact=True)
                pd.testing.assert_series_equal(actual["y"], expected["y"], check_exact=True)
            except (AssertionError, KeyError, TypeError) as error:
                raise ValueError(f"The saved {name} bundle does not match the source rows.") from error
    return saved_report


def _prepare_splits(
    dataset_path: Path, report_path: Path
) -> tuple[dict[str, TransactionSplit], dict[str, Any]]:
    transactions = _read_dataset_for_report(dataset_path, report_path)
    cleaned, cleaning = clean_transactions(transactions)
    cleaned.index.name = "source_row_id"
    splits, details = split_transactions(cleaned)
    with dataset_path.open("rb") as stream:
        source_hash = file_digest(stream, "sha256").hexdigest()
    report = {
        "source": {
            "file": dataset_path.name,
            "sha256": source_hash,
            "rows": len(transactions),
            "rejected_labels": cleaning["target_labels"]["rejected_rows"],
            "row_id": "Zero-based data row position in the CSV, excluding the header.",
        },
        **details,
        "artifacts": {
            **{name: f"{name}.joblib" for name in splits},
            "indices": SPLIT_INDICES_FILE,
        },
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    return splits, report


def _read_dataset_for_report(dataset_path: Path, report_path: Path) -> pd.DataFrame:
    if report_path.resolve() in (dataset_path.resolve(), DATASET_PATH.resolve()):
        raise ValueError("Choose a report path different from the source CSV.")

    try:
        return pd.read_csv(dataset_path, low_memory=False)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Dataset file not found at {dataset_path}.") from error


def _write_report(report: dict[str, Any], report_path: Path) -> None:
    """Write a complete JSON file before replacing any previous report."""
    report_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with _staged_path(report_path) as staged_report:
        staged_report.write_text(report_text, encoding="utf-8")


@contextmanager
def _staged_path(destination: Path) -> Iterator[Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        yield staged
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def _summarize_classes(labels: pd.Series) -> dict[str, Any]:
    genuine = int(labels.eq(0).sum())
    fraudulent = int(labels.eq(1).sum())
    minority_count = min(genuine, fraudulent)
    majority_count = max(genuine, fraudulent)
    return {
        "genuine": {"count": genuine, "percentage": 100 * genuine / len(labels)},
        "fraudulent": {"count": fraudulent, "percentage": 100 * fraudulent / len(labels)},
        "is_imbalanced": genuine != fraudulent,
        "majority_to_minority_ratio": majority_count / minority_count if minority_count else None,
    }


def _print_summary(transactions: pd.DataFrame, report: dict[str, Any]) -> None:
    rows, columns = transactions.shape
    print(f"Dataset inspection for {report['dataset']}\n{rows:,} rows x {columns:,} columns")
    column_details = pd.DataFrame(
        {"Data type": report["dtypes"], "Missing values": report["missing_values_per_column"]}
    )
    print("\nColumns, data types, and missing values")
    print(column_details.rename_axis("Column").to_string())

    print("\nFirst five records")
    print(transactions.head(5).to_string(line_width=110))
    print(f"\nExact duplicate rows after the first occurrence: {report['exact_duplicate_rows']:,}")
    print(report["duplicate_note"])

    class_distribution = report["class_distribution"]
    print("\nClass balance")
    if class_distribution is None:
        print("Class counts are unavailable because the schema or labels failed validation.")
    else:
        for label in ("genuine", "fraudulent"):
            group = class_distribution[label]
            print(f"{label.capitalize()}: {group['count']:,} ({group['percentage']:.4f}%)")
        ratio = class_distribution["majority_to_minority_ratio"]
        if ratio is None:
            print("Only one class is present.")
        else:
            balance = "Imbalanced" if class_distribution["is_imbalanced"] else "Balanced"
            print(f"{balance} classes with a majority-to-minority ratio of {ratio:.2f} to 1.")

    candidates = ", ".join(report["categorical_feature_candidates"]) or "None"
    print(f"\nCategorical feature candidates: {candidates}")
    print(report["encoding_note"])
    validation = report["validation"]
    if validation["unexpected_columns"]:
        print(f"Unexpected columns: {', '.join(validation['unexpected_columns'])}")
    if validation["passed"]:
        print("Validation passed for the required columns, class labels, and numeric features.")
    else:
        print("Validation failed")
        for error in validation["errors"]:
            print(f"- {error}")


def main(*, clean: bool = False, split: bool = False, verify_splits: bool = False) -> int:
    """Run inspection, pre-split cleaning, splitting, or verification."""
    operation = "inspection"
    try:
        if split or verify_splits:
            operation = "split verification" if verify_splits else "splitting"
            report = verify_saved_splits() if verify_splits else write_splits()
            for name, details in report["splits"].items():
                fraud = details["class_distribution"]["fraudulent"]
                print(f"{name.capitalize():<10} {details['rows']:>7,} rows, {fraud['percentage']:.4f}% fraud")
            print(f"Source row ID overlap: {report['source_row_id_overlap']}.")
            print(f"Identical groups crossing partitions: {report['duplicates']['crossing_groups']}.")
            if verify_splits:
                print("Saved indices, feature values, and labels verified against the source CSV.")
            else:
                print(f"Split datasets and indices saved to {PROCESSED_DIR}")
                print(f"Split report saved to {SPLIT_REPORT_PATH}")
            return 0
        if clean:
            operation = "cleaning"
            report = write_preprocessing_report()
            target = report["target_labels"]
            duplicates = report["duplicates"]["exact_rows_after_first_occurrence"]
            missing_features = sum(report["missing_feature_values_after_label_filtering"].values())
            print(f"Retained {report['retained_rows']:,} of {report['input_rows']:,} rows.")
            print(
                f"Rejected labels: {target['rejected_rows']:,} "
                f"({target['missing']:,} missing, {target['invalid']:,} invalid)."
            )
            print(f"Missing feature values in retained rows: {missing_features:,}.")
            print(f"Exact duplicate rows found: {duplicates:,}.")
            print(DUPLICATE_NOTE)
            print(f"Median imputation status: {report['imputation']['status']}.")
            print(f"Report saved to {PREPROCESSING_REPORT_PATH}")
            return 0
        report = inspect_dataset()
    except (OSError, ValueError) as error:
        print(f"Dataset {operation} error: {error}", file=sys.stderr)
        return 1
    return 0 if report["validation"]["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--clean", action="store_true", help="Write the pre-split cleaning report.")
    actions.add_argument("--split", action="store_true", help="Create stratified splits and their report.")
    actions.add_argument("--verify-splits", action="store_true", help="Verify the saved splits against the CSV.")
    raise SystemExit(main(**vars(parser.parse_args())))
