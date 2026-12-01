"""Generate training-only EDA statistics and visualizations."""

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from hashlib import file_digest
from pathlib import Path
from pickle import UnpicklingError
from typing import Any
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_any_real_numeric_dtype

from .check_dataset import DATASET_PATH, REQUIRED_COLUMNS
from .preprocessing import (
    FEATURE_COLUMNS,
    PROCESSED_DIR,
    SPLIT_FRACTIONS,
    SPLIT_INDICES_FILE,
    SPLIT_REPORT_PATH,
    TransactionSplit,
    _staged_path,
    validate_numeric_features,
)

EDA_OUTPUT_DIR = SPLIT_REPORT_PATH.parent / "eda"
STATISTICS_FILE = "eda_statistics.json"
CLASS_DISTRIBUTION_FILE = "class_distribution.csv"


def class_distribution(labels: pd.Series) -> dict[str, int | float | None]:
    """Count binary classes and reject missing or invalid labels."""
    if labels.empty or not is_any_real_numeric_dtype(labels.dtype) or not labels.isin([0, 1]).all():
        raise ValueError("Class must contain numeric 0 or 1 and no missing values.")
    return _distribution_from_counts(int(labels.eq(0).sum()), int(labels.eq(1).sum()))


def _distribution_from_counts(genuine: int, fraudulent: int) -> dict[str, int | float | None]:
    total = genuine + fraudulent
    minority = min(genuine, fraudulent)
    return {
        "rows": total,
        "genuine_count": genuine,
        "fraudulent_count": fraudulent,
        "genuine_percentage": 100 * genuine / total if total else None,
        "fraud_percentage": 100 * fraudulent / total if total else None,
        "majority_to_minority_ratio": max(genuine, fraudulent) / minority if minority else None,
    }


def numeric_summary(values: pd.Series) -> dict[str, int | float | None]:
    """Describe observed numeric values using sample standard deviation."""
    summary = values.describe()
    return {
        "observed_count": int(summary["count"]),
        "missing_count": int(values.isna().sum()),
        "mean": _finite_or_none(summary["mean"]),
        "median": _finite_or_none(summary["50%"]),
        "min": _finite_or_none(summary["min"]),
        "max": _finite_or_none(summary["max"]),
        "std": _finite_or_none(summary["std"]),
        "q1": _finite_or_none(summary["25%"]),
        "q3": _finite_or_none(summary["75%"]),
    }


def _finite_or_none(value: float) -> float | None:
    return float(value) if not pd.isna(value) and np.isfinite(value) else None


def amount_iqr_outliers(amounts: pd.Series) -> dict[str, int | float | str | None]:
    """Count observed amounts strictly outside the 1.5 IQR fences."""
    observed = amounts.dropna()
    q1, q3 = (_finite_or_none(value) for value in observed.quantile([0.25, 0.75]))
    lower = upper = iqr = None
    below = above = 0
    if q1 is not None and q3 is not None:
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        below, above = int(observed.lt(lower).sum()), int(observed.gt(upper).sum())
    return {
        "method": "Count values below Q1 - 1.5 × IQR or above Q3 + 1.5 × IQR.",
        "observed_count": len(observed),
        "missing_count": int(amounts.isna().sum()),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "below_lower_fence": below,
        "above_upper_fence": above,
        "outlier_count": below + above,
    }


def training_statistics(features: pd.DataFrame, labels: pd.Series) -> dict[str, Any]:
    """Calculate model-guiding EDA using raw training features and labels only."""
    if tuple(features.columns) != FEATURE_COLUMNS:
        raise ValueError("Training features must be ordered as Time, V1 through V28, Amount.")
    if labels.name != "Class" or not features.index.equals(labels.index) or not features.index.is_unique:
        raise ValueError("Training features and Class labels must share unique source row IDs.")
    validate_numeric_features(features)
    distribution = class_distribution(labels)
    transactions = features.assign(Class=labels)
    correlations = transactions.corr(method="pearson", min_periods=2)
    class_correlations = {
        column: _finite_or_none(correlations.at[column, "Class"]) for column in FEATURE_COLUMNS
    }
    ranked_features = sorted(
        ((column, value) for column, value in class_correlations.items() if value is not None),
        key=lambda entry: (-abs(entry[1]), entry[0]),
    )

    return {
        "shape": {"rows": len(transactions), "columns": transactions.shape[1]},
        "dtypes": transactions.dtypes.astype(str).to_dict(),
        "missing_values_per_column": {column: int(count) for column, count in transactions.isna().sum().items()},
        "exact_duplicate_rows": int(transactions.duplicated().sum()),
        "duplicate_policy": "Count records matching an earlier row and retain them in the analysis.",
        "class_distribution": distribution,
        "numeric_statistics": {column: numeric_summary(features[column]) for column in FEATURE_COLUMNS},
        "amount_by_class": {
            "genuine": numeric_summary(features.loc[labels.eq(0), "Amount"]),
            "fraudulent": numeric_summary(features.loc[labels.eq(1), "Amount"]),
        },
        "amount_iqr_outliers": amount_iqr_outliers(features["Amount"]),
        "correlations": {
            "method": "Pearson with pairwise complete observations. Undefined values are null.",
            "features": {
                column: {peer: _finite_or_none(correlations.at[column, peer]) for peer in FEATURE_COLUMNS}
                for column in FEATURE_COLUMNS
            },
            "with_class": class_correlations,
            "top_10_by_absolute_class_correlation": [
                {"feature": column, "correlation": value, "absolute_correlation": abs(value)}
                for column, value in ranked_features[:10]
            ],
        },
    }


def _split_class_distributions(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    distributions = {}
    for name in SPLIT_FRACTIONS:
        try:
            split = metadata["splits"][name]
            genuine = split["class_distribution"]["genuine"]["count"]
            fraudulent = split["class_distribution"]["fraudulent"]["count"]
            rows = split["rows"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"The Phase 2 report is missing the {name} aggregate counts.") from error
        if not all(type(count) is int and count >= 0 for count in (genuine, fraudulent, rows)):
            raise ValueError(f"The Phase 2 report contains invalid {name} counts.")
        if rows == 0 or genuine + fraudulent != rows:
            raise ValueError(f"The {name} class counts do not match the Phase 2 row count.")
        distributions[name] = _distribution_from_counts(genuine, fraudulent)
    return distributions


def _source_metadata(dataset_path: Path) -> dict[str, Any]:
    """Fingerprint the source and read its header and Class column for metadata."""
    with dataset_path.open("rb") as stream:
        source_hash = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        columns = pd.read_csv(stream, nrows=0).columns.tolist()
        if tuple(columns) != REQUIRED_COLUMNS:
            raise ValueError("The source CSV header does not match the expected 31 columns in order.")
        stream.seek(0)
        labels = pd.read_csv(stream, usecols=["Class"], low_memory=False)["Class"]
    counts = class_distribution(labels)
    return {
        "file": dataset_path.name,
        "sha256": source_hash,
        "shape": {"rows": len(labels), "columns": len(columns)},
        "class_distribution": counts,
    }


def _class_distribution_table(distributions: dict[str, dict[str, Any]]) -> pd.DataFrame:
    records = []
    for partition, distribution in distributions.items():
        for label, name, count_key, percentage_key in (
            (0, "genuine", "genuine_count", "genuine_percentage"),
            (1, "fraudulent", "fraudulent_count", "fraud_percentage"),
        ):
            records.append({
                "partition": partition,
                "class": label,
                "label": name,
                "count": distribution[count_key],
                "percentage": distribution[percentage_key],
                "total_rows": distribution["rows"],
            })
    return pd.DataFrame.from_records(records)


def _load_training_split(processed_dir: Path) -> TransactionSplit:
    train = joblib.load(processed_dir / "train.joblib")
    if not isinstance(train, dict) or not isinstance(train.get("X"), pd.DataFrame) or not isinstance(train.get("y"), pd.Series):
        raise ValueError("The saved training bundle must contain a feature DataFrame and a Class series.")
    try:
        archive = np.load(processed_dir / SPLIT_INDICES_FILE, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("The training index archive must be a valid NPZ file.")
        with archive as indices:
            if "train" not in indices.files or not np.array_equal(indices["train"], train["X"].index.to_numpy()):
                raise ValueError("The training bundle does not match the saved training row IDs.")
    except (BadZipFile, EOFError) as error:
        raise ValueError("The training index archive is damaged or incomplete.") from error
    return train


def run_summary(
    dataset_path: Path = DATASET_PATH,
    processed_dir: Path = PROCESSED_DIR,
    split_report_path: Path = SPLIT_REPORT_PATH,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> dict[str, Any]:
    """Write training EDA and descriptive class distributions for the saved split."""
    statistics_path = output_dir / STATISTICS_FILE
    distribution_path = output_dir / CLASS_DISTRIBUTION_FILE
    train_path = processed_dir / "train.joblib"
    indices_path = processed_dir / SPLIT_INDICES_FILE
    inputs = {path.resolve() for path in (dataset_path, DATASET_PATH, split_report_path, train_path, indices_path)}
    outputs = {statistics_path.resolve(), distribution_path.resolve()}
    if len(outputs) != 2 or outputs & inputs:
        raise ValueError("EDA output paths must be distinct from one another and from the inputs.")

    metadata = json.loads(split_report_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError("The Phase 2 split report does not match the expected feature schema.")
    distributions = _split_class_distributions(metadata)
    original = _source_metadata(dataset_path)
    source_details = metadata.get("source")
    if not isinstance(source_details, dict) or source_details.get("sha256") != original["sha256"]:
        raise ValueError("The source CSV does not match the fingerprint in the Phase 2 split report.")
    for key in ("genuine_count", "fraudulent_count"):
        if sum(counts[key] for counts in distributions.values()) != original["class_distribution"][key]:
            raise ValueError("The Phase 2 class counts do not reconcile to the original CSV.")

    train = _load_training_split(processed_dir)
    observed_train = class_distribution(train["y"])
    if observed_train != distributions["train"]:
        raise ValueError("The training labels do not match the Phase 2 aggregate counts.")

    report = {
        "analysis_scope": {
            "feature_statistics": "Raw training split only.",
            "held_out_class_counts": "Aggregate counts from the Phase 2 split report.",
            "full_dataset": "Descriptive shape and class counts from the original CSV.",
        },
        "source_dataset": original,
        "split_metadata": {"file": split_report_path.name, "random_state": metadata.get("random_state")},
        "split_class_distributions": distributions,
        "training_eda": training_statistics(train["X"], train["y"]),
    }
    class_table = _class_distribution_table({"full_dataset": original["class_distribution"], **distributions})
    (output_dir / "charts").mkdir(parents=True, exist_ok=True)
    with ExitStack() as pending:
        staged_statistics = pending.enter_context(_staged_path(statistics_path))
        staged_distribution = pending.enter_context(_staged_path(distribution_path))
        staged_statistics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        class_table.to_csv(staged_distribution, index=False, encoding="utf-8", lineterminator="\n")
    return report


def run_charts(
    processed_dir: Path = PROCESSED_DIR, output_dir: Path = EDA_OUTPUT_DIR / "charts"
) -> list[Path]:
    """Export the EDA charts using the raw training split."""
    from .eda_charts import render_training_charts

    train = _load_training_split(processed_dir)
    stats = training_statistics(train["X"], train["y"])
    return render_training_charts(train["X"], train["y"], stats, output_dir)


def _print_summary(report: dict[str, Any]) -> None:
    training = report["training_eda"]
    print(f"Training EDA | {training['shape']['rows']:,} rows x {training['shape']['columns']} columns")
    print(f"Missing values: {sum(training['missing_values_per_column'].values()):,}")
    print(f"Exact duplicate rows after the first occurrence: {training['exact_duplicate_rows']:,}")
    print("\nClass distribution")
    for name, counts in {"full_dataset": report["source_dataset"]["class_distribution"], **report["split_class_distributions"]}.items():
        print(
            f"{name:<12} {counts['genuine_count']:>7,} genuine  "
            f"{counts['fraudulent_count']:>4,} fraud  ({counts['fraud_percentage']:.4f}%)"
        )
    ratio = training["class_distribution"]["majority_to_minority_ratio"]
    if ratio is not None:
        print(f"Training majority-to-minority ratio: {ratio:.2f} to 1")
    amount = training["numeric_statistics"]["Amount"]
    if amount["mean"] is not None and amount["median"] is not None:
        print(f"Training Amount mean: {amount['mean']:.2f}, median: {amount['median']:.2f}")
    print(f"Training Amount outliers (1.5 IQR): {training['amount_iqr_outliers']['outlier_count']:,}")
    print("\nStrongest training correlations with Class (Pearson)")
    for item in training["correlations"]["top_10_by_absolute_class_correlation"][:5]:
        print(f"{item['feature']:<8} {item['correlation']:+.4f}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--summary", action="store_true", help="Write EDA statistics and class distributions.")
    actions.add_argument("--charts", action="store_true", help="Export the training EDA charts.")
    arguments = parser.parse_args(argv)
    if not (arguments.summary or arguments.charts):
        parser.print_help()
        return 0
    try:
        if arguments.charts:
            for path in run_charts():
                print(path)
            return 0
        report = run_summary()
    except (OSError, ValueError, EOFError, UnpicklingError) as error:
        print(f"EDA error: {error}", file=sys.stderr)
        return 1
    _print_summary(report)
    print(f"\nSaved {STATISTICS_FILE} and {CLASS_DISTRIBUTION_FILE} to {EDA_OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
