"""Fit feature preprocessing on the saved training partition and audit the outputs."""

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_any_real_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .preprocessing import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    PREPROCESSING_REPORT_PATH,
    PROCESSED_DIR,
    SPLIT_FRACTIONS,
    TransactionSplit,
    _write_report,
    validate_imputation_training_features,
    validate_numeric_features,
)

PCA_COLUMNS = FEATURE_COLUMNS[1:-1]
PCA_POLICY = (
    "V1 through V28 are anonymized PCA scores. Keep observed scores on their "
    "original scales and replace only missing scores with training medians."
)


class _ValidateTrainingFeatures(FunctionTransformer):
    """Reject features with no train-time median and pass values through on transform."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "_ValidateTrainingFeatures":
        validate_imputation_training_features(X)
        return super().fit(X, y)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        return X


def build_preprocessing_pipeline() -> Pipeline:
    """Build an unfitted step to include in a future classifier Pipeline.

    Fit on training features with at least one observation per feature. When
    a classifier is added, save the complete fitted preprocessing and classifier
    pipeline so inference uses the learned training transformations.
    """
    # The transformer order gives Time, V1 through V28, and Amount in the output.
    columns = ColumnTransformer(
        [
            ("time", _impute_and_scale(), ["Time"]),
            ("pca", SimpleImputer(strategy="median"), list(PCA_COLUMNS)),
            ("amount", _impute_and_scale(), ["Amount"]),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("validate_training_features", _ValidateTrainingFeatures(feature_names_out="one-to-one")),
            ("columns", columns),
        ]
    ).set_output(transform="pandas")


def _impute_and_scale() -> Pipeline:
    return Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )


def preprocess_splits(
    splits: Mapping[str, TransactionSplit],
) -> tuple[Pipeline, dict[str, TransactionSplit]]:
    """Fit on training features and transform all partitions with the same pipeline."""
    if set(splits) != set(SPLIT_FRACTIONS):
        raise ValueError("Provide exactly the train, validation, and test splits.")

    for name, split in splits.items():
        _validate_split_schema(name, split)

    train_features = splits["train"]["X"]
    source_ids = train_features.index.append([splits[name]["X"].index for name in ("validation", "test")])
    if not source_ids.is_unique:
        raise ValueError("Source row IDs overlap across the splits.")

    preprocessor = build_preprocessing_pipeline().fit(train_features)
    transformed = {}
    for name in SPLIT_FRACTIONS:
        original = splits[name]
        features = preprocessor.transform(original["X"])
        if tuple(features.columns) != FEATURE_COLUMNS or not features.index.equals(original["X"].index):
            raise ValueError(f"Preprocessing changed the {name} feature order or source row IDs.")
        if not np.isfinite(features.to_numpy()).all():
            raise ValueError(f"The transformed {name} features contain missing or infinite values.")
        transformed[name] = TransactionSplit(X=features, y=original["y"].copy())
    return preprocessor, transformed


def _validate_split_schema(name: str, split: TransactionSplit) -> None:
    if not isinstance(split, dict) or "X" not in split or "y" not in split:
        raise ValueError(f"The {name} split must contain X and y.")
    features, labels = split["X"], split["y"]
    if not isinstance(features, pd.DataFrame) or tuple(features.columns) != FEATURE_COLUMNS:
        raise ValueError(f"The {name} split features must be ordered as Time, V1 through V28, Amount.")
    if features.empty or features.index.nlevels != 1 or features.index.hasnans:
        raise ValueError(f"The {name} split must have rows with valid source row IDs.")
    if not isinstance(labels, pd.Series) or labels.name != "Class" or not labels.index.equals(features.index):
        raise ValueError(f"The {name} split must contain Class labels aligned with the feature rows.")
    if not is_any_real_numeric_dtype(labels.dtype) or not labels.isin([0, 1]).all():
        raise ValueError(f"The {name} Class labels must be numeric 0 or 1.")
    if name != "train":
        validate_numeric_features(features)


def run_feature_preprocessing(
    processed_dir: Path = PROCESSED_DIR, report_path: Path = PREPROCESSING_REPORT_PATH
) -> dict[str, Any]:
    """Read the saved splits, verify the transformed results, and update the report."""
    inputs = {name: processed_dir / f"{name}.joblib" for name in SPLIT_FRACTIONS}
    if report_path.resolve() in {DATASET_PATH.resolve(), *(path.resolve() for path in inputs.values())}:
        raise ValueError("Choose a report path different from the input data paths.")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        report = {}
    if not isinstance(report, dict):
        raise ValueError("The preprocessing report must contain a JSON object.")

    splits = {name: joblib.load(path) for name, path in inputs.items()}
    preprocessor, transformed = preprocess_splits(splits)
    results = {}
    for name, result in transformed.items():
        original = splits[name]
        pca = original["X"].loc[:, list(PCA_COLUMNS)]
        observed = pca.notna()
        same_scores = result["X"].loc[:, list(PCA_COLUMNS)].eq(pca).where(observed, True)
        if not same_scores.to_numpy().all():
            raise ValueError(f"Preprocessing changed observed PCA values in the {name} split.")
        if not result["y"].equals(original["y"]):
            raise ValueError(f"Preprocessing changed Class labels in the {name} split.")
        results[name] = {
            "rows": len(result["X"]),
            "features": result["X"].shape[1],
            "input_missing_values": int(original["X"].isna().sum().sum()),
            "output_missing_values": int(result["X"].isna().sum().sum()),
            "output_infinite_values": int(np.isinf(result["X"].to_numpy()).sum()),
            "observed_pca_values_preserved": True,
            "class_labels_preserved": True,
        }

    details = {
        "fit_partition": "train",
        "feature_names": preprocessor.get_feature_names_out().tolist(),
        "transformers": {
            "Time and Amount": ["SimpleImputer(strategy='median')", "StandardScaler"],
            "V1 through V28": ["SimpleImputer(strategy='median')"],
        },
        "pca_policy": PCA_POLICY,
        "target_column": "Class",
        "model_artifact_policy": "Save the complete fitted preprocessing-plus-classifier pipeline in Phase 4.",
        "splits": results,
    }
    report["feature_preprocessing"] = details
    _write_report(report, report_path)
    return details


def main() -> int:
    try:
        report = run_feature_preprocessing()
    except (OSError, ValueError) as error:
        print(f"Feature preprocessing error: {error}", file=sys.stderr)
        return 1
    print("Fitted preprocessing on the training partition.")
    for name, split in report["splits"].items():
        print(f"{name.capitalize():<10} {split['rows']:>7,} rows x {split['features']} finite features")
    print(f"Feature preprocessing results saved to {PREPROCESSING_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
