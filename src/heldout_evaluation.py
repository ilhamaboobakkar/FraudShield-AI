"""Verify frozen models, score the held-out split, and export auditable results."""

import json
import logging
import platform
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .evaluate import evaluate_test_scores
from .feature_preprocessing import _validate_split_schema
from .model_utils import fraud_probabilities
from .predict import BEST_MODEL_FILE, MODEL_METADATA_FILE, MODELS_DIR, SCORE_DEFINITION, predictor_from_artifact
from .preprocessing import (
    DATASET_PATH, FEATURE_COLUMNS, PROCESSED_DIR, SPLIT_REPORT_PATH, TransactionSplit, _staged_path, verify_saved_splits,
)
from .tuning import EXPERIMENT_REPORTS

LOGGER = logging.getLogger(__name__)
PREDICTION_COLUMNS = ("source_row_id", "actual_label", "predicted_label", "fraud_score", "model")
PREDICTIONS_FILE = "test_predictions.csv"
METADATA_FILE = "evaluation_metadata.json"
TUNING_FILE = "hyperparameter_results.json"


@dataclass(frozen=True)
class TestCandidate:
    model: str
    artifact: str
    artifact_sha256: str
    threshold: float
    threshold_source: str
    selected: bool


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read_verified_split(
    dataset_path: Path, processed_dir: Path, split_report_path: Path, training_data: dict[str, Any]
) -> tuple[TransactionSplit, dict[str, Any]]:
    """Reuse the Phase 2 deterministic verification for all saved partitions."""
    saved = json.loads(split_report_path.read_bytes())
    files = saved["artifacts"]
    test_path = processed_dir / files["test"]
    test_sha = _sha(test_path)
    if (_sha(dataset_path) != training_data["source_sha256"]
            or _sha(split_report_path) != training_data["split_report_sha256"]
            or _sha(processed_dir / files["indices"]) != training_data["indices_sha256"]
            or any(_sha(processed_dir / files[part]) != training_data["bundles"][part]["sha256"]
                   for part in ("train", "validation"))):
        raise ValueError("Phase 2 data or split fingerprints differ from the frozen Phase 4 training inputs.")

    verified = verify_saved_splits(dataset_path, processed_dir, split_report_path)
    if (verified != saved or saved["source_row_id_overlap"] != 0 or saved["duplicates"]["crossing_groups"] != 0
            or saved["feature_columns"] != list(FEATURE_COLUMNS)):
        raise ValueError("The verified Phase 2 split has an unexpected schema or overlap.")
    payload = test_path.read_bytes()
    if sha256(payload).hexdigest() != test_sha:
        raise ValueError("The test bundle changed during split verification.")
    test = joblib.load(BytesIO(payload))
    _validate_split_schema("test", test)
    if set(test["y"].unique()) != {0, 1}:
        raise ValueError("The held-out test split must contain both Class labels.")

    return test, {
        "source_csv_sha256": saved["source"]["sha256"], "split_report_sha256": training_data["split_report_sha256"],
        "split_indices_sha256": training_data["indices_sha256"], "test_bundle": test_path.name,
        "test_bundle_sha256": test_sha, "rows": len(test["y"]), "fraud_rows": int(test["y"].sum()),
        "genuine_rows": int(test["y"].eq(0).sum()), "feature_order": list(FEATURE_COLUMNS),
        "source_row_id_overlap": saved["source_row_id_overlap"], "crossing_duplicate_groups": saved["duplicates"]["crossing_groups"],
    }


def _frozen_candidates(
    tuning: dict[str, Any], metadata: dict[str, Any], models_dir: Path, training_dir: Path
) -> tuple[list[TestCandidate], dict[str, bytes]]:
    """Discover completed Phase 4 experiment artifacts and their frozen thresholds."""
    source = tuning["data"]
    winner = tuning["selection"]
    selected_name = metadata["model_name"]
    if (tuning["status"] != "completed" or tuning["evaluation_split"] != "validation"
            or metadata["training_dataset_fingerprint"] != source["source_sha256"]
            or metadata["training_split_fingerprint"] != source["bundles"]["train"]["sha256"]
            or winner["model"] != selected_name or winner["threshold"] != metadata["classification_threshold"]
            or winner["artifact_sha256"] != metadata["artifact_sha256"]):
        raise ValueError("The finalized model and cutoff do not match the frozen Phase 4 validation selection.")

    by_name = {}
    for filename in EXPERIMENT_REPORTS:
        path = training_dir / filename
        if not path.is_file():
            continue
        report = json.loads(path.read_bytes())
        if report["status"] != "completed":
            continue
        if report["data"] != source or report["evaluation_split"] != "validation":
            raise ValueError(f"{filename} does not match the verified Phase 4 validation inputs.")
        for name, details in report["models"].items():
            if name in by_name:
                raise ValueError(f"Completed reports repeat the model identifier {name}.")
            by_name[name] = (details["artifact"], details["artifact_sha256"])

    tuned = tuning["tuned_candidate"]
    by_name[tuned["model"]] = (tuned["artifact"], tuned["sha256"])
    decisions = tuning["threshold_metrics"]
    if selected_name not in by_name or not set(decisions).issubset(by_name):
        raise ValueError("The completed artifacts do not cover the models in the frozen validation comparison.")
    if by_name[selected_name] != (metadata["source_artifact"], metadata["artifact_sha256"]):
        raise ValueError("The selected candidate artifact no longer matches the finalized model metadata.")

    candidates, payloads = [], {}
    # Keep the selected model first and list comparisons by identifier rather than test performance.
    for name in (selected_name, *sorted(set(by_name) - {selected_name})):
        artifact, expected = by_name[name]
        if Path(artifact).name != artifact or not artifact.endswith(".joblib"):
            raise ValueError(f"{name} must reference a local model artifact filename.")
        payload = (models_dir / artifact).read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"Model artifact checksum mismatch for {artifact}.")
        selected = name == selected_name
        if selected:
            artifact = BEST_MODEL_FILE
            payload = (models_dir / artifact).read_bytes()
            if sha256(payload).hexdigest() != expected:
                raise ValueError("The finalized best model no longer matches its Phase 4 artifact checksum.")
        threshold = decisions.get(name, {}).get("optimized", {}).get("threshold")
        if selected and threshold != metadata["classification_threshold"]:
            raise ValueError("The selected model is missing its frozen validation cutoff.")
        origin = "phase4_validation_optimized" if threshold is not None else "default_0.5_no_frozen_threshold"
        threshold = 0.5 if threshold is None else threshold
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError(f"Invalid frozen cutoff for {name}.")
        candidates.append(TestCandidate(name, artifact, expected, float(threshold), origin, selected))
        payloads[name] = payload
    return candidates, payloads


def _cached_predictions(
    directory: Path, key: str, test: TransactionSplit, candidates: list[TestCandidate]
) -> tuple[pd.DataFrame, dict[str, float], str] | None:
    """Reuse only an intact CSV for identical test data, artifacts, and cutoffs."""
    try:
        previous = json.loads((directory / METADATA_FILE).read_bytes())
        if previous["prediction_cache"]["key_sha256"] != key:
            return None
        payload = (directory / PREDICTIONS_FILE).read_bytes()
        digest = sha256(payload).hexdigest()
        if digest != previous["output_sha256"][PREDICTIONS_FILE]:
            raise ValueError("The cached prediction CSV checksum differs from the manifest.")
        predictions = pd.read_csv(BytesIO(payload), float_precision="round_trip")
        timings = previous["prediction_cache"]["inference_seconds_by_model"]
        if (tuple(predictions.columns) != PREDICTION_COLUMNS
                or set(predictions["model"]) != {candidate.model for candidate in candidates}
                or len(predictions) != len(test["y"]) * len(candidates)):
            raise ValueError("The cached prediction CSV has an unexpected schema or roster.")
        for candidate in candidates:
            rows = predictions.loc[predictions["model"].eq(candidate.model)]
            scores = rows["fraud_score"].to_numpy()
            if (not np.array_equal(rows["source_row_id"], test["X"].index)
                    or not np.array_equal(rows["actual_label"], test["y"])
                    or not np.array_equal(rows["predicted_label"], scores >= candidate.threshold)
                    or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()
                    or not np.isfinite(timings[candidate.model]) or timings[candidate.model] < 0):
                raise ValueError(f"The cached rows or timings are invalid for {candidate.model}.")
        return predictions, timings, digest
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError) as error:
        LOGGER.warning("Rebuilding the prediction cache. %s", error)
        return None


def _infer(
    test: TransactionSplit, candidates: list[TestCandidate], payloads: dict[str, bytes], metadata: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, float]]:
    frames, timings = [], {}
    with threadpool_limits(limits=1):
        for candidate in candidates:
            payload = payloads[candidate.model]
            if candidate.selected:
                pipeline = predictor_from_artifact(payload, metadata).pipeline
            else:
                pipeline = joblib.load(BytesIO(payload))
                if (not isinstance(pipeline, Pipeline) or "classifier" not in pipeline.named_steps
                        or tuple(getattr(pipeline, "feature_names_in_", ())) != FEATURE_COLUMNS):
                    raise ValueError(f"{candidate.artifact} does not contain a fitted pipeline for the test schema.")
                check_is_fitted(pipeline)
            started = perf_counter()
            scores = fraud_probabilities(pipeline, test["X"])
            predicted = (scores >= candidate.threshold).astype(int)
            timings[candidate.model] = perf_counter() - started
            frames.append(pd.DataFrame({
                "source_row_id": test["X"].index.to_numpy(), "actual_label": test["y"].to_numpy(),
                "predicted_label": predicted, "fraud_score": scores, "model": candidate.model,
            }))
            LOGGER.info("Scored %s on %d test rows in %.3f seconds", candidate.model, len(scores), timings[candidate.model])
    return pd.concat(frames, ignore_index=True), timings


def _summarize(
    predictions: pd.DataFrame, timings: dict[str, float], candidates: list[TestCandidate]
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    results, comparisons, class_rows, confusion_rows = {}, [], [], []
    for candidate in candidates:
        rows = predictions.loc[predictions["model"].eq(candidate.model)]
        metrics, report = evaluate_test_scores(rows["actual_label"], rows["fraud_score"], threshold=candidate.threshold,
                                               prediction_time_seconds=timings[candidate.model])
        results[candidate.model] = {**asdict(candidate), "metrics": metrics, "classification_report": report}
        comparisons.append({**asdict(candidate), **{key: value for key, value in metrics.items() if key != "confusion_matrix"}})
        for label, values in report.items():
            fields = {"accuracy": values, "support": len(rows)} if label == "accuracy" else values
            class_rows.append({"model": candidate.model, "class_or_summary": label, **fields})
        for actual, counts in enumerate(metrics["confusion_matrix"]):
            for predicted, count in enumerate(counts):
                confusion_rows.append({"model": candidate.model, "actual_label": actual,
                                       "predicted_label": predicted, "count": count})
    return results, {
        "model_comparison.csv": pd.DataFrame(comparisons),
        "classification_report.csv": pd.DataFrame(class_rows).rename(columns={"f1-score": "f1_score"}),
        "confusion_matrix.csv": pd.DataFrame(confusion_rows),
    }


def run_test_evaluation(
    *, dataset_path: Path = DATASET_PATH, processed_dir: Path = PROCESSED_DIR, split_report_path: Path = SPLIT_REPORT_PATH,
    models_dir: Path = MODELS_DIR, training_dir: Path = SPLIT_REPORT_PATH.parent / "training",
    evaluation_dir: Path = SPLIT_REPORT_PATH.parent / "evaluation",
) -> dict[str, Any]:
    """Evaluate on the actual held-out test split without updating any model."""
    tuning_bytes = (training_dir / TUNING_FILE).read_bytes()
    metadata_bytes = (models_dir / MODEL_METADATA_FILE).read_bytes()
    tuning, metadata = json.loads(tuning_bytes), json.loads(metadata_bytes)
    try:
        candidates, payloads = _frozen_candidates(tuning, metadata, models_dir, training_dir)
        test, fingerprints = _read_verified_split(dataset_path, processed_dir, split_report_path, tuning["data"])
    except (KeyError, TypeError) as error:
        raise ValueError("The Phase 2 or Phase 4 artifacts are missing required evaluation metadata.") from error

    versions = {"python": platform.python_version(), **{name: version(name) for name in
                ("scikit-learn", "imbalanced-learn", "numpy", "pandas", "scipy", "joblib", "threadpoolctl")}}
    references = {TUNING_FILE: sha256(tuning_bytes).hexdigest(), MODEL_METADATA_FILE: sha256(metadata_bytes).hexdigest()}
    signature = {"format_version": 1, "split": fingerprints, "models": [asdict(candidate) for candidate in candidates],
                 "training_references_sha256": references, "versions": versions}
    key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = _cached_predictions(evaluation_dir, key, test, candidates)
    if cache is None:
        predictions, timings = _infer(test, candidates, payloads, metadata)
    else:
        predictions, timings, cached_sha = cache
        LOGGER.info("Reused verified test predictions for %d models", len(candidates))

    results, tables = _summarize(predictions, timings, candidates)
    report = {"status": "completed", "evaluation_split": "test", "selected_model": metadata["model_name"],
              "positive_label": 1, "confusion_matrix_labels": [0, 1], "test_dataset": fingerprints, "models": results}
    with ExitStack() as pending:
        staged_metadata = pending.enter_context(_staged_path(evaluation_dir / METADATA_FILE))
        staged_metrics = pending.enter_context(_staged_path(evaluation_dir / "test_metrics.json"))
        staged_metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        checksums = {"test_metrics.json": _sha(staged_metrics)}
        if cache is None:
            tables[PREDICTIONS_FILE] = predictions
        else:
            checksums[PREDICTIONS_FILE] = cached_sha
        for filename, table in tables.items():
            staged = pending.enter_context(_staged_path(evaluation_dir / filename))
            table.to_csv(staged, index=False)
            checksums[filename] = _sha(staged)
        evaluation_metadata = {
            "schema_version": 1, "created_at_utc": datetime.now(UTC).isoformat(), "evaluation_split": "test",
            "selected_model": metadata["model_name"], "positive_label": 1, "class_label_mapping": metadata["class_label_mapping"],
            "decision_rule": "Predict Class 1 for scores greater than or equal to the frozen cutoff.",
            "selection_policy": "Phase 4 validation selection is frozen. Test comparisons are descriptive.",
            "score_definition": SCORE_DEFINITION,
            "precision_recall_metrics": {"average_precision": "Recall-weighted precision using scikit-learn average_precision_score.",
                                         "trapezoidal_pr_auc": "Trapezoidal integration of the precision-recall curve."},
            "prediction_timing_scope": "Preprocessing, model scoring and cutoff decisions. Cached runs retain original inference timings.",
            "test_dataset": fingerprints, "tested_models": signature["models"], "versions": versions,
            "training_references_sha256": references, "output_sha256": checksums,
            "prediction_cache": {"used": cache is not None, "key_sha256": key, "inference_seconds_by_model": timings},
        }
        staged_metadata.write_text(json.dumps(evaluation_metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report["cache_used"] = cache is not None
    LOGGER.info("Saved held-out test evaluation for %d models to %s", len(candidates), evaluation_dir)
    return report
