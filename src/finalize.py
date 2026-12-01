"""Audit validation results and package the existing selected pipeline."""

import json
import logging
import platform
import subprocess
import sys
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from re import search
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree import ElementTree

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .evaluate import evaluate_binary_scores
from .model_utils import TrainingData, fraud_probabilities, load_training_data
from .predict import (
    BEST_MODEL_FILE,
    CLASS_LABELS,
    MODEL_METADATA_FILE,
    MODELS_DIR,
    SCORE_DEFINITION,
    predictor_from_artifact,
)
from .preprocessing import DATASET_PATH, FEATURE_COLUMNS, PROCESSED_DIR, SPLIT_REPORT_PATH, SPLIT_SEED, _staged_path
from .tuning import Candidate, compare_candidates, load_candidates

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = DATASET_PATH.parents[1]
TRAINING_DIR = SPLIT_REPORT_PATH.parent / "training"
PHASE_REPORT = "phase4_validation_report.json"
TRAINING_SUMMARY = "training_summary.md"
TUNING_REPORT = "hyperparameter_results.json"


def _tuned_candidate(report: dict[str, Any], data: TrainingData, training_dir: Path) -> Candidate:
    details = report["tuned_candidate"]
    name = details["model"]
    labels = data.validation["y"].to_numpy()
    scores = (training_dir / "tuned_validation_scores.npz").read_bytes()
    if sha256(scores).hexdigest() != report["output_sha256"]["tuned_validation_scores.npz"]:
        raise ValueError("The tuned validation archive checksum differs from the tuning report.")
    with np.load(BytesIO(scores), allow_pickle=False) as archive:
        if (not np.array_equal(archive["source_row_id"], data.validation["X"].index)
                or not np.array_equal(archive["y_true"], labels)):
            raise ValueError("The tuned validation archive has misaligned rows or labels.")
        tuned_scores = archive[name]
    average_precision = evaluate_binary_scores(labels, tuned_scores)["average_precision"]
    if average_precision != details["validation_average_precision"]:
        raise ValueError("The tuned model's average precision differs from its archived scores.")
    return Candidate(name, report["search"]["family"], tuned_scores, average_precision, report["refit_time_seconds"],
                     details["artifact"], details["sha256"], TUNING_REPORT)


def _read_fitted_pipeline(path: Path, candidate: Candidate) -> tuple[bytes, Pipeline, datetime]:
    artifact = path.read_bytes()
    saved_at = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    if sha256(artifact).hexdigest() != candidate.artifact_sha256:
        raise ValueError(f"Model artifact checksum mismatch for {candidate.artifact}.")
    pipeline = joblib.load(BytesIO(artifact))
    if (not isinstance(pipeline, Pipeline) or "classifier" not in pipeline.named_steps
            or tuple(getattr(pipeline, "feature_names_in_", ())) != FEATURE_COLUMNS):
        raise ValueError(f"{candidate.artifact} must contain a fitted pipeline for the Phase 2 feature schema.")
    return artifact, pipeline, saved_at


def _describe_preprocessing(pipeline: Pipeline) -> dict[str, Any]:
    steps = pipeline.named_steps
    preprocessing = steps["preprocessing"].named_steps if "preprocessing" in steps else steps
    columns = preprocessing["columns"]
    configured = []
    for name, transformer, features in columns.transformers_:
        if name == "remainder":
            continue
        stages = transformer.named_steps.values() if isinstance(transformer, Pipeline) else [transformer]
        parameters = []
        for stage in stages:
            params = stage.get_params(deep=False)
            if isinstance(params.get("missing_values"), float) and np.isnan(params["missing_values"]):
                params["missing_values"] = "NaN"
            parameters.append({"type": type(stage).__name__, "parameters": params})
        configured.append({"name": name, "features": list(features), "steps": parameters})
    return {"fit_partition": "training", "transformer": type(columns).__name__, "groups": configured,
            "output_feature_order": list(columns.get_feature_names_out())}


def _model_metadata(
    pipeline: Pipeline, artifact: bytes, saved_at: datetime, selection: dict[str, Any], data: TrainingData
) -> dict[str, Any]:
    steps = pipeline.named_steps
    classifier = steps["classifier"]
    params = classifier.get_params(deep=False)
    training_counts = data.provenance["bundles"]["train"]
    checksum = sha256(artifact).hexdigest()
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "joblib", "threadpoolctl")
    return {
        "schema_version": 1,
        "model_name": selection["model"], "algorithm": type(classifier).__name__, "model_version": f"1.0.0+{checksum[:12]}",
        "training_timestamp_utc": saved_at.isoformat(),
        "training_timestamp_source": "Source artifact last modification time, used as a proxy for the unrecorded fit timestamp.",
        "packaged_at_utc": datetime.now(UTC).isoformat(),
        "feature_names": list(FEATURE_COLUMNS), "expected_feature_count": len(FEATURE_COLUMNS),
        "class_label_mapping": CLASS_LABELS, "score_definition": SCORE_DEFINITION,
        "classification_threshold": selection["threshold"], "decision_rule": "Flag for review when score >= threshold.",
        "validation_metrics": selection["validation_metrics"], "evaluation_split": "validation",
        "training_dataset_fingerprint": data.provenance["source_sha256"],
        "training_split_fingerprint": training_counts["sha256"],
        "training_sample_counts": {"rows": training_counts["rows"], "genuine": training_counts["genuine_rows"],
                                   "fraud": training_counts["fraud_rows"]},
        "preprocessing": _describe_preprocessing(pipeline),
        "imbalance_strategy": {"class_weight": params.get("class_weight"), "smote": "smote" in steps},
        "hyperparameters": params, "random_seed": params.get("random_state", SPLIT_SEED),
        "versions": {"python": platform.python_version(), **{package: version(package) for package in packages}},
        "versions_source": "Environment that loaded and verified the saved model during finalization.",
        "training_duration_seconds": selection["training_time_seconds"],
        "source_artifact": selection["artifact"], "source_report": selection["source_report"],
        "artifact": BEST_MODEL_FILE, "artifact_sha256": checksum,
    }


def finalize_model(
    *, check_only: bool = False, dataset_path: Path = DATASET_PATH, processed_dir: Path = PROCESSED_DIR,
    split_report_path: Path = SPLIT_REPORT_PATH, models_dir: Path = MODELS_DIR, training_dir: Path = TRAINING_DIR,
) -> dict[str, Any]:
    """Select and package a fitted model by reproducing validation decisions."""
    data = load_training_data(dataset_path, processed_dir, split_report_path)
    candidates = load_candidates(data, models_dir, training_dir)
    tuning_path = training_dir / TUNING_REPORT
    tuning = json.loads(tuning_path.read_bytes())
    if (tuning.get("status") != "completed" or tuning.get("evaluation_split") != "validation"
            or tuning.get("data") != data.provenance):
        raise ValueError("Finalization requires the completed tuning report for the verified development splits.")
    candidates.append(_tuned_candidate(tuning, data, training_dir))
    comparison, _, decisions = compare_candidates(candidates, data.validation["y"].to_numpy())
    selection = tuning["selection"]
    if (decisions["selection"] != selection or decisions["threshold_metrics"] != tuning["threshold_metrics"]):
        raise ValueError("Recomputed validation ranks or thresholds differ from the tuning report. Rerun --tune.")

    selected = None
    with threadpool_limits(limits=1):
        for candidate in candidates:
            if Path(candidate.artifact).name != candidate.artifact:
                raise ValueError("Candidate artifacts must be locally generated files in the models directory.")
            artifact, pipeline, saved_at = _read_fitted_pipeline(models_dir / candidate.artifact, candidate)
            reproduced = fraud_probabilities(pipeline, data.validation["X"])
            if not np.allclose(reproduced, candidate.scores, rtol=1e-13, atol=1e-15):
                raise ValueError(f"{candidate.artifact} does not reproduce its archived validation scores.")
            if candidate.name == selection["model"]:
                selected = artifact, pipeline, saved_at, candidate.scores
    if selected is None:
        raise ValueError("The selected candidate has no verified fitted artifact.")
    artifact, pipeline, saved_at, archived_scores = selected
    metadata = _model_metadata(pipeline, artifact, saved_at, selection, data)
    with threadpool_limits(limits=1):
        prediction_service = predictor_from_artifact(artifact, metadata)
        features = data.validation["X"]
        batch = prediction_service.predict_batch(features)
        single = prediction_service.predict_one(features.iloc[0].to_dict())
    labels_match = np.array_equal(batch["predicted_class"], archived_scores >= prediction_service.threshold)
    single_matches = (np.isclose(single["fraud_score"], batch.iloc[0]["fraud_score"], rtol=1e-13, atol=1e-15)
                      and single["predicted_class"] == batch.iloc[0]["predicted_class"]
                      and single["label"] == batch.iloc[0]["label"])
    if (not batch.index.equals(features.index) or not labels_match or not single_matches
            or not np.allclose(batch["fraud_score"], archived_scores, rtol=1e-13, atol=1e-15)):
        raise ValueError("The finalized pipeline does not reproduce the archived scores and threshold decisions.")

    if not check_only:
        with ExitStack() as pending:
            staged_metadata = pending.enter_context(_staged_path(models_dir / MODEL_METADATA_FILE))
            staged_model = pending.enter_context(_staged_path(models_dir / BEST_MODEL_FILE))
            staged_model.write_bytes(artifact)
            staged_metadata.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        LOGGER.info("Packaged %s with validation cutoff %.16g", selection["model"], selection["threshold"])

    return {
        "model_metadata": metadata, "selection": selection, "model_comparison": comparison.to_dict("records"),
        "validation_metrics_by_candidate": decisions["threshold_metrics"], "evaluation_split": "validation",
        "data": data.provenance,
        "checks": {
            "source_and_split_integrity": {"status": "pass", "evidence": data.provenance},
            "candidate_predictions_reproduced": {"status": "pass", "models": [candidate.name for candidate in candidates],
                                                 "validation_rows": len(features)},
            "selection_and_threshold_reproduced": {"status": "pass", "model": selection["model"],
                                                   "threshold": selection["threshold"]},
            "metadata_and_prediction_service": {"status": "pass", "single_and_batch_match": True,
                                                "artifact_sha256": metadata["artifact_sha256"]},
        },
    }


def _run_test_suite() -> dict[str, Any]:
    command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    with TemporaryDirectory() as directory:
        xml = Path(directory) / "pytest.xml"
        run = subprocess.run([*command, f"--junitxml={xml}"], cwd=PROJECT_ROOT, check=False,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        print(run.stdout, end="", flush=True)
        cases = ElementTree.parse(xml).findall(".//testcase") if xml.is_file() else []
    failed = [case.get("name") for case in cases if case.find("failure") is not None or case.find("error") is not None]
    skipped = sum(case.find("skipped") is not None for case in cases)
    passed = len(cases) - len(failed) - skipped
    warnings = search(r"\b(\d+) warnings?\b", run.stdout)
    return {"status": "pass" if run.returncode == 0 and passed else "fail", "exit_code": run.returncode,
            "passed": passed, "failed": len(failed), "failed_tests": failed, "skipped": skipped,
            "warnings": int(warnings[1]) if warnings else 0,
            "command": "python -B -m pytest -q -p no:cacheprovider"}


def _training_summary(report: dict[str, Any]) -> str:
    selection = report["selection"]
    summary = [
        "# Phase 4 training summary",
        "",
        "Validation scores come from the original Phase 2 validation split. Thresholds maximize validation F1. "
        "The table uses those thresholds, and the scores are uncalibrated Class 1 estimates for review.",
        "",
        "| Model | Fit time (s) | Cutoff | Average precision | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | TN / FP / FN / TP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["model_comparison"]:
        model = row["model"]
        metrics = report["validation_metrics_by_candidate"][model]["optimized"]
        matrix = " / ".join(str(value) for group in metrics["confusion_matrix"] for value in group)
        scores = " | ".join(f"{metrics[key]:.4f}" for key in ("average_precision", "roc_auc", "accuracy", "precision", "recall", "f1", "f2"))
        summary.append(f"| `{model}` | {row['training_time_seconds']:.2f} | {metrics['threshold']:.10g} | {scores} | {matrix} |")

    tests = report["checks"]["pytest"]
    summary.extend([
        "", "## Selected model", "",
        f"`{selection['model']}` ranked first with validation average precision of {selection['average_precision']:.6f}. "
        f"Its saved cutoff is `{selection['threshold']}`. The selection policy uses optimized F1, recall, and fit time for ties.",
        "", "The training timestamp uses the source artifact save time because the original run did not record an exact fit timestamp.",
        "", "The fitted pipeline and metadata are saved in `models/best_model.joblib` and `models/model_metadata.json`.",
        "", "## Automated validation", "",
        f"Pytest recorded {tests['passed']} passed, {tests['failed']} failed, {tests['skipped']} skipped, and {tests['warnings']} warnings.",
        "",
    ])
    return "\n".join(summary)


def run_finalization(*, check_only: bool = False) -> dict[str, Any]:
    """Package the model, execute the full tests, and save the Phase 4 audit."""
    report = finalize_model(check_only=check_only)
    if check_only:
        return {"status": "verified", **report}

    suite = _run_test_suite()
    report.update({"phase": 4, "step": 6, "status": suite["status"]})
    report["checks"]["pytest"] = suite
    with ExitStack() as pending:
        staged_report = pending.enter_context(_staged_path(TRAINING_DIR / PHASE_REPORT))
        staged_summary = pending.enter_context(_staged_path(TRAINING_DIR / TRAINING_SUMMARY))
        staged_summary.write_text(_training_summary(report), encoding="utf-8")
        staged_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
