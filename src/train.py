"""Verify development splits and run a reproducible classifier pipeline."""

import argparse
import json
import logging
import warnings
from collections.abc import Sequence
from contextlib import ExitStack
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .evaluate import evaluate_binary_scores
from .feature_importance import save_forest_feature_importance
from .model_config import (
    FOREST_DEFAULT_JOBS,
    FOREST_EXPERIMENTS,
    LOGISTIC_EXPERIMENTS,
    MODEL_FACTORIES,
    TRAINING_PROFILES,
    build_forest_classifier,
    build_logistic_classifier,
    validate_training_options,
)
from .model_utils import (
    TrainingData,
    build_classifier_pipeline,
    build_training_pipeline,
    fraud_probabilities,
    load_training_data,
)
from .preprocessing import DATASET_PATH, FEATURE_COLUMNS, PROCESSED_DIR, SPLIT_REPORT_PATH, SPLIT_SEED, _staged_path
from .smote_training import build_smote_pipeline, load_logistic_reference_metrics, save_class_balance_chart

MODELS_DIR = DATASET_PATH.parents[1] / "models"
TRAINING_OUTPUT_DIR = SPLIT_REPORT_PATH.parent / "training"
LOGGER = logging.getLogger(__name__)
EXPERIMENT_PREFIXES = {
    "logistic": "logistic_regression",
    "random_forest": "random_forest",
    "smote": "smote",
    "smote_random_forest": "smote_random_forest",
}
SMOTE_MODELS = ("smote", "smote_random_forest")
FOREST_MODELS = ("random_forest", "smote_random_forest")


def _log_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    LOGGER.log(level, json.dumps({"event": event, "level": logging.getLevelName(level), **fields}))


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run_training(
    model: str,
    profile: str,
    *,
    jobs: int | None = None,
    max_depth: int | None = None,
    check_only: bool = False,
    dataset_path: Path = DATASET_PATH,
    processed_dir: Path = PROCESSED_DIR,
    split_report_path: Path = SPLIT_REPORT_PATH,
    models_dir: Path = MODELS_DIR,
    training_dir: Path = TRAINING_OUTPUT_DIR,
) -> dict[str, Any]:
    """Verify inputs and optionally fit and save the requested pipelines."""
    experiment = model in EXPERIMENT_PREFIXES
    if jobs is None:
        jobs = FOREST_DEFAULT_JOBS if model in FOREST_MODELS else 1
    if max_depth is not None and model not in FOREST_MODELS:
        raise ValueError("--max-depth is available for the full random_forest and smote_random_forest profiles.")

    if model == "logistic":
        validate_training_options(profile, jobs)
        pipelines = {
            name: build_classifier_pipeline(build_logistic_classifier(class_weight))
            for name, class_weight in LOGISTIC_EXPERIMENTS.items()
        }
    elif model == "random_forest":
        pipelines = {
            name: build_classifier_pipeline(build_forest_classifier(profile, class_weight, jobs=jobs, max_depth=max_depth))
            for name, class_weight in FOREST_EXPERIMENTS.items()
        }
    elif model == "smote":
        validate_training_options(profile, jobs)
        pipelines = {"smote_logistic_regression": build_smote_pipeline(build_logistic_classifier(None))}
    elif model == "smote_random_forest":
        classifier = build_forest_classifier(profile, None, jobs=jobs, max_depth=max_depth)
        pipelines = {"smote_random_forest": build_smote_pipeline(classifier)}
    else:
        pipelines = {model: build_training_pipeline(model, profile, jobs=jobs)}
    parameters = {name: pipeline.named_steps["classifier"].get_params(deep=False) for name, pipeline in pipelines.items()}

    _log_event("data_verification_started", model=model, profile=profile, jobs=jobs)
    start = perf_counter()
    data = load_training_data(dataset_path, processed_dir, split_report_path)
    timings = {"data_verification": perf_counter() - start}
    bundles = data.provenance["bundles"]
    _log_event(
        "data_verified", train_rows=bundles["train"]["rows"],
        validation_rows=bundles["validation"]["rows"], source_sha256=data.provenance["source_sha256"],
        seconds=timings["data_verification"],
    )
    record = {
        "status": "verified",
        "model": model,
        "profile": profile,
        "jobs": jobs,
        "random_state": SPLIT_SEED,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": "Class",
        "parameters": parameters if experiment else parameters[model],
        "scikit_learn_version": sklearn.__version__,
        "data": data.provenance,
        "timing_seconds": timings,
    }
    if model in SMOTE_MODELS:
        sampler = next(iter(pipelines.values())).named_steps["smote"]
        record["smote_parameters"] = sampler.get_params(deep=False)
        record["imbalanced_learn_version"] = version("imbalanced-learn")
    if check_only:
        _log_event("check_only_completed", model=model, profile=profile, jobs=jobs)
        return record
    if experiment:
        return _run_experiments(pipelines, data, record, models_dir, training_dir)

    pipeline = pipelines[model]
    run_id = f"{model}-{profile}-{uuid4().hex[:12]}"
    _log_event("training_started", run_id=run_id, model=model, profile=profile, jobs=jobs)
    # Forest trees can run in parallel. Limit nested native-library threads.
    with threadpool_limits(limits=1):
        start = perf_counter()
        pipeline.fit(data.train["X"], data.train["y"])
        timings["fit"] = perf_counter() - start
        _log_event("training_completed", run_id=run_id, seconds=timings["fit"])

        start = perf_counter()
        probabilities = fraud_probabilities(pipeline, data.validation["X"])
        timings["validation_inference"] = perf_counter() - start
    _log_event("validation_inference_checked", run_id=run_id, rows=len(probabilities),
               seconds=timings["validation_inference"])

    artifact = models_dir / f"{run_id}.joblib"
    report = training_dir / f"{run_id}.json"
    record.update({
        "status": "completed", "run_id": run_id, "model_artifact": artifact.name,
        "validation_inference_check": "passed",
    })
    # The manifest is published last so an incomplete run has no success record.
    with ExitStack() as pending:
        staged_report = pending.enter_context(_staged_path(report))
        staged_model = pending.enter_context(_staged_path(artifact))
        joblib.dump(pipeline, staged_model, compress=3)
        staged_report.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log_event("artifacts_saved", run_id=run_id, model_path=str(artifact), report_path=str(report))
    return record


def _run_experiments(
    pipelines: dict[str, Pipeline],
    data: TrainingData,
    record: dict[str, Any],
    models_dir: Path,
    training_dir: Path,
) -> dict[str, Any]:
    model = record["model"]
    artifact_prefix = EXPERIMENT_PREFIXES[model]
    threshold = 0.5
    reference_metrics = None
    if model == "smote":
        reference_metrics = load_logistic_reference_metrics(
            training_dir / "logistic_regression_results.json", data.provenance, threshold
        )
    labels = data.validation["y"]
    scores = {}
    results = {}
    experiments_start = perf_counter()
    # Fit the models in sequence and cap nested native-library threads.
    with threadpool_limits(limits=1):
        for step, (name, pipeline) in enumerate(pipelines.items(), start=1):
            _log_event(f"{model}_fit_started", experiment=name, step=step, total_experiments=len(pipelines))
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                start = perf_counter()
                pipeline.fit(data.train["X"], data.train["y"])
                fit_seconds = perf_counter() - start

            convergence_warnings = []
            for warning in captured:
                message = str(warning.message)
                if issubclass(warning.category, ConvergenceWarning):
                    convergence_warnings.append(message)
                _log_event(f"{model}_fit_warning", level=logging.WARNING, experiment=name,
                           category=warning.category.__name__, message=message)
            _log_event(f"{model}_fit_completed", experiment=name, step=step, training_time_seconds=fit_seconds)

            scores[name] = fraud_probabilities(pipeline, data.validation["X"])
            metrics = evaluate_binary_scores(labels, scores[name], threshold=threshold)
            result = {
                "artifact": f"{name}.joblib",
                "training_time_seconds": fit_seconds,
                "validation_metrics": metrics,
            }
            if model not in FOREST_MODELS:
                result.update({
                    "n_iter": pipeline.named_steps["classifier"].n_iter_.tolist(),
                    "convergence_warnings": convergence_warnings,
                })
            if model in SMOTE_MODELS:
                resampling = pipeline.named_steps["smote"].resampling_report_
                result["resampling"] = resampling
                _log_event("smote_training_resampled", experiment=name, **resampling)
            results[name] = result
            _log_event(f"{model}_validation_completed", experiment=name, threshold=threshold,
                       training_time_seconds=fit_seconds, convergence_warning_count=len(convergence_warnings),
                       metrics=metrics)

    record["timing_seconds"]["experiments"] = perf_counter() - experiments_start
    report_path = training_dir / f"{artifact_prefix}_results.json"
    scores_path = training_dir / f"{artifact_prefix}_validation_scores.npz"
    record.update({
        "status": "completed",
        "evaluation_split": "validation",
        "threshold": threshold,
        "decision_rule": "Predict Class 1 when its probability is greater than or equal to the threshold.",
        "confusion_matrix_labels": [0, 1],
        "models": results,
        "validation_scores": {
            "file": scores_path.name,
            "rows": len(labels),
            "source_row_id_array": "source_row_id",
            "true_label_array": "y_true",
            "fraud_probability_arrays": list(scores),
        },
    })
    if reference_metrics is not None:
        reference_metrics["metrics"]["smote_logistic_regression"] = results["smote_logistic_regression"]["validation_metrics"]
        record["validation_comparison"] = reference_metrics
    # Stage every file before publishing the report, which records the exact artifacts.
    with ExitStack() as pending:
        staged_report = pending.enter_context(_staged_path(report_path))
        staged_scores = pending.enter_context(_staged_path(scores_path))
        with staged_scores.open("wb") as stream:
            np.savez_compressed(stream, source_row_id=labels.index.to_numpy(), y_true=labels.to_numpy(), **scores)
        record["validation_scores"]["sha256"] = _file_sha256(staged_scores)

        for name, pipeline in pipelines.items():
            staged_model = pending.enter_context(_staged_path(models_dir / results[name]["artifact"]))
            joblib.dump(pipeline, staged_model, compress=3)
            results[name]["artifact_sha256"] = _file_sha256(staged_model)

        if model == "random_forest":
            csv_path = training_dir / "random_forest_feature_importance.csv"
            chart_path = training_dir / "random_forest_feature_importance.png"
            staged_csv = pending.enter_context(_staged_path(csv_path))
            staged_chart = pending.enter_context(_staged_path(chart_path))
            save_forest_feature_importance(pipelines, staged_csv, staged_chart)
            record["feature_importance"] = {
                "method": "Normalized mean decrease in impurity from the fitted training trees.",
                "csv": {"file": csv_path.name, "sha256": _file_sha256(staged_csv)},
                "chart": {"file": chart_path.name, "sha256": _file_sha256(staged_chart)},
            }
        if model in SMOTE_MODELS:
            chart_name = "class_balance_comparison.png" if model == "smote" else "smote_random_forest_class_balance.png"
            staged_chart = pending.enter_context(_staged_path(training_dir / chart_name))
            resampling = next(iter(results.values()))["resampling"]
            save_class_balance_chart(resampling, staged_chart)
            record["class_balance_chart"] = {"file": chart_name, "sha256": _file_sha256(staged_chart)}
        staged_report.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log_event(f"{model}_artifacts_saved", report_path=str(report_path), scores_path=str(scores_path),
               model_paths=[str(models_dir / result["artifact"]) for result in results.values()])
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--model", choices=(*MODEL_FACTORIES, *EXPERIMENT_PREFIXES), default="logistic-regression",
                        help="Use smote for SMOTE Logistic Regression or opt in to smote_random_forest.")
    action.add_argument("--tune", action="store_true", help="Tune the leading family and select validation thresholds.")
    action.add_argument("--finalize", action="store_true", help="Package the selected model and run the Phase 4 audit.")
    parser.add_argument("--profile", choices=TRAINING_PROFILES, default="fast")
    parser.add_argument("--jobs", type=int, help="Worker count. Tuning and paired forest runs default to 2.")
    parser.add_argument("--max-depth", type=int, help="Maximum tree depth for full forest experiments (default: 20).")
    parser.add_argument("--check-only", action="store_true", help="Verify data and configuration without fitting.")
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    if (args.tune or args.finalize) and args.max_depth is not None:
        parser.error("Use --max-depth with a full forest training run.")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.finalize:
            from .finalize import run_finalization

            report = run_finalization(check_only=args.check_only)
            return int(report["status"] == "fail")
        if args.tune:
            from .tuning import run_tuning

            run_tuning(args.profile, jobs=args.jobs or 2, check_only=args.check_only)
        else:
            run_training(args.model, args.profile, jobs=args.jobs, max_depth=args.max_depth, check_only=args.check_only)
    except (OSError, ValueError, EOFError, UnpicklingError) as error:
        operation = "finalization" if args.finalize else "tuning" if args.tune else "training"
        _log_event(f"{operation}_failed", level=logging.ERROR,
                   model=args.model, profile=args.profile, error=str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
