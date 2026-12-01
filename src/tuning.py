"""Train-only randomized search and validation-only model selection."""

import json
import logging
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from .evaluate import evaluate_binary_scores
from .model_config import build_forest_classifier, build_logistic_classifier, validate_training_options
from .model_utils import TrainingData, build_classifier_pipeline, fraud_probabilities, load_training_data
from .preprocessing import DATASET_PATH, PROCESSED_DIR, SPLIT_REPORT_PATH, SPLIT_SEED, TransactionSplit, _staged_path
from .thresholds import DEFAULT_THRESHOLD, analyze_thresholds, save_threshold_chart

LOGGER = logging.getLogger(__name__)
EXPERIMENT_REPORTS = {
    "logistic_regression_results.json": "logistic_regression",
    "random_forest_results.json": "random_forest",
    "smote_results.json": "logistic_regression",
    "smote_random_forest_results.json": "random_forest",
}
SEARCH_SPACES = {
    "logistic_regression": {
        "classifier__C": [0.01, 0.1, 1, 10],
        "classifier__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "classifier__n_estimators": [30, 50, 80],
        "classifier__max_depth": [8, 12, 16],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__class_weight": [None, "balanced_subsample"],
    },
}
SELECTION_ORDER = ["average_precision", "optimized_f1", "optimized_recall", "training_time_seconds", "model"]


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    scores: np.ndarray
    average_precision: float
    training_time_seconds: float
    artifact: str
    artifact_sha256: str
    source: str


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_candidates(data: TrainingData, models_dir: Path, training_dir: Path) -> list[Candidate]:
    """Load validation scores from completed experiment archives and verify provenance."""
    labels = data.validation["y"].to_numpy()
    source_ids = data.validation["X"].index.to_numpy()
    candidates = []
    for filename, family in EXPERIMENT_REPORTS.items():
        path = training_dir / filename
        if not path.is_file():
            continue
        report = json.loads(path.read_bytes())
        if (report.get("status") != "completed" or report.get("evaluation_split") != "validation"
                or report.get("data") != data.provenance or report.get("threshold") != DEFAULT_THRESHOLD):
            raise ValueError(f"{path.name} must be a completed report for the current splits and threshold 0.5.")
        scores_info = report["validation_scores"]
        score_path = training_dir / scores_info["file"]
        if _sha(score_path) != scores_info["sha256"]:
            raise ValueError(f"Validation score checksum mismatch for {score_path.name}.")
        with np.load(score_path, allow_pickle=False) as archive:
            if (not np.array_equal(archive["source_row_id"], source_ids)
                    or not np.array_equal(archive["y_true"], labels)):
                raise ValueError(f"{score_path.name} has misaligned validation rows or labels.")
            for name, model in report["models"].items():
                scores = archive[name]
                if (scores.shape != labels.shape or not np.isfinite(scores).all()
                        or ((scores < 0) | (scores > 1)).any()):
                    raise ValueError(f"{score_path.name} has invalid validation scores for {name}.")
                metrics = evaluate_binary_scores(labels, scores, threshold=DEFAULT_THRESHOLD)
                if metrics != model["validation_metrics"]:
                    raise ValueError(f"The validation metrics for {name} disagree with its archived scores.")
                artifact = model["artifact"]
                if _sha(models_dir / artifact) != model["artifact_sha256"]:
                    raise ValueError(f"Model artifact checksum mismatch for {artifact}.")
                candidates.append(Candidate(
                    name, family, scores, metrics["average_precision"], model["training_time_seconds"],
                    artifact, model["artifact_sha256"], filename,
                ))
    if not candidates:
        raise ValueError("Tuning needs a completed experiment with a validation score archive.")
    if len({candidate.name for candidate in candidates}) != len(candidates):
        raise ValueError("Completed experiment reports contain repeated model names.")
    return candidates


def build_training_folds(train: TransactionSplit) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Keep identical feature rows together, including rows with missing values."""
    features, labels = train["X"], train["y"]
    groups = features.groupby(features.columns.tolist(), sort=False, dropna=False).ngroup().to_numpy(dtype=np.intp)
    sizes = np.bincount(groups)
    repeated_groups = int(np.count_nonzero(sizes > 1))
    if repeated_groups:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
        folds = list(splitter.split(features, labels, groups))
    else:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
        folds = list(splitter.split(features, labels))

    fold_counts = []
    for number, (fit, score) in enumerate(folds, start=1):
        group_overlap = len(np.intersect1d(groups[fit], groups[score]))
        train_fraud, fold_fraud = int(labels.iloc[fit].sum()), int(labels.iloc[score].sum())
        if group_overlap or not (0 < train_fraud < len(fit) and 0 < fold_fraud < len(score)):
            raise ValueError(f"Training fold {number} has duplicate leakage or is missing a class.")
        fold_counts.append({"fold": number, "fit_rows": len(fit), "fit_fraud": train_fraud,
                            "score_rows": len(score), "score_fraud": fold_fraud, "group_overlap": group_overlap})
    return folds, {"splitter": type(splitter).__name__, "repeated_feature_groups": repeated_groups,
                   "duplicate_rows_after_first": int(len(groups) - len(sizes)), "folds": fold_counts}


def _search_or_resume(
    data: TrainingData, folds: list[tuple[np.ndarray, np.ndarray]], config: dict[str, Any], training_dir: Path
) -> tuple[dict[str, Any], Path, bool]:
    family = config["family"]
    classifier = (build_forest_classifier("fast", None, jobs=1) if family == "random_forest"
                  else build_logistic_classifier(None))
    pipeline = build_classifier_pipeline(classifier)
    signature = {
        **config, "data": data.provenance, "scikit_learn_version": sklearn.__version__,
        "estimator_parameters": classifier.get_params(deep=False),
        "fold_indices_sha256": sha256(np.concatenate([score for _, score in folds]).astype("<i8").tobytes()).hexdigest(),
        "pipeline_sources": {name: _sha(Path(__file__).with_name(name))
                             for name in ("tuning.py", "feature_preprocessing.py", "model_utils.py")},
    }
    key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    checkpoint = training_dir / f".tuning_checkpoint_{key}.joblib"
    if checkpoint.is_file():
        try:
            saved = joblib.load(checkpoint)
            if saved["signature"] == signature:
                LOGGER.info("Reusing completed search checkpoint %s", checkpoint.name)
                return saved, checkpoint, True
        except (OSError, ValueError, KeyError, EOFError, UnpicklingError) as error:
            LOGGER.warning("Could not reuse %s. %s", checkpoint.name, error)

    jobs = config["n_jobs"]
    search = RandomizedSearchCV(
        pipeline, config["parameter_space"], n_iter=config["n_iter"], cv=folds, scoring="average_precision",
        random_state=SPLIT_SEED, n_jobs=jobs, pre_dispatch=jobs, refit=True, error_score="raise", verbose=2,
    )
    LOGGER.info("Searching %s with %d candidates, %d folds and %d workers", family, config["n_iter"], len(folds), jobs)
    started = perf_counter()
    with threadpool_limits(limits=1), joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        search.fit(data.train["X"], data.train["y"])
    saved = {
        "signature": signature, "pipeline": search.best_estimator_, "cv_results": search.cv_results_,
        "best_params": search.best_params_, "best_cv_average_precision": float(search.best_score_),
        "refit_time_seconds": float(search.refit_time_), "search_time_seconds": perf_counter() - started,
    }
    with _staged_path(checkpoint) as staged:
        joblib.dump(saved, staged, compress=3)
    LOGGER.info("Search completed in %.2f seconds. Best CV average precision %.6f",
                saved["search_time_seconds"], saved["best_cv_average_precision"])
    return saved, checkpoint, False


def compare_candidates(candidates: list[Candidate], labels: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Rank by average precision, then optimized F1, recall, and training time."""
    analyses, rows, summaries = [], [], {}
    for candidate in candidates:
        curve, summary = analyze_thresholds(labels, candidate.scores)
        analyses.append(curve.assign(model=candidate.name))
        rows.append({
            "model": candidate.name, "family": candidate.family, "artifact": candidate.artifact,
            "artifact_sha256": candidate.artifact_sha256, "source_report": candidate.source,
            "average_precision": candidate.average_precision, "roc_auc": summary["default"]["roc_auc"],
            "training_time_seconds": candidate.training_time_seconds,
            **{f"{decision}_{metric}": values[metric] for decision, values in summary.items()
               for metric in ("threshold", "accuracy", "precision", "recall", "f1", "f2", "predicted_fraud")},
        })
        summaries[candidate.name] = summary

    comparison = pd.DataFrame(rows).sort_values(SELECTION_ORDER, ascending=[False, False, False, True, True])
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    winner = comparison.iloc[0].to_dict()
    selection = {**winner, "threshold": winner["optimized_threshold"], "validation_metrics": summaries[winner["model"]],
                 "rationale": ("Ranked by validation average precision, then optimized F1, optimized recall, "
                               "lower training time and model name for exact ties.")}
    analysis = pd.concat(analyses, ignore_index=True)
    return comparison, analysis[["model", *[column for column in analysis.columns if column != "model"]]], {
        "selection": selection, "threshold_metrics": summaries,
    }


def run_tuning(
    profile: str, *, jobs: int = 2, check_only: bool = False,
    dataset_path: Path = DATASET_PATH, processed_dir: Path = PROCESSED_DIR,
    split_report_path: Path = SPLIT_REPORT_PATH, models_dir: Path = DATASET_PATH.parents[1] / "models",
    training_dir: Path = SPLIT_REPORT_PATH.parent / "training",
) -> dict[str, Any]:
    """Tune the leading family, compare thresholds, and publish scoped artifacts."""
    validate_training_options(profile, jobs)
    data = load_training_data(dataset_path, processed_dir, split_report_path)
    candidates = load_candidates(data, models_dir, training_dir)
    leader = min(candidates, key=lambda candidate: (-candidate.average_precision, candidate.name))
    folds, fold_audit = build_training_folds(data.train)
    config = {"profile": profile, "family": leader.family, "parameter_space": SEARCH_SPACES[leader.family],
              "n_iter": 4 if profile == "fast" else 8, "n_jobs": jobs, "scoring": "average_precision",
              "random_state": SPLIT_SEED, "splitter": fold_audit["splitter"]}
    report = {
        "status": "verified", "search": config, "cross_validation": fold_audit, "data": data.provenance,
        "evaluation_split": "validation", "default_threshold": DEFAULT_THRESHOLD,
        "leading_existing_candidate": {"model": leader.name, "validation_average_precision": leader.average_precision},
        "existing_validation_average_precision": {candidate.name: candidate.average_precision for candidate in candidates},
    }
    LOGGER.info("Read %d completed candidates. Leading model: %s (validation AP %.6f)",
                len(candidates), leader.name, leader.average_precision)
    if check_only:
        return report

    saved, checkpoint, resumed = _search_or_resume(data, folds, config, training_dir)
    pipeline = saved["pipeline"]
    labels = data.validation["y"].to_numpy()
    with threadpool_limits(limits=1):
        tuned_scores = fraud_probabilities(pipeline, data.validation["X"])
    tuned_metrics = evaluate_binary_scores(labels, tuned_scores, threshold=DEFAULT_THRESHOLD)
    name = f"tuned_{leader.family}"
    artifact = models_dir / f"{name}.joblib"
    report_path = training_dir / "hyperparameter_results.json"
    cv_results = pd.DataFrame(saved["cv_results"]).sort_values("rank_test_score", kind="stable")
    cv_results["params"] = cv_results["params"].map(lambda params: json.dumps(params, sort_keys=True))

    # Only publish new tuning artifacts, with the checksum manifest committed last.
    with ExitStack() as pending:
        staged_report = pending.enter_context(_staged_path(report_path))
        staged_model = pending.enter_context(_staged_path(artifact))
        joblib.dump(pipeline, staged_model, compress=3)
        artifact_sha = _sha(staged_model)
        candidates.append(Candidate(name, leader.family, tuned_scores, tuned_metrics["average_precision"],
                                    saved["refit_time_seconds"], artifact.name, artifact_sha, report_path.name))
        comparison, threshold_analysis, decisions = compare_candidates(candidates, labels)
        outputs = {}
        for filename, table in [("cv_results.csv", cv_results), ("threshold_analysis.csv", threshold_analysis),
                                ("model_comparison.csv", comparison)]:
            staged = pending.enter_context(_staged_path(training_dir / filename))
            table.to_csv(staged, index=False)
            outputs[filename] = _sha(staged)
        chart = pending.enter_context(_staged_path(training_dir / "threshold_optimization.png"))
        save_threshold_chart(comparison, threshold_analysis, chart)
        outputs["threshold_optimization.png"] = _sha(chart)
        scores_path = pending.enter_context(_staged_path(training_dir / "tuned_validation_scores.npz"))
        with scores_path.open("wb") as stream:
            np.savez_compressed(stream, source_row_id=data.validation["X"].index.to_numpy(), y_true=labels,
                                **{name: tuned_scores})
        outputs["tuned_validation_scores.npz"] = _sha(scores_path)
        report.update({
            "status": "completed", "best_params": saved["best_params"], "best_cv_average_precision": saved["best_cv_average_precision"],
            "search_time_seconds": saved["search_time_seconds"], "refit_time_seconds": saved["refit_time_seconds"],
            "checkpoint": {"file": checkpoint.name, "reused": resumed},
            "tuned_candidate": {"model": name, "artifact": artifact.name, "sha256": artifact_sha,
                                "validation_average_precision": tuned_metrics["average_precision"]},
            "threshold_policy": "Maximize validation F1 using scores >= cutoff, preferring the highest cutoff on exact ties.",
            "score_definition": "Uncalibrated model scores for Class 1.",
            "confusion_matrix_labels": [0, 1], "output_sha256": outputs, **decisions,
        })
        staged_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    winner = report["selection"]
    LOGGER.info("Validation winner: %s (AP %.6f, cutoff %.6g)", winner["model"], winner["average_precision"], winner["threshold"])
    return report
