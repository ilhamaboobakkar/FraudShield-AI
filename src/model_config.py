"""Reproducible classifier factories and laptop-friendly training profiles."""

from typing import Any, Literal

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .preprocessing import SPLIT_SEED

MODEL_FACTORIES = {
    "logistic-regression": LogisticRegression,
    "random-forest": RandomForestClassifier,
}

LOGISTIC_EXPERIMENTS: dict[str, Literal["balanced"] | None] = {
    "logistic_regression": None,
    "weighted_logistic_regression": "balanced",
}
FOREST_EXPERIMENTS: dict[str, Literal["balanced_subsample"] | None] = {
    "random_forest": None,
    "weighted_random_forest": "balanced_subsample",
}
FOREST_DEFAULT_JOBS = 2

TRAINING_PROFILES = {
    "fast": {
        "logistic-regression": {"max_iter": 200, "tol": 1e-4},
        "random-forest": {"n_estimators": 32, "max_depth": 12, "min_samples_leaf": 4, "max_samples": 0.4},
    },
    "full": {
        "logistic-regression": {"max_iter": 1000, "tol": 1e-6},
        "random-forest": {"n_estimators": 128, "max_depth": 20, "min_samples_leaf": 2, "max_samples": None},
    },
}


def model_parameters(model: str, profile: str, *, jobs: int = 1) -> dict[str, Any]:
    """Return a fresh parameter dictionary for the chosen model and profile."""
    if model not in MODEL_FACTORIES:
        raise ValueError(f"Unknown model {model!r}. Choose {', '.join(MODEL_FACTORIES)}.")
    validate_training_options(profile, jobs)

    parameters = {"random_state": SPLIT_SEED, **TRAINING_PROFILES[profile][model]}
    if model == "logistic-regression":
        return {**parameters, "solver": "liblinear", "class_weight": "balanced"}
    return {**parameters, "class_weight": "balanced_subsample", "n_jobs": jobs}


def validate_training_options(profile: str, jobs: int) -> None:
    """Validate the shared profile and CPU options."""
    if profile not in TRAINING_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose {', '.join(TRAINING_PROFILES)}.")
    if type(jobs) is not int or jobs < 1:
        raise ValueError("CPU jobs must be a positive integer.")


def build_classifier(model: str, profile: str, *, jobs: int = 1) -> ClassifierMixin:
    """Build an unfitted classifier without accessing any data."""
    parameters = model_parameters(model, profile, jobs=jobs)
    return MODEL_FACTORIES[model](**parameters)


def build_logistic_classifier(class_weight: Literal["balanced"] | None) -> LogisticRegression:
    """Use identical solver settings for both class-weight experiments."""
    return LogisticRegression(
        solver="lbfgs", max_iter=1000, random_state=SPLIT_SEED, class_weight=class_weight
    )


def build_forest_classifier(
    profile: str,
    class_weight: Literal["balanced_subsample"] | None,
    *,
    jobs: int = FOREST_DEFAULT_JOBS,
    max_depth: int | None = None,
) -> RandomForestClassifier:
    """Build one of the paired forests with the same settings except class weight."""
    validate_training_options(profile, jobs)
    if max_depth is not None and (profile != "full" or type(max_depth) is not int or max_depth < 1):
        raise ValueError("Set a positive --max-depth only for the full Random Forest profile.")
    trees, depth = (50, 12) if profile == "fast" else (150, max_depth or 20)
    return RandomForestClassifier(
        n_estimators=trees,
        max_depth=depth,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=SPLIT_SEED,
        n_jobs=jobs,
        class_weight=class_weight,
    )
