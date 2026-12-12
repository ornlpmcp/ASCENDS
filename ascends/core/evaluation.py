"""Shared evaluation policy for GUI and CLI: default seed and cross-validation.

Both front ends call these helpers so the same data, model, and seed give the
same cross-validation numbers everywhere.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from ascends.utils.validation import canonicalize_task

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42
MAX_CV_FOLDS = 5
MIN_ROWS_FOR_REGRESSION_CV = 10

CV_UNAVAILABLE_SMALL_DATA = (
    f"CV unavailable: needs at least {MIN_ROWS_FOR_REGRESSION_CV} training rows."
)
CV_UNAVAILABLE_CLASS_COUNTS = (
    "CV unavailable: every class needs at least 2 training rows for stratified folds."
)
CV_UNAVAILABLE_FAILED = "CV unavailable: cross-validation failed for this dataset/model."

_SCORING = {
    "regression": {"r2": "r2", "mae": "neg_mean_absolute_error"},
    "classification": {"accuracy": "accuracy", "f1": "f1_weighted"},
}
_PRIMARY = {"regression": ("r2", "R2"), "classification": ("accuracy", "Accuracy")}


def resolve_seed(value: Any) -> int:
    """Turn a user seed (int, numeric string, None, or 'auto') into an int.

    The default is the fixed ``DEFAULT_SEED`` so GUI and CLI runs reproduce;
    'auto' opts into a time-based seed.
    """
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return DEFAULT_SEED
    if isinstance(value, str) and value.strip().lower() == "auto":
        import time

        return int(time.time() * 1000) % (2**32 - 1)
    try:
        return int(value)
    except (TypeError, ValueError):
        return DEFAULT_SEED


def cv_splitter(task: str, y: Any, seed: int):
    """Return ``(splitter, None)`` or ``(None, reason)`` for the training rows."""
    task = canonicalize_task(task)
    y_series = pd.Series(y)
    if task == "classification":
        counts = y_series.value_counts(dropna=True)
        if len(counts) < 2 or int(counts.min()) < 2:
            return None, CV_UNAVAILABLE_CLASS_COUNTS
        n_splits = min(MAX_CV_FOLDS, int(counts.min()))
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), None
    if len(y_series) < MIN_ROWS_FOR_REGRESSION_CV:
        return None, CV_UNAVAILABLE_SMALL_DATA
    return KFold(n_splits=MAX_CV_FOLDS, shuffle=True, random_state=seed), None


def cross_validate_model(
    estimator: Any, X: Any, y: Any, task: str, seed: int
) -> tuple[dict[str, float], Optional[str]]:
    """Cross-validate on training rows only.

    Returns ``(scores, None)`` where scores holds ``n_splits`` and
    ``<metric>_mean`` / ``<metric>_std`` for the task's two metrics
    (r2 and mae, or accuracy and f1), or ``({}, reason)`` when CV is skipped.
    """
    task = canonicalize_task(task)
    splitter, reason = cv_splitter(task, y, seed)
    if splitter is None:
        return {}, reason
    scoring = _SCORING[task]
    try:
        raw = cross_validate(estimator, X, y, cv=splitter, scoring=scoring)
    except Exception as exc:
        logger.warning("Cross-validation was skipped: %s", exc)
        return {}, CV_UNAVAILABLE_FAILED

    scores: dict[str, float] = {"n_splits": float(splitter.get_n_splits())}
    for name in scoring:
        values = np.asarray(raw[f"test_{name}"], dtype=np.float64)
        if not np.isfinite(values).all():
            return {}, CV_UNAVAILABLE_FAILED
        if name == "mae":
            values = -values
        scores[f"{name}_mean"] = float(np.mean(values))
        scores[f"{name}_std"] = float(np.std(values))
    return scores, None


def cv_headline(scores: dict[str, float], task: str) -> Optional[dict[str, float | str]]:
    """Return the one-line CV summary (primary metric) shown in GUI and reports."""
    if not scores:
        return None
    key, label = _PRIMARY[canonicalize_task(task)]
    return {
        "metric": label,
        "mean": scores[f"{key}_mean"],
        "std": scores[f"{key}_std"],
        "n_splits": int(scores.get("n_splits", 0)),
    }


def baseline_predictions(y_train: Any, n_rows: int, task: str) -> np.ndarray:
    """Predictions of the simplest possible model, for comparison with a real one.

    Regression: always predict the training mean.
    Classification: always predict the most common training class.
    """
    task = canonicalize_task(task)
    y_series = pd.Series(y_train).dropna()
    if task == "classification":
        value = y_series.value_counts().idxmax()
        return np.array([value] * n_rows)
    return np.full(n_rows, float(y_series.mean()), dtype=np.float64)


BASELINE_LABEL = {
    "regression": "always predict the training mean",
    "classification": "always predict the most common class",
}


LEARNING_CURVE_STEPS = 5


def learning_curve_summary(
    estimator, X, y, task: str, seed: int = DEFAULT_SEED, flexible: bool = False
) -> Dict[str, Any]:
    """Score vs. number of training rows, cross-validated on the training rows.

    Answers "would more experiments help?". Returns sizes, train/validation
    means and stds, the metric name, and a plain-language ``advice`` string.
    """
    from sklearn.base import clone
    from sklearn.model_selection import learning_curve

    task = canonicalize_task(task)
    splitter, reason = cv_splitter(task, y, seed)
    if splitter is None:
        raise ValueError(reason or "Not enough rows for a learning curve.")
    metric, scoring = ("R2", "r2") if task == "regression" else ("F1", "f1_weighted")
    sizes, train_scores, val_scores = learning_curve(
        clone(estimator),
        X,
        y,
        cv=splitter,
        scoring=scoring,
        train_sizes=np.linspace(0.2, 1.0, LEARNING_CURVE_STEPS),
        shuffle=True,
        random_state=seed,
        error_score=np.nan,
    )
    val_mean = np.nanmean(val_scores, axis=1)
    val_std = np.nanstd(val_scores, axis=1)
    train_mean = np.nanmean(train_scores, axis=1)
    gain = float(val_mean[-1] - val_mean[-2])
    gap = float(train_mean[-1] - val_mean[-1])
    noise = max(0.01, float(val_std[-1]) / 2)
    # Flexible models (forests, boosting, GP, kNN) fit training rows almost
    # exactly by design, so their train/validation gap says little.
    if gain > noise:
        advice = (
            f"Still improving: validation {metric} rose by {gain:.3f} over the last step. "
            "More experiments will probably make the model better."
        )
    elif gap > 0.1 and not flexible:
        advice = (
            f"Levelled off with a gap of {gap:.2f} between train and validation {metric}. "
            "More rows of the same kind help little; try new inputs or a simpler model."
        )
    else:
        advice = (
            f"Levelled off: validation {metric} barely changes with more rows. "
            "To improve, measure new inputs or reduce measurement noise rather than repeat the same experiments."
        )
    return {
        "metric": metric,
        "sizes": [int(v) for v in sizes],
        "train_mean": [float(v) for v in train_mean],
        "val_mean": [float(v) for v in val_mean],
        "val_std": [float(v) for v in val_std],
        "advice": advice,
    }
