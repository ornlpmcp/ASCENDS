"""Purpose: shared GUI/CLI correlation analysis (Pearson, Spearman, MI, dCor).
Created: pre-existing; original date unknown. Header/update: 2026-12-21.
Authoring agent/model: Codex; exact runtime identifier unavailable.
Rationale: score nominal multiclass targets without imposing arbitrary order.
Inputs: numeric features, targets, task and metric options.
Outputs: finite association scores and ranked tables; multiclass log notice.
"""

import logging
from ascends.utils.validation import canonicalize_task
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif

logger = logging.getLogger(__name__)


def _safe_neighbors(n: int, default: int = 3) -> int:
    """Determine a safe number of neighbors for mutual information calculation."""
    return min(max(1, default), max(1, n - 1))


def _encode_target(target: pd.Series, task: str) -> pd.Series:
    """Return numeric values; classification codes identify classes, not order."""
    if task != "classification":
        return pd.to_numeric(target, errors="coerce")

    valid_target = target.notna()
    non_missing = target.loc[valid_target]
    encoded = pd.Series(np.nan, index=target.index, dtype=float)
    try:
        codes, _ = pd.factorize(non_missing, sort=True)
    except TypeError:
        codes, _ = pd.factorize(non_missing.astype(str), sort=True)
    encoded.loc[valid_target] = codes
    return encoded


def _complete_cases(
    feature: pd.Series, target: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned finite feature and target values."""
    pairs = pd.concat([feature, target], axis=1).apply(pd.to_numeric, errors="coerce")
    pairs = pairs.replace([np.inf, -np.inf], np.nan).dropna()
    return (
        pairs.iloc[:, 0].to_numpy(dtype=np.float64),
        pairs.iloc[:, 1].to_numpy(dtype=np.float64),
    )


def _require_samples(metric: str, feature: str, n_samples: int) -> None:
    """Validate the minimum aligned sample count required by a metric."""
    required = 3 if metric == "mi" else 2
    if n_samples < required:
        raise ValueError(
            f"Metric '{metric}' for feature '{feature}' requires at least "
            f"{required} aligned complete cases; found {n_samples}."
        )


def _finite_score(metric: str, feature: str, score: float) -> float:
    """Return a JSON-safe score or explain why the metric is undefined."""
    if not np.isfinite(score):
        raise ValueError(
            f"Metric '{metric}' for feature '{feature}' is undefined for the "
            "aligned complete cases."
        )
    return float(score)


SUPPORTED_METRICS = ("pearson", "spearman", "mi", "dcor")
DCOR_MAX_ROWS = 5000
RANDOM_STATE = 0


def score_feature(
    metric: str,
    feature: str,
    x_values: np.ndarray,
    y_values: np.ndarray,
    task: str,
    mi_neighbors: int = 3,
    *,
    nominal_target: bool = False,
) -> float:
    """Association between one input and the target on aligned complete cases.

    A constant input (or constant target) has no association and scores 0.0.
    MI uses a fixed random state and dCor subsamples very large data, so the
    GUI and CLI report identical, repeatable numbers.

    For classification with K >= 3 classes, Pearson
    and Spearman return sum_k (n_k / n) * abs(corr(x, 1[y == k])). Spearman
    uses average ranks, including ties in the binary indicator. These are
    nonnegative one-vs-rest association summaries, not signed ordinal
    correlations. dCor uses Euclidean distances between one-hot class vectors
    (zero within a class, sqrt(2) between classes), including when subsampling.
    ``nominal_target=True`` preserves these definitions when a globally
    multiclass target has fewer classes in a feature's complete cases; weights
    are still computed from those complete cases. Without the flag, class
    count is inferred locally. All three are invariant to class renaming.
    Genuinely binary classification retains
    the existing signed Pearson/Spearman on sorted class codes and scalar dCor.
    MI continues to treat class codes as categorical labels.
    """
    task = canonicalize_task(task)
    _require_samples(metric, feature, len(x_values))
    if np.ptp(x_values) == 0 or np.ptp(y_values) == 0:
        return 0.0
    classes, counts = np.unique(y_values, return_counts=True)
    nominal = task == "classification" and (nominal_target or len(classes) >= 3)
    if nominal and metric in {"pearson", "spearman"}:
        correlate = pearsonr if metric == "pearson" else spearmanr
        score = sum(
            (count / len(y_values))
            * abs(correlate(x_values, (y_values == label).astype(float))[0])
            for label, count in zip(classes, counts)
        )
    elif metric == "pearson":
        score, _ = pearsonr(x_values, y_values)
    elif metric == "spearman":
        score, _ = spearmanr(x_values, y_values)
    elif metric == "mi":
        k = _safe_neighbors(len(x_values), mi_neighbors)
        mi = mutual_info_regression if task == "regression" else mutual_info_classif
        score = mi(
            x_values.reshape(-1, 1), y_values, n_neighbors=k, random_state=RANDOM_STATE
        )[0]
    elif metric == "dcor":
        if len(x_values) > DCOR_MAX_ROWS:
            idx = np.random.RandomState(RANDOM_STATE).choice(
                len(x_values), DCOR_MAX_ROWS, replace=False
            )
            x_values, y_values = x_values[idx], y_values[idx]
        # Imported here: dcor compiles numba code on import (about 8 s on a
        # fresh install), which would otherwise slow every app start.
        import dcor

        dcor_target = (
            (y_values[:, None] == classes[None, :]).astype(float)
            if nominal
            else y_values
        )
        score = dcor.distance_correlation(x_values, dcor_target)
    else:
        raise ValueError(f"Unsupported correlation metric: {metric!r}")
    return _finite_score(metric, feature, float(score))


def compute_correlations(
    df: pd.DataFrame,
    target: str,
    inputs: List[str],
    metrics: List[str],
    task: str,
    mi_neighbors: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Score every input against the target for each metric.

    Returns ``{metric: DataFrame(feature, score)}`` sorted by strength
    (absolute value for signed metrics). Shared by the GUI and the CLI.
    The full nonmissing target determines binary versus multiclass semantics;
    each feature's aligned complete cases determine class frequencies.
    """
    task = canonicalize_task(task)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")
    unknown = set(metrics) - set(SUPPORTED_METRICS)
    if unknown:
        raise ValueError(f"Unsupported correlation metrics: {sorted(unknown)}")

    y = _encode_target(df[target], task)
    nominal_target = task == "classification" and y.nunique() >= 3
    if nominal_target:
        logger.info(
            "Nominal multiclass association (>=3 classes in the full target): "
            "Pearson/Spearman = class-frequency-weighted mean absolute "
            "one-vs-rest correlation; dCor = Euclidean one-hot class-vector "
            "distance correlation. Class codes impose no ordinal order; MI "
            "remains categorical. Weights use each feature's complete cases, "
            "even if only two classes remain. Only genuinely binary targets "
            "retain signed Pearson/Spearman."
        )
    pairs = {feature: _complete_cases(df[feature], y) for feature in inputs}
    out: Dict[str, pd.DataFrame] = {}
    for metric in metrics:
        rows = [
            (
                feature,
                score_feature(
                    metric,
                    feature,
                    x,
                    yv,
                    task,
                    mi_neighbors,
                    nominal_target=nominal_target,
                ),
            )
            for feature, (x, yv) in pairs.items()
        ]
        table = pd.DataFrame(rows, columns=["feature", "score"])
        out[metric] = table.sort_values(
            by="score", key=lambda s: np.abs(s), ascending=False, kind="stable"
        ).reset_index(drop=True)
    return out


def run_correlation(
    df: pd.DataFrame,
    target: str,
    task: str,
    metrics: List[str] = ["pearson", "spearman", "mi", "dcor"],
    topk: int = None,
    mi_neighbors: int = 3,
) -> Dict[str, Dict[str, float]]:
    """CLI entry point: scores for every numeric input, per metric, strongest first.

    Raises:
        ValueError: unknown task/metric, missing target, or too few complete cases.
    """
    task = canonicalize_task(task)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")
    inputs = list(df.drop(columns=[target]).select_dtypes(include=[float, int]).columns)
    tables = compute_correlations(df, target, inputs, list(metrics), task, mi_neighbors)
    results: Dict[str, Dict[str, float]] = {}
    for metric, table in tables.items():
        if topk:
            table = table.head(topk)
        results[metric] = {
            str(f): float(v) for f, v in zip(table["feature"], table["score"])
        }
    return results
