"""Purpose: score candidate conditions and generate bounded experimental inputs.
Created: pre-existing; original authorship/date unknown. Updated: 2026-12-21.
Authoring agent/model: Codex update; exact runtime model identifier unavailable.
Rationale: keep integer candidate generation inside user-specified feasible bounds.
Inputs: fitted estimators, input ranges, candidate frames, goal and sampling mode.
Outputs: prediction/spread/ranking frames and bounded generated candidates.

Everything here works on a fitted estimator plus a frame of candidate rows
already aligned to the model's inputs:

- ``prediction_spread``: how unsure the model is about each row, for models
  that can say so (Gaussian process, random forest, neural-network ensemble).
- ``input_ranges`` / ``out_of_range``: flag rows outside what the model saw.
- ``class_probabilities``: per-class probabilities for classifiers.
- ``rank_candidates``: order rows by predicted value (exploit), by spread
  (explore), and by a balance of the two.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

# Balance score = prediction + KAPPA × spread (or − for "lower is better").
# 1.0 is a common, middle-of-the-road choice for upper-confidence-bound ranking.
KAPPA = 1.0

SPREAD_METHODS = {
    "gp": "Gaussian process standard deviation",
    "trees": "spread across the forest's trees",
    "ensemble": "spread across the ensemble's networks",
}

NO_SPREAD_NOTE = (
    "This model gives one number per row and cannot say how sure it is. "
    "Gaussian process, random forest, and the neural-network ensemble (Advanced) "
    "report uncertainty."
)


def _split_pipeline(est: Any) -> tuple[Any, Any]:
    """Return (preprocessing or None, final estimator)."""
    if isinstance(est, Pipeline):
        return (est[:-1] if len(est.steps) > 1 else None), est.steps[-1][1]
    return None, est


def prediction_spread(est: Any, X: pd.DataFrame) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Standard deviation of the prediction for each row, and how it was obtained.

    Returns ``(None, None)`` when the model cannot report uncertainty.
    Classification models are not covered: use ``class_probabilities``.
    """
    if isinstance(est, TransformedTargetRegressor):
        return None, None
    pre, final = _split_pipeline(est)
    Xt = pre.transform(X) if pre is not None else X

    if hasattr(final, "predict_std"):
        return np.asarray(final.predict_std(Xt), dtype=float), "ensemble"

    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

    if isinstance(final, GaussianProcessRegressor):
        _, std = final.predict(Xt, return_std=True)
        return np.asarray(std, dtype=float), "gp"
    if isinstance(final, (RandomForestRegressor, ExtraTreesRegressor)):
        values = np.asarray(Xt.values if hasattr(Xt, "values") else Xt)
        per_tree = np.stack([tree.predict(values) for tree in final.estimators_])
        return per_tree.std(axis=0), "trees"
    return None, None


def input_ranges(X: pd.DataFrame) -> dict[str, list[float]]:
    """Min and max of every numeric input, for the saved manifest."""
    ranges: dict[str, list[float]] = {}
    for column in X.columns:
        values = pd.to_numeric(X[column], errors="coerce").dropna()
        if len(values):
            ranges[str(column)] = [float(values.min()), float(values.max())]
    return ranges


def integer_inputs(X: pd.DataFrame) -> list[str]:
    """Numeric inputs whose training values are all whole numbers (e.g. temperatures in °C)."""
    out = []
    for column in X.columns:
        values = pd.to_numeric(X[column], errors="coerce").dropna()
        if len(values) and np.all(np.isclose(values, np.round(values))):
            out.append(str(column))
    return out


MAX_GENERATED = 5000


def generate_candidates(
    ranges: dict[str, tuple[float, float]],
    n: int = 200,
    method: str = "lhs",
    seed: int = 0,
    integer: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Candidate rows inside the given input ranges.

    - ``lhs`` (Latin hypercube): ``n`` rows spread evenly over every input,
      a good default when there are many inputs.
    - ``grid``: every combination of evenly spaced levels; the number of
      levels per input is chosen so the grid has at most ``n`` rows.
    Inputs whose low equals high are held fixed. Whole-number inputs are rounded.
    """
    n = int(max(1, min(n, MAX_GENERATED)))
    integer_columns = set(integer or [])
    feasible_ranges = {}
    for column, (low, high) in ranges.items():
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError(f"{column}: ranges must be finite with low <= high.")
        if column in integer_columns:
            low, high = float(np.ceil(low)), float(np.floor(high))
            if low > high:
                raise ValueError(f"{column}: no integer values exist within the chosen range.")
        feasible_ranges[column] = (low, high)
    ranges = feasible_ranges
    columns = list(ranges)
    varying = [c for c in columns if ranges[c][1] > ranges[c][0]]
    data: dict[str, np.ndarray] = {}

    if method == "grid" and varying:
        levels = max(2, int(np.floor(n ** (1.0 / len(varying)))))
        if levels ** len(varying) > MAX_GENERATED:
            raise ValueError(
                f"A grid over {len(varying)} varying inputs is too large. "
                "Fix some inputs (set low = high) or use Latin hypercube."
            )
        axes = [np.linspace(ranges[c][0], ranges[c][1], levels) for c in varying]
        mesh = np.meshgrid(*axes, indexing="ij")
        for column, values in zip(varying, mesh):
            data[column] = values.ravel()
        size = len(next(iter(data.values())))
    else:
        size = n
        if varying:
            from scipy.stats import qmc

            unit = qmc.LatinHypercube(d=len(varying), seed=seed).random(n)
            lows = np.array([ranges[c][0] for c in varying])
            highs = np.array([ranges[c][1] for c in varying])
            scaled = qmc.scale(unit, lows, highs)
            for i, column in enumerate(varying):
                data[column] = scaled[:, i]

    for column in columns:
        if column not in data:
            data[column] = np.full(size, ranges[column][0], dtype=float)
    frame = pd.DataFrame({c: data[c] for c in columns})
    for column in integer or []:
        if column in frame.columns:
            frame[column] = np.round(frame[column]).astype(int)
    return frame.drop_duplicates().reset_index(drop=True)


def out_of_range(X: pd.DataFrame, ranges: dict[str, list[float]]) -> list[list[str]]:
    """For each row, the inputs that fall outside the training range."""
    flags: list[list[str]] = [[] for _ in range(len(X))]
    for column, (low, high) in ranges.items():
        if column not in X.columns:
            continue
        values = pd.to_numeric(X[column], errors="coerce").to_numpy()
        span = high - low
        tol = 1e-9 * (abs(span) or 1.0)
        outside = (values < low - tol) | (values > high + tol)
        for i in np.flatnonzero(outside):
            flags[i].append(str(column))
    return flags


def out_of_range_text(columns: list[str], X_row: pd.Series, ranges: dict[str, list[float]]) -> str:
    """Short explanation for one flagged row."""
    parts = []
    for column in columns:
        low, high = ranges[column]
        parts.append(f"{column} = {X_row[column]:.4g} (trained on {low:.4g} to {high:.4g})")
    return "; ".join(parts)


def class_probabilities(est: Any, X: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Columns ``P(<class>)`` for classifiers with ``predict_proba``, else None."""
    if not hasattr(est, "predict_proba"):
        return None
    try:
        proba = est.predict_proba(X)
    except Exception:
        return None
    classes = getattr(est, "classes_", None)
    if classes is None:
        classes = list(range(proba.shape[1]))
    return pd.DataFrame(
        proba, columns=[f"P({c})" for c in classes], index=X.index
    )


def rank_candidates(
    preds: np.ndarray,
    spread: Optional[np.ndarray],
    goal: str = "max",
    kappa: float = KAPPA,
) -> dict[str, np.ndarray]:
    """Rank rows (1 = test first) three ways.

    - ``exploit``: best predicted value first. Safe bet, learns little.
    - ``explore``: largest spread first. Teaches the model the most.
    - ``balance``: prediction ± kappa × spread, the usual compromise
      (upper confidence bound for "higher is better").
    Without spread, only ``exploit`` is returned.
    """
    preds = np.asarray(preds, dtype=float)
    sign = -1.0 if goal == "min" else 1.0

    def ranks(score: np.ndarray) -> np.ndarray:
        order = np.argsort(-score, kind="stable")
        out = np.empty(len(score), dtype=int)
        out[order] = np.arange(1, len(score) + 1)
        return out

    result = {"exploit": ranks(sign * preds)}
    if spread is not None:
        spread = np.asarray(spread, dtype=float)
        result["explore"] = ranks(spread)
        result["balance"] = ranks(sign * preds + kappa * spread)
    return result


RANKING_GUIDE = {
    "exploit": "Best predicted value first. A safe bet, but you mostly confirm what the model already believes.",
    "explore": "Most uncertain first. These rows teach the model the most, though they may not perform well.",
    "balance": "Prediction plus one standard deviation of uncertainty. A common compromise between the two.",
}


def plan_table(
    candidates: pd.DataFrame,
    X: pd.DataFrame,
    est: Any,
    target: Optional[str],
    task: str,
    ranges: Optional[dict[str, list[float]]] = None,
    goal: str = "max",
) -> dict[str, Any]:
    """Predictions plus everything Plan next shows, as one result.

    ``candidates`` are the rows to report (original columns); ``X`` is the
    same rows aligned to the model inputs.
    """
    pred_col = f"{target}_pred" if target else "prediction"
    out = candidates.copy()
    preds = est.predict(X)
    out[pred_col] = preds
    info: dict[str, Any] = {"pred_col": pred_col, "spread_method": None, "rank_cols": []}

    if task == "c":
        proba = class_probabilities(est, X)
        if proba is not None:
            for column in proba.columns:
                out[column] = proba[column].to_numpy()
            out["confidence"] = proba.max(axis=1).to_numpy()
            info["proba_cols"] = list(proba.columns)
    else:
        spread, method = prediction_spread(est, X)
        if spread is not None:
            out[f"{pred_col}_std"] = spread
            info["spread_method"] = SPREAD_METHODS[method]
        ranks = rank_candidates(preds, spread, goal=goal)
        for kind, values in ranks.items():
            out[f"rank_{kind}"] = values
            info["rank_cols"].append(f"rank_{kind}")

    if ranges:
        flags = out_of_range(X, ranges)
        out["outside_training_range"] = [", ".join(f) for f in flags]
        info["n_outside"] = sum(1 for f in flags if f)
    info["frame"] = out
    return info
