"""Compare every lineup model on the same split (Phase 2, P2-08)."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score

from ascends.core.evaluation import (
    DEFAULT_SEED,
    baseline_predictions,
    cross_validate_model,
)
from ascends.core.interpret import metric_verdict
from ascends.core.models import list_supported_models, make_model, model_info
from ascends.utils.validation import canonicalize_task

logger = logging.getLogger(__name__)


def _scores(task: str, y_true, y_pred) -> Dict[str, float]:
    if task == "regression":
        return {"r2": float(r2_score(y_true, y_pred)), "mae": float(mean_absolute_error(y_true, y_pred))}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: str,
    models: Optional[List[str]] = None,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Train each model on the same rows and score it on the same test rows.

    Returns ``{"task", "primary", "baseline", "rows": [...], "best"}``. Each
    row has the model key and label, test scores, CV mean/std of the primary
    metric on the training rows, fit seconds, a verdict, and ``error`` when the
    model could not be trained. Rows are sorted best first.
    """
    task = canonicalize_task(task)
    primary = "r2" if task == "regression" else "f1"
    models = models or list_supported_models(task)
    baseline = _scores(task, y_test, baseline_predictions(y_train, len(y_test), task))

    rows: List[Dict[str, Any]] = []
    for key in models:
        info = model_info(key)
        label = info.label_for(task) if info else key
        row: Dict[str, Any] = {"model": key, "label": label}
        try:
            start = time.perf_counter()
            cv, reason = cross_validate_model(make_model(task, key, random_state=seed), X_train, y_train, task, seed)
            est = make_model(task, key, random_state=seed).fit(X_train, y_train)
            row.update(_scores(task, y_test, est.predict(X_test)))
            row["seconds"] = time.perf_counter() - start
            if cv:
                row["cv_mean"] = float(cv[f"{primary}_mean"])
                row["cv_std"] = float(cv[f"{primary}_std"])
            row["verdict"] = metric_verdict(primary, row[primary])
        except Exception as exc:
            logger.warning("Model %s failed during comparison: %s", key, exc)
            row["error"] = str(exc)
        rows.append(row)

    rows.sort(key=lambda r: (r.get("error") is not None, -r.get(primary, -np.inf)))
    best = next((r for r in rows if "error" not in r), None)
    return {"task": task, "primary": primary, "baseline": baseline, "rows": rows, "best": best}


def comparison_advice(result: Dict[str, Any]) -> str:
    """One plain-language sentence about the comparison."""
    ok = [r for r in result["rows"] if "error" not in r]
    if not ok:
        return "No model could be trained on this data."
    primary = result["primary"].upper() if result["primary"] == "r2" else result["primary"].capitalize()
    best = ok[0]
    if len(ok) == 1:
        return f"Only {best['label']} could be trained."
    runner = ok[1]
    gap = best[result["primary"]] - runner[result["primary"]]
    noise = max(best.get("cv_std", 0.0), runner.get("cv_std", 0.0))
    if gap <= noise:
        return (
            f"{best['label']} and {runner['label']} are within cross-validation noise "
            f"(test {primary} {best[result['primary']]:.3f} vs {runner[result['primary']]:.3f}). "
            "Prefer the simpler or faster one, or the one whose behaviour you can explain."
        )
    return f"{best['label']} is clearly best on this split (test {primary} {best[result['primary']]:.3f})."
