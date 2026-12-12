"""Helpers for user-facing interpretation of GUI data and model results."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ascends.core.interpret import metric_verdict, overall_verdict

SMALL_DATASET_WARNING_ROWS = 100
SMALL_DATASET_WARNING = "This dataset has fewer than 100 rows. Treat model metrics as preliminary."
DOMAIN_VALIDATION_NOTE = "Domain validation required."
PLOT_GUIDANCE = {
    "regression": "Points closer to the diagonal indicate more accurate predictions.",
    "classification": "Most counts should appear on the diagonal; off-diagonal counts are mistakes.",
    "shap_default": "Features near the top usually have stronger influence on predictions.",
    "shap_ascends": "Longer bars indicate larger average feature influence.",
}
METRIC_HELP = {
    "R2": "R2 estimates the share of target variance explained by the model; higher is usually better.",
    "MAE": "MAE is the average absolute prediction error; lower is better.",
    "RMSE": "RMSE penalizes large prediction errors more strongly; lower is better.",
    "Accuracy": "Accuracy is the fraction of correct predictions.",
    "Precision": "Precision measures how often predicted positives are correct.",
    "Recall": "Recall measures how many actual positives are found.",
    "F1": "F1 balances precision and recall for classification.",
    "ROC_AUC": "ROC-AUC summarizes binary ranking ability when probabilities are available.",
    "SHAP": "SHAP is a feature contribution estimate for individual model predictions.",
}


_TONE_TO_BADGE = {"good": "strong", "caution": "caution", "poor": "weak"}


def _badge(verdict: dict[str, str] | None, note: str = "") -> dict[str, str]:
    """Adapt a core verdict to the Train page badge format."""
    if not verdict:
        return {"label": "N/A", "note": note, "tone": ""}
    return {
        "label": verdict["label"],
        "note": verdict.get("note", note),
        "tone": _TONE_TO_BADGE.get(verdict["tone"], ""),
    }


def _interpret(task: str, metrics: dict[str, float]) -> dict[str, Any]:
    overall = _badge(overall_verdict(task, metrics), DOMAIN_VALIDATION_NOTE)
    per_metric = {name: _badge(metric_verdict(name, value)) for name, value in metrics.items()}
    return {"overall": overall, "metrics": per_metric}


def interpret_regression_metrics(metrics: dict[str, float]) -> dict[str, Any]:
    """Train page badges, using the same verdict scale as the report and CLI."""
    return _interpret("r", metrics)


def interpret_classification_metrics(metrics: dict[str, float]) -> dict[str, Any]:
    """Train page badges, using the same verdict scale as the report and CLI."""
    return _interpret("c", metrics)


def format_cv_summary(summary: dict[str, float | str]) -> str:
    metric = str(summary["metric"])
    mean = float(summary["mean"])
    std = float(summary["std"])
    folds = int(summary.get("n_splits") or 0)
    prefix = f"{folds}-fold CV" if folds else "CV"
    return f"{prefix} {metric} (training rows): {mean:.4f} ± {std:.4f}"


def get_plot_guidance(kind: str) -> str:
    return PLOT_GUIDANCE.get(kind, "")


def get_metric_help(metric: str) -> str:
    return METRIC_HELP.get(metric, "")


def summarize_dataframe(df: pd.DataFrame, *, top_n: int = 3) -> dict[str, Any]:
    """Return compact CSV summary data for GUI display."""
    total_rows = int(len(df))
    total_columns = int(len(df.columns))
    numeric_columns = int(len(df.select_dtypes(include="number").columns))
    categorical_columns = total_columns - numeric_columns
    missing_counts = df.isna().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    top_missing_columns = [
        {
            "column": str(column),
            "missing": int(count),
            "percent": round((int(count) / total_rows * 100) if total_rows else 0.0, 1),
        }
        for column, count in missing_counts.head(top_n).items()
    ]
    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_columns": int(len(missing_counts)),
        "top_missing_columns": top_missing_columns,
    }


def small_dataset_warning(row_count: int) -> str | None:
    if row_count < SMALL_DATASET_WARNING_ROWS:
        return SMALL_DATASET_WARNING
    return None
