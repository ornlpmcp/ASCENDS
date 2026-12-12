"""Rule-based model interpretation for ASCENDS reports.

Produces human-readable insight strings from metrics and run metadata.
Designed to be replaced or augmented by an LLM layer later if needed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ascends.utils.validation import canonicalize_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def _interpret_r2(r2: float) -> str:
    if r2 < 0:
        return "R² is negative — the model performs worse than simply predicting the mean. Review your features and data quality."
    if r2 < 0.5:
        return f"R²={r2:.3f}: Low explanatory power. Important features may be missing or the relationship may be non-linear."
    if r2 < 0.7:
        return f"R²={r2:.3f}: Moderate fit. Acceptable for noisy real-world data, but there is room to improve."
    if r2 < 0.9:
        return f"R²={r2:.3f}: Good fit."
    if r2 < 0.99:
        return f"R²={r2:.3f}: Very good fit."
    return f"R²={r2:.3f}: Near-perfect fit. Verify there is no data leakage (e.g. a feature that encodes the target)."


def _interpret_mae_relative(mae: float, target_range: float) -> Optional[str]:
    if target_range <= 0:
        return None
    ratio = mae / target_range
    if ratio > 0.2:
        return f"MAE is {ratio:.0%} of the target range — relatively large errors."
    if ratio > 0.1:
        return f"MAE is {ratio:.0%} of the target range — moderate errors."
    return f"MAE is {ratio:.0%} of the target range — low errors."


# Models that fit their training rows almost exactly by design. A large
# train/test gap is expected for them; judge them by CV and test scores.
FLEXIBLE_MODELS = {"rf", "hgb", "gp", "knn", "xgb", "random_forest", "xgboost"}


def _flexible_fit_note(metric: str, train: float, test: float, cv_mean: float, cv_std: float, fmt: str) -> str:
    return (
        f"Train {metric}={train:{fmt}} is higher than test {metric}={test:{fmt}}. That is expected for this "
        f"model type, which fits its training rows almost exactly. What counts is that cross-validation "
        f"({metric}={cv_mean:{fmt}} ± {cv_std:{fmt}}) and the test score agree."
    )


def _interpret_overfit_regression(
    r2_train: float,
    r2_test: float,
    cv: Optional[Dict[str, Any]] = None,
    flexible: bool = False,
) -> str:
    gap = r2_train - r2_test
    if flexible and cv:
        cv_mean, cv_std = float(cv["mean"]), float(cv["std"])
        if r2_test >= cv_mean - max(0.1, 2 * cv_std):
            return _flexible_fit_note("R²", r2_train, r2_test, cv_mean, cv_std, ".3f")
    if gap > 0.15:
        return f"Overfitting detected: train R²={r2_train:.3f} vs test R²={r2_test:.3f} (gap={gap:.3f}). Consider more training data, regularization, or a simpler model."
    if gap > 0.05:
        return f"Mild overfitting: train R²={r2_train:.3f} vs test R²={r2_test:.3f} (gap={gap:.3f}). Within acceptable range."
    return f"Train/test performance is consistent (gap={gap:.3f}). No significant overfitting."


def _interpret_baseline_regression(mae: float, baseline_mae: float) -> Optional[str]:
    if baseline_mae <= 0:
        return None
    if mae >= baseline_mae:
        return (
            f"The model is no better than always predicting the training mean "
            f"(test MAE={mae:.4g} vs {baseline_mae:.4g}). It has not learned a useful relationship yet."
        )
    gain = 1 - mae / baseline_mae
    return (
        f"Compared with always predicting the training mean (MAE={baseline_mae:.4g}), "
        f"the model's test MAE={mae:.4g} is {gain:.0%} lower."
    )


def interpret_regression(
    train_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    n_train: int,
    n_test: int,
    target_values: Optional[List[float]] = None,
    cv: Optional[Dict[str, Any]] = None,
    flexible: bool = False,
    baseline_metrics: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Return a list of interpretation strings for a regression run."""
    insights: List[str] = []

    r2_test = test_metrics.get("r2")
    r2_train = train_metrics.get("r2")
    mae_test = test_metrics.get("mae")

    if r2_test is not None:
        insights.append(_interpret_r2(r2_test))

    if mae_test is not None and baseline_metrics and baseline_metrics.get("mae") is not None:
        msg = _interpret_baseline_regression(mae_test, float(baseline_metrics["mae"]))
        if msg:
            insights.append(msg)

    if r2_train is not None and r2_test is not None:
        insights.append(_interpret_overfit_regression(r2_train, r2_test, cv, flexible))

    if mae_test is not None and target_values is not None:
        t_range = max(target_values) - min(target_values)
        msg = _interpret_mae_relative(mae_test, t_range)
        if msg:
            insights.append(msg)

    insights.extend(_interpret_sample_size(n_train))

    return insights


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _interpret_accuracy(acc: float) -> str:
    if acc < 0.6:
        return f"Accuracy={acc:.1%}: Low. Check class balance and whether the right features are selected."
    if acc < 0.8:
        return f"Accuracy={acc:.1%}: Moderate."
    if acc < 0.9:
        return f"Accuracy={acc:.1%}: Good."
    return f"Accuracy={acc:.1%}: Very good."


def _interpret_f1(f1: float) -> str:
    if f1 < 0.6:
        return f"F1 (weighted)={f1:.3f}: Poor balance between precision and recall."
    if f1 < 0.8:
        return f"F1 (weighted)={f1:.3f}: Moderate."
    return f"F1 (weighted)={f1:.3f}: Good."


def _interpret_roc_auc(auc: float) -> str:
    if auc < 0.7:
        return f"ROC-AUC={auc:.3f}: Poor class discrimination."
    if auc < 0.9:
        return f"ROC-AUC={auc:.3f}: Good discrimination between classes."
    return f"ROC-AUC={auc:.3f}: Excellent discrimination."


def _interpret_overfit_classification(
    acc_train: float,
    acc_test: float,
    cv: Optional[Dict[str, Any]] = None,
    flexible: bool = False,
) -> str:
    gap = acc_train - acc_test
    if flexible and cv:
        cv_mean, cv_std = float(cv["mean"]), float(cv["std"])
        if acc_test >= cv_mean - max(0.1, 2 * cv_std):
            return _flexible_fit_note("accuracy", acc_train, acc_test, cv_mean, cv_std, ".1%")
    if gap > 0.15:
        return f"Overfitting detected: train accuracy={acc_train:.1%} vs test accuracy={acc_test:.1%} (gap={gap:.1%}). Consider more data or a simpler model."
    if gap > 0.05:
        return f"Mild overfitting: train accuracy={acc_train:.1%} vs test accuracy={acc_test:.1%} (gap={gap:.1%}). Within acceptable range."
    return f"Train/test accuracy is consistent (gap={gap:.1%}). No significant overfitting."


def _interpret_baseline_classification(acc: float, baseline_acc: float) -> str:
    if acc <= baseline_acc:
        return (
            f"The model is no better than always predicting the most common class "
            f"(test accuracy={acc:.1%} vs {baseline_acc:.1%}). Accuracy alone is misleading here."
        )
    return (
        f"Always predicting the most common class would give accuracy={baseline_acc:.1%}; "
        f"the model reaches {acc:.1%}."
    )


def interpret_classification(
    train_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    n_train: int,
    n_test: int,
    class_counts: Optional[Dict[str, int]] = None,
    cv: Optional[Dict[str, Any]] = None,
    flexible: bool = False,
    baseline_metrics: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Return a list of interpretation strings for a classification run."""
    insights: List[str] = []

    acc_test = test_metrics.get("accuracy")
    acc_train = train_metrics.get("accuracy")
    f1_test = test_metrics.get("f1")
    auc = test_metrics.get("roc_auc")

    if acc_test is not None:
        insights.append(_interpret_accuracy(acc_test))

    if f1_test is not None:
        insights.append(_interpret_f1(f1_test))

    if auc is not None:
        insights.append(_interpret_roc_auc(auc))

    if acc_test is not None and baseline_metrics and baseline_metrics.get("accuracy") is not None:
        insights.append(
            _interpret_baseline_classification(acc_test, float(baseline_metrics["accuracy"]))
        )

    if acc_train is not None and acc_test is not None:
        insights.append(_interpret_overfit_classification(acc_train, acc_test, cv, flexible))

    if class_counts:
        total = sum(class_counts.values())
        min_ratio = min(class_counts.values()) / total if total > 0 else 1.0
        if min_ratio < 0.2:
            insights.append(
                f"Class imbalance detected: the minority class represents only {min_ratio:.0%} of the data. "
                "F1 is a more reliable metric than accuracy in this case."
            )

    insights.extend(_interpret_sample_size(n_train))

    return insights


# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------

def _interpret_sample_size(n_train: int) -> List[str]:
    if n_train < 100:
        return [f"Very small training set ({n_train} samples). Results may not generalize well."]
    if n_train < 500:
        return [f"Small training set ({n_train} samples). Interpret results cautiously."]
    return []


def interpret_feature_importance(importance_df: Any) -> Optional[str]:
    """Warn if a single feature dominates importance."""
    try:
        column = "score" if "score" in importance_df.columns else "importance"
        values = importance_df[column].abs()
        total = values.sum()
        if total <= 0:
            return None
        top_ratio = values.max() / total
        importance_df = importance_df.iloc[[int(values.values.argmax())]]
        top_name = importance_df["feature"].iloc[0]
        if top_ratio > 0.8:
            return (
                f'The model relies heavily on "{top_name}" ({top_ratio:.0%} of total importance). '
                "Verify this is expected and not a data leakage issue."
            )
    except Exception as exc:
        logger.warning("Feature-importance check was skipped: %s", exc)
    return None


_GOOD_PHRASES = (
    "no significant overfitting",
    "low errors",
    "% lower",
    "agree.",
    "the model reaches",
    "very good",
    "excellent",
    "good fit",
    "good discrimination",
    ": good",
)
_WARN_PHRASES = (
    "overfitting detected",
    "mild overfitting",
    "imbalance",
    "leakage",
    "worse",
    "low explanatory",
    "relatively large errors",
    ": low",
    "poor",
    "small training set",
    "relies heavily",
    "no better",
)


def insight_level(text: str) -> str:
    """Classify an insight as 'good', 'warn', or '' (neutral) for display."""
    low = text.lower()
    if any(phrase in low for phrase in _GOOD_PHRASES):
        return "good"
    if any(phrase in low for phrase in _WARN_PHRASES):
        return "warn"
    return ""


def _lower_keys(metrics: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """GUI stores metric names as R2/MAE/Accuracy, the CLI as r2/mae/accuracy."""
    return {str(k).lower(): v for k, v in (metrics or {}).items()}


def interpret_run(
    task: str,
    train_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    n_train: int,
    n_test: int,
    target_values: Optional[List[float]] = None,
    class_counts: Optional[Dict[str, int]] = None,
    importance_df: Any = None,
    cv_summary: Optional[Dict[str, Any]] = None,
    model_kind: Optional[str] = None,
    baseline_metrics: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Top-level entry point — returns all insights for a run.

    Metric names are matched case-insensitively so GUI and CLI runs get the
    same insights. ``cv_summary`` is the headline CV result (metric/mean/std).
    """
    try:
        task = canonicalize_task(task)
    except ValueError:
        task = ""
    train = _lower_keys(train_metrics)
    test = _lower_keys(test_metrics)
    baseline = _lower_keys(baseline_metrics)
    flexible = (model_kind or "").lower() in FLEXIBLE_MODELS
    if task == "regression":
        insights = interpret_regression(
            train, test, n_train, n_test, target_values,
            cv=cv_summary, flexible=flexible, baseline_metrics=baseline,
        )
    elif task == "classification":
        insights = interpret_classification(
            train, test, n_train, n_test, class_counts,
            cv=cv_summary, flexible=flexible, baseline_metrics=baseline,
        )
    else:
        insights = []

    if importance_df is not None:
        msg = interpret_feature_importance(importance_df)
        if msg:
            insights.append(msg)

    return insights
