"""Report interpretation: key casing, model-aware overfitting, and baselines."""

from __future__ import annotations

import numpy as np

from ascends.core.evaluation import baseline_predictions
from ascends.core.interpret import insight_level, interpret_run

GUI_TRAIN = {"R2": 0.979, "MAE": 0.87, "RMSE": 1.3}
GUI_TEST = {"R2": 0.883, "MAE": 2.16, "RMSE": 3.08}
GUI_BASELINE = {"R2": -0.01, "MAE": 6.5, "RMSE": 9.0}
GOOD_CV = {"metric": "R2", "mean": 0.875, "std": 0.026}


def test_gui_metric_names_produce_metric_insights() -> None:
    insights = interpret_run("r", GUI_TRAIN, GUI_TEST, 400, 100, target_values=[5.0, 50.0])
    text = " ".join(insights)
    assert "R²=0.883" in text
    assert "MAE is" in text


def test_random_forest_with_good_cv_is_not_flagged_as_overfitting() -> None:
    insights = interpret_run(
        "r", GUI_TRAIN, GUI_TEST, 400, 100, cv_summary=GOOD_CV, model_kind="rf"
    )
    assert not any("overfitting detected" in t.lower() for t in insights)
    assert any("expected for this model type" in t for t in insights)


def test_linear_model_with_large_gap_is_still_flagged() -> None:
    insights = interpret_run(
        "r", GUI_TRAIN, {"R2": 0.6}, 400, 100, cv_summary=GOOD_CV, model_kind="linear"
    )
    assert any("Overfitting detected" in t for t in insights)


def test_baseline_comparison_appears_for_regression_and_classification() -> None:
    reg = interpret_run("r", GUI_TRAIN, GUI_TEST, 400, 100, baseline_metrics=GUI_BASELINE)
    assert any("67% lower" in t for t in reg)

    clf = interpret_run(
        "c",
        {"Accuracy": 1.0, "F1": 1.0},
        {"Accuracy": 0.6, "F1": 0.5},
        120,
        30,
        class_counts={"ok": 100, "defect": 20},
        baseline_metrics={"Accuracy": 0.83},
    )
    assert any("no better than always predicting the most common class" in t for t in clf)
    assert any("imbalance" in t.lower() for t in clf)


def test_insight_levels() -> None:
    assert insight_level("Train/test performance is consistent (gap=0.01). No significant overfitting.") == "good"
    assert insight_level("MAE is 5% of the target range — low errors.") == "good"
    assert insight_level("Overfitting detected: train R²=0.99 vs test R²=0.5") == "warn"
    assert insight_level("R²=0.300: Low explanatory power.") == "warn"


def test_baseline_predictions() -> None:
    assert np.allclose(baseline_predictions([1.0, 2.0, 3.0], 2, "r"), [2.0, 2.0])
    assert list(baseline_predictions(["a", "b", "b"], 3, "c")) == ["b", "b", "b"]
