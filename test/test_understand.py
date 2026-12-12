"""One verdict scale, metric explanations, and SHAP direction (Phase 2A)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ascends.core.explain import (
    feature_directions,
    importance_table_rows,
    save_default_shap_plot,
)
from ascends.core.interpret import explain_metrics, interpret_run, overall_verdict
from ascends.core.models import make_model
from ascends.gui_interpretation import interpret_regression_metrics

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_train_page_report_and_cli_share_one_verdict() -> None:
    for r2, label in [(-0.2, "Worse than baseline"), (0.45, "Weak"), (0.6, "Moderate"),
                      (0.8, "Good"), (0.95, "Very good"), (0.995, "Suspiciously perfect")]:
        assert overall_verdict("r", {"R2": r2})["label"] == label
        assert interpret_regression_metrics({"R2": r2})["overall"]["label"] == label
        insight = interpret_run("r", {"R2": 1.0}, {"R2": r2}, 400, 100)[0]
        assert label in insight


def test_metric_explanations_compare_with_baseline() -> None:
    items = {m["key"]: m for m in explain_metrics(
        {"R2": 0.88, "MAE": 2.0}, {"R2": -0.01, "MAE": 8.0}, "medv")}
    assert items["mae"]["unit"] == "same unit as medv"
    assert items["mae"]["comparison"].startswith("75% lower")
    assert items["r2"]["verdict"]["label"] == "Good"
    assert items["mae"]["verdict"] is None


def test_feature_directions_follow_the_data() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"up": rng.uniform(0, 1, 300), "down": rng.uniform(0, 1, 300),
                      "noise": rng.uniform(0, 1, 300)})
    y = 5 * X["up"] - 3 * X["down"] + rng.normal(0, 0.01, 300)
    model = make_model("r", "linear").fit(X, y)
    directions = feature_directions(model, X, "r", "y")
    assert directions["up"]["direction"] == "up"
    assert directions["down"]["direction"] == "down"
    assert directions["noise"]["direction"] == "flat"
    assert "Higher up pushes the prediction up" in directions["up"]["text"]


def test_multiclass_shap_plot_uses_every_class(tmp_path) -> None:
    df = pd.read_csv(EXAMPLES / "iris.csv")
    X, y = df.drop(columns=["Name"]), df["Name"]
    model = make_model("c", "rf").fit(X, y)
    out = save_default_shap_plot(model, X, tmp_path / "shap.png", max_samples=60)
    assert out.exists() and out.stat().st_size > 0


def test_importance_rows_accept_old_csvs() -> None:
    old = pd.DataFrame({"feature": ["a", "b"], "importance": [0.5, 0.1]})
    rows = importance_table_rows(old)
    assert rows[0] == {"feature": "a", "importance": 0.5, "direction": "", "direction_text": ""}


def test_learning_curve_reports_sizes_and_advice() -> None:
    from ascends.core.evaluation import learning_curve_summary

    df = pd.read_csv(EXAMPLES / "BostonHousing.csv")
    X, y = df.drop(columns=["medv"]), df["medv"]
    curve = learning_curve_summary(make_model("r", "rf"), X, y, "r", 42, flexible=True)
    assert len(curve["sizes"]) == 5 and curve["sizes"] == sorted(curve["sizes"])
    assert curve["metric"] == "R2"
    assert "simpler model" not in curve["advice"]


def test_scatter_png_for_regression_and_classification() -> None:
    from ascends.gui_plotting import feature_target_png

    boston = pd.read_csv(EXAMPLES / "BostonHousing.csv")
    assert feature_target_png(boston, "lstat", "medv", "r")[:4] == b"\x89PNG"
    iris = pd.read_csv(EXAMPLES / "iris.csv")
    assert feature_target_png(iris, iris.columns[0], "Name", "c")[:4] == b"\x89PNG"


def test_model_comparison_ranks_models_on_one_split() -> None:
    from sklearn.model_selection import train_test_split

    from ascends.core.compare import compare_models, comparison_advice

    df = pd.read_csv(EXAMPLES / "iris.csv")
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Name"])
    result = compare_models(
        train.drop(columns=["Name"]), train["Name"], test.drop(columns=["Name"]), test["Name"], "c"
    )
    assert [r["model"] for r in result["rows"]] != []
    assert {r["model"] for r in result["rows"]} == {"rf", "linear", "hgb", "knn"}
    f1s = [r["f1"] for r in result["rows"]]
    assert f1s == sorted(f1s, reverse=True)
    assert result["baseline"]["f1"] < f1s[-1]
    assert comparison_advice(result)


def test_cli_compare_prints_a_table() -> None:
    from typer.testing import CliRunner

    from ascends.cli import app

    out = CliRunner().invoke(
        app, ["compare", "--csv", str(EXAMPLES / "BostonHousing.csv"), "--target", "medv",
              "--models", "rf,ridge"],
    )
    assert out.exit_code == 0, out.output
    assert "Random forest" in out.output and "Ridge" in out.output and "Baseline" in out.output
