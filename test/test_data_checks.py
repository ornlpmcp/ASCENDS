"""Pre-training data checks and prediction column comparison."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from ascends.core.data import (
    compare_prediction_columns,
    diagnose_dataset,
    prediction_column_notices,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _levels(checks: list[dict[str, str]]) -> list[str]:
    return [c["level"] for c in checks]


def test_clean_dataset_reports_ok() -> None:
    df = pd.read_csv(EXAMPLES / "fatigue.csv")
    checks = diagnose_dataset(df, "Fatigue", [c for c in df.columns if c != "Fatigue"], "r")
    assert checks[0]["level"] == "ok"
    assert "warning" not in _levels(checks)


def test_problems_are_described() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "sample_id": range(12),
            "temp": np.r_[rng.normal(800, 10, 11), 80000.0],
            "const": 1.0,
            "time": [1.0, None] + [2.0] * 10,
            "label": ["ok"] * 11 + ["defect"],
        }
    )
    checks = diagnose_dataset(df, "label", ["sample_id", "temp", "const", "time"], "c")
    text = " ".join(c["message"] for c in checks)
    assert "Missing values in time (1)" in text
    assert "ID or index" in text
    assert "Same value in every row" in text
    assert "Extreme values" in text and "temp (1)" in text
    assert "Class imbalance" in text
    assert "rows for" in text  # too few rows per input


def test_regression_target_with_few_values_hints_classification() -> None:
    df = pd.DataFrame({"x": range(30), "y": [0, 1] * 15})
    checks = diagnose_dataset(df, "y", ["x"], "r")
    assert any("use classification" in c["message"] for c in checks)


def test_prediction_columns_report_case_matches_and_ignored_columns() -> None:
    comparison = compare_prediction_columns(["Temp", "time", "notes", "y"], ["temp", "time"], "y")
    assert comparison == {"missing": [], "case_matched": [("temp", "Temp")], "ignored": ["notes"]}
    notices = prediction_column_notices(comparison)
    assert any("Temp → temp" in n for n in notices)
    assert any("notes" in n for n in notices)
    assert compare_prediction_columns(["a"], ["a", "b"])["missing"] == ["b"]


def test_iris_test_rows_are_not_in_training_sample() -> None:
    train = {tuple(r[:4]) for r in list(csv.reader(open(EXAMPLES / "iris.csv")))[1:]}
    test = [tuple(r) for r in list(csv.reader(open(EXAMPLES / "iris_test.csv")))[1:]]
    # Iris has a few genuinely repeated measurements; at most those may coincide.
    assert sum(t in train for t in test) <= 2
