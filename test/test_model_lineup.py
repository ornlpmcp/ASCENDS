"""Tests for the curated learner model lineup and legacy compatibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_val_score

from ascends.core.models import (
    is_legacy_model,
    is_model_available,
    lineup_for_display,
    list_supported_models,
    make_model,
)


def _regression_frame(n: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = 300.0 + 200.0 * X["a"] - 50.0 * X["b"] ** 2 + rng.normal(scale=5.0, size=n)
    return X, y


def test_lineup_is_task_specific() -> None:
    assert list_supported_models("r") == ["rf", "linear", "ridge", "hgb", "gp", "knn"]
    assert list_supported_models("c") == ["rf", "linear", "hgb", "knn"]
    assert not is_model_available("c", "gp")
    assert not is_model_available("c", "svr")
    assert not is_model_available("r", "xgb")


def test_every_lineup_model_has_guidance() -> None:
    rows = lineup_for_display()
    assert {row["key"] for row in rows} == {"rf", "linear", "ridge", "hgb", "gp", "knn", "nn"}
    assert all(row["when_to_use"] for row in rows)
    assert [row["key"] for row in rows if row["advanced"]] == ["nn"]


@pytest.mark.parametrize("kind", ["rf", "linear", "ridge", "hgb", "gp", "knn"])
def test_lineup_regressors_fit_and_predict(kind: str) -> None:
    X, y = _regression_frame()
    model = make_model("r", kind, random_state=0).fit(X, y)
    assert model.predict(X).shape == (len(X),)


@pytest.mark.parametrize("kind", ["rf", "linear", "hgb", "knn"])
def test_lineup_classifiers_accept_text_labels(kind: str) -> None:
    X, y = _regression_frame()
    labels = np.where(X["a"] > 0, "high", "low")
    model = make_model("c", kind, random_state=0).fit(X, labels)
    assert set(model.predict(X)) <= {"high", "low"}
    assert hasattr(model, "predict_proba")


def test_legacy_models_still_construct() -> None:
    assert is_legacy_model("r", "svr")
    assert is_legacy_model("r", "lasso")
    assert is_legacy_model("c", "ridge")
    assert not is_legacy_model("r", "ridge")
    for kind in ("lasso", "elastic", "svr"):
        make_model("r", kind, random_state=0)


def test_legacy_svr_scales_target_for_large_values() -> None:
    X, y = _regression_frame(120)
    model = make_model("r", "svr", random_state=0)
    assert isinstance(model, TransformedTargetRegressor)
    scores = cross_val_score(model, X, y, cv=3, scoring="r2")
    assert scores.mean() > 0.8
