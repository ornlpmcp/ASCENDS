"""Every entry point reads task names the same way."""

from __future__ import annotations

import pytest

from ascends.core.models import make_model
from ascends.utils.validation import canonicalize_task, task_code


@pytest.mark.parametrize("alias", ["r", "R", " reg ", "regression"])
def test_regression_aliases(alias: str) -> None:
    assert canonicalize_task(alias) == "regression"
    assert task_code(alias) == "r"


@pytest.mark.parametrize("alias", ["c", "clf", "cls", "class", "Classification"])
def test_classification_aliases(alias: str) -> None:
    assert canonicalize_task(alias) == "classification"
    assert task_code(alias) == "c"
    make_model(alias, "rf")


def test_unknown_task() -> None:
    with pytest.raises(ValueError):
        canonicalize_task("cluster")
    assert task_code("cluster", default="r") == "r"
    assert task_code(None, default="c") == "c"
