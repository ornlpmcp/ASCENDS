"""GUI and CLI must report the same cross-validation for the same data and seed."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ascends.core.evaluation import DEFAULT_SEED, resolve_seed
from ascends.core.models import make_model
from ascends.core.train import train_eval
from ascends.gui_train_run_routes import _compute_cv_summary

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_seed_defaults_are_fixed_and_auto_is_opt_in() -> None:
    assert resolve_seed(None) == DEFAULT_SEED
    assert resolve_seed("") == DEFAULT_SEED
    assert resolve_seed("7") == 7
    assert resolve_seed("not-a-number") == DEFAULT_SEED
    assert isinstance(resolve_seed("auto"), int)


def test_gui_and_cli_cv_match_on_iris() -> None:
    df = pd.read_csv(EXAMPLES / "iris.csv")
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=DEFAULT_SEED, stratify=df["Name"]
    )
    cli = train_eval(train_df, test_df, "Name", "c", "rf", random_state=DEFAULT_SEED)

    est = make_model("c", "rf", random_state=DEFAULT_SEED)
    gui, reason = _compute_cv_summary(
        est, train_df.drop(columns=["Name"]), train_df["Name"], "c", DEFAULT_SEED
    )

    assert reason is None
    assert gui["n_splits"] == cli["cv_n_splits"] == 5
    assert gui["mean"] == cli["cv_scores"]["accuracy_mean"]
    assert gui["std"] == cli["cv_scores"]["accuracy_std"]
