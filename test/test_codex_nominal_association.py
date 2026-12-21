"""Purpose: verify nominal multiclass association and shared GUI/core behavior.
Created: 2026-12-21.
Authoring agent/model: Codex; exact runtime identifier unavailable.
Rationale: prevent arbitrary class names or numeric codes from defining distance.
Inputs: synthetic unequal-frequency classes and shared correlation APIs.
Outputs: regression assertions; no persistent artifacts.
"""

from itertools import permutations

import dcor
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from ascends.core.correlation import (
    compute_correlations,
    run_correlation,
    score_feature,
)
from ascends.gui_correlation_routes import _compute_correlations


@pytest.fixture
def nominal_frame():
    return pd.DataFrame(
        {
            "x": [0.0, 2.0, 1.0, 7.0, 3.0, 8.0, 5.0, 10.0, 4.0, 9.0, 6.0, 11.0],
            "other": [5.0, 1.0, 4.0, 3.0, 7.0, 2.0, 6.0, 8.0, 0.0, 9.0, 11.0, 10.0],
            "class": ["a"] * 2 + ["b"] * 4 + ["c"] * 6,
        }
    )


@pytest.mark.parametrize(
    "metric,correlate", [("pearson", pearsonr), ("spearman", spearmanr)]
)
def test_multiclass_uses_frequency_weighted_absolute_ovr(
    nominal_frame, metric, correlate
):
    frame = nominal_frame
    expected = sum(
        (frame["class"] == label).mean()
        * abs(correlate(frame["x"], (frame["class"] == label).astype(float))[0])
        for label in ["a", "b", "c"]
    )
    result = run_correlation(frame, "class", "c", [metric])
    assert result[metric]["x"] == pytest.approx(expected)


def test_multiclass_dcor_uses_one_hot_geometry(nominal_frame):
    frame = nominal_frame
    expected = dcor.distance_correlation(
        frame["x"].to_numpy(), pd.get_dummies(frame["class"]).to_numpy(dtype=float)
    )
    assert run_correlation(frame, "class", "c", ["dcor"])["dcor"]["x"] == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "names", list(permutations(["alpha", "beta", "gamma"])) + [(100, -2, 7)]
)
def test_unequal_classes_relabel_and_row_permutation(nominal_frame, names):
    metrics = ["pearson", "spearman", "dcor"]
    frame = nominal_frame
    renamed = frame.assign(
        **{"class": frame["class"].map(dict(zip(["a", "b", "c"], names)))}
    )
    renamed = renamed.sample(frac=1, random_state=12)
    before = run_correlation(frame, "class", "c", metrics)
    after = run_correlation(renamed, "class", "c", metrics)
    for metric in metrics:
        assert after[metric] == pytest.approx(before[metric])


def test_multiclass_gui_core_and_cli_share_schema_and_scores(nominal_frame, caplog):
    metrics = ["pearson", "spearman", "dcor", "mi"]
    with caplog.at_level("INFO", logger="ascends.core.correlation"):
        core = compute_correlations(
            nominal_frame, "class", ["x", "other"], metrics, "c"
        )
    assert "one-vs-rest" in caplog.text
    assert "one-hot" in caplog.text
    gui = _compute_correlations(nominal_frame, "class", ["x", "other"], metrics, "c")
    cli = run_correlation(nominal_frame, "class", "c", metrics)
    for metric in metrics:
        assert list(core[metric].columns) == ["feature", "score"]
        pd.testing.assert_frame_equal(gui[metric], core[metric])
        assert dict(zip(core[metric]["feature"], core[metric]["score"])) == cli[metric]


@pytest.mark.parametrize(
    "metric,correlate", [("pearson", pearsonr), ("spearman", spearmanr)]
)
def test_binary_preserves_signed_behavior(metric, correlate):
    x = np.arange(8, dtype=float)
    y = np.array([1.0] * 5 + [0.0] * 3)
    score = score_feature(metric, "x", x, y, "c")
    assert score < 0
    assert score == pytest.approx(correlate(x, y)[0])


def test_complete_cases_define_multiclass_frequencies(nominal_frame):
    frame = nominal_frame.copy()
    frame.loc[0, "x"] = np.nan
    frame.loc[2, "class"] = None
    frame.loc[4, "x"] = np.inf
    complete = frame.replace([np.inf, -np.inf], np.nan).dropna()
    metrics = ["pearson", "spearman", "dcor"]
    actual = run_correlation(frame, "class", "c", metrics)
    expected = run_correlation(complete, "class", "c", metrics)
    for metric in metrics:
        assert actual[metric]["x"] == pytest.approx(expected[metric]["x"])


def test_dcor_subsample_remains_nominal(nominal_frame, monkeypatch):
    monkeypatch.setattr("ascends.core.correlation.DCOR_MAX_ROWS", 7)
    x = nominal_frame["x"].to_numpy()
    y = np.repeat([0.0, 1.0, 2.0], [2, 4, 6])
    idx = np.random.RandomState(0).choice(len(x), 7, replace=False)
    expected = dcor.distance_correlation(x[idx], np.eye(3)[y.astype(int)][idx])
    assert score_feature("dcor", "x", x, y, "c") == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["pearson", "spearman", "dcor"])
def test_global_multiclass_stays_nominal_with_two_complete_classes(
    nominal_frame, metric
):
    frame = nominal_frame.copy()
    frame.loc[frame["class"] == "c", "x"] = np.nan
    renamed = frame.assign(
        **{"class": frame["class"].map({"a": "z", "b": "a", "c": "b"})}
    )
    before = run_correlation(frame, "class", "c", [metric])[metric]["x"]
    after = run_correlation(renamed, "class", "c", [metric])[metric]["x"]
    assert before >= 0
    assert before == pytest.approx(after)
    complete = frame.dropna(subset=["x"])
    x = complete["x"].to_numpy()
    indicator = (complete["class"] == "a").to_numpy(dtype=float)
    if metric == "dcor":
        expected = dcor.distance_correlation(
            x, np.column_stack([indicator, 1 - indicator])
        )
    else:
        correlate = pearsonr if metric == "pearson" else spearmanr
        expected = abs(correlate(x, indicator)[0])
    assert before == pytest.approx(expected)
