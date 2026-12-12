"""Phase 3: uncertainty, ranking, out-of-range checks, candidates, and the NN ensemble."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, make_regression

from ascends.core.models import is_model_available, list_supported_models, make_model
from ascends.core.nn_ensemble import (
    NeuralEnsembleClassifier,
    NeuralEnsembleRegressor,
    describe,
    mlx_available,
    resolve_engine,
)
from ascends.core.plan import (
    MAX_GENERATED,
    class_probabilities,
    generate_candidates,
    input_ranges,
    integer_inputs,
    out_of_range,
    plan_table,
    prediction_spread,
    rank_candidates,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_regression(n_samples=120, n_features=4, noise=3.0, random_state=0)
    return pd.DataFrame(X, columns=list("abcd")), y


def _fast_nn(**kw):
    return NeuralEnsembleRegressor(n_members=3, epochs=30, width=16, random_state=0, **kw)


# ------------------------------------------------------------------ uncertainty


@pytest.mark.parametrize("kind", ["rf", "gp"])
def test_models_with_uncertainty_report_spread(reg_data, kind):
    X, y = reg_data
    est = make_model("r", kind, random_state=0).fit(X, y)
    std, method = prediction_spread(est, X.iloc[:5])
    assert method in {"trees", "gp"}
    assert std.shape == (5,) and np.all(std >= 0)


def test_models_without_uncertainty_say_so(reg_data):
    X, y = reg_data
    est = make_model("r", "linear").fit(X, y)
    assert prediction_spread(est, X) == (None, None)


def test_rank_candidates_orders_by_goal_and_spread():
    preds = np.array([1.0, 3.0, 2.0])
    spread = np.array([0.1, 0.1, 5.0])
    up = rank_candidates(preds, spread, goal="max")
    assert list(up["exploit"]) == [3, 1, 2]
    assert list(up["explore"]) == [2, 3, 1]
    assert up["balance"][2] == 1  # 2 + 5 beats 3 + 0.1
    down = rank_candidates(preds, None, goal="min")
    assert list(down["exploit"]) == [1, 3, 2] and set(down) == {"exploit"}


def test_out_of_range_flags_each_input():
    ranges = input_ranges(pd.DataFrame({"t": [100, 200], "p": [1.0, 2.0]}))
    flags = out_of_range(pd.DataFrame({"t": [150, 250, 50], "p": [1.5, 3.0, 1.0]}), ranges)
    assert flags == [[], ["t", "p"], ["t"]]


def test_class_probabilities_sum_to_one():
    X, y = load_iris(return_X_y=True, as_frame=True)
    est = make_model("c", "rf", random_state=0).fit(X, y)
    proba = class_probabilities(est, X.iloc[:4])
    assert list(proba.columns) == ["P(0)", "P(1)", "P(2)"]
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_plan_table_regression_columns(reg_data):
    X, y = reg_data
    est = make_model("r", "rf", random_state=0).fit(X, y)
    plan = plan_table(X.iloc[:10], X.iloc[:10], est, "y", "r", ranges=input_ranges(X), goal="max")
    frame = plan["frame"]
    for col in ["y_pred", "y_pred_std", "rank_exploit", "rank_explore", "rank_balance", "outside_training_range"]:
        assert col in frame.columns
    assert plan["n_outside"] == 0


# ------------------------------------------------------------------ candidates


def test_generate_candidates_lhs_keeps_ranges_fixed_and_integers():
    frame = generate_candidates(
        {"t": (100, 200), "p": (1.0, 2.0), "fixed": (5.0, 5.0)}, n=40, integer=["t"]
    )
    assert len(frame) == 40
    assert frame["t"].between(100, 200).all() and frame["t"].dtype.kind == "i"
    assert frame["p"].between(1.0, 2.0).all()
    assert (frame["fixed"] == 5.0).all()


def test_generate_candidates_grid_stays_under_n():
    frame = generate_candidates({"a": (0, 1), "b": (0, 1)}, n=50, method="grid")
    assert len(frame) == 49  # 7 levels × 7 levels
    with pytest.raises(ValueError):
        generate_candidates({c: (0, 1) for c in "abcdefghijklm"}, n=MAX_GENERATED, method="grid")


def test_integer_inputs_detects_whole_numbers():
    assert integer_inputs(pd.DataFrame({"a": [1.0, 2.0], "b": [1.5, 2.0]})) == ["a"]


# ------------------------------------------------------------------ CLI / core predict


def test_batch_predict_keeps_default_columns_and_adds_opt_in(tmp_path):
    from ascends.core.predict import batch_predict
    from ascends.core.train import train_model

    run = tmp_path / "run"
    train_model(str(ROOT / "examples" / "BostonHousing.csv"), "medv", "r", "rf", out_dir=str(run))
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["input_ranges"]["rm"][0] < manifest["input_ranges"]["rm"][1]

    data = pd.read_csv(ROOT / "examples" / "BostonHousing_test.csv")
    plain = batch_predict(str(run / "model.joblib"), data, out_dir=str(tmp_path / "a"), run_dir=str(run))
    cols = list(pd.read_csv(plain["out_path"]).columns)
    assert cols == list(data.columns) + ["medv_pred"]

    rich = batch_predict(
        str(run / "model.joblib"), data, out_dir=str(tmp_path / "b"), run_dir=str(run), uncertainty=True
    )
    cols = list(pd.read_csv(rich["out_path"]).columns)
    assert {"medv_pred_std", "rank_balance", "outside_training_range"} <= set(cols)
    assert rich["spread_method"]


# ------------------------------------------------------------------ NN ensemble


def test_nn_is_advanced_only_in_the_lineup():
    assert "nn" not in list_supported_models("regression")
    assert "nn" in list_supported_models("regression", include_advanced=True)
    assert is_model_available("c", "nn")


def test_nn_regressor_predicts_with_spread_and_survives_pickle(reg_data):
    X, y = reg_data
    seen = []
    est = _fast_nn(progress=lambda *a: seen.append(a)).fit(X, y)
    assert len(seen) == 3 * 30
    assert est.predict(X).shape == (len(X),)
    std = est.predict_std(X.iloc[:5])
    assert np.all(std >= 0) and std.shape == (5,)
    assert prediction_spread(est, X.iloc[:5])[1] == "ensemble"

    est.set_params(progress=None)
    restored = pickle.loads(pickle.dumps(est))
    assert np.allclose(restored.predict(X), est.predict(X))
    clone(est)

    info = describe(est)
    assert info["members"] == 3 and len(info["train"]) == 30 and len(info["val"]) == 30


def test_nn_learns_a_simple_relationship(reg_data):
    X, y = reg_data
    est = NeuralEnsembleRegressor(n_members=3, epochs=150, random_state=0).fit(X[:90], y[:90])
    resid = y[90:] - est.predict(X[90:])
    assert 1 - resid.var() / y[90:].var() > 0.9


@pytest.mark.parametrize("n_classes", [2, 3])
def test_nn_classifier_probabilities(n_classes):
    X, y = load_iris(return_X_y=True)
    keep = y < n_classes
    labels = np.array(["setosa", "versicolor", "virginica"])[y[keep]]
    est = NeuralEnsembleClassifier(n_members=2, epochs=60, random_state=0).fit(X[keep], labels)
    proba = est.predict_proba(X[keep])
    assert proba.shape == (keep.sum(), n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (est.predict(X[keep]) == labels).mean() > 0.9


def test_engine_selection():
    assert resolve_engine("cpu") == "cpu"
    # Small jobs stay on the CPU even with a GPU: it is faster there.
    assert resolve_engine("auto", n_rows=500, width=64) == "cpu"
    assert resolve_engine("auto", n_rows=50_000, width=256) == ("mlx" if mlx_available() else "cpu")
    if not mlx_available():
        with pytest.raises(RuntimeError):
            resolve_engine("mlx")


needs_mlx = pytest.mark.skipif(not mlx_available(), reason="Apple MLX not available")


@needs_mlx
def test_mlx_engine_matches_cpu_quality(reg_data):
    X, y = reg_data
    scores = {}
    for engine in ("mlx", "cpu"):
        est = NeuralEnsembleRegressor(
            n_members=2, epochs=120, random_state=0, engine=engine
        ).fit(X[:90], y[:90])
        assert est.engine_ == engine
        resid = y[90:] - est.predict(X[90:])
        scores[engine] = 1 - resid.var() / y[90:].var()
    assert scores["mlx"] > 0.9 and abs(scores["mlx"] - scores["cpu"]) < 0.05


@needs_mlx
def test_mlx_classifier():
    X, y = load_iris(return_X_y=True)
    est = NeuralEnsembleClassifier(n_members=2, epochs=60, random_state=0, engine="mlx").fit(X, y)
    assert (est.predict(X) == y).mean() > 0.9


@needs_mlx
def test_gpu_trained_model_predicts_without_mlx(reg_data, tmp_path):
    """A model trained on the Mac GPU must load and predict where mlx is missing."""
    import subprocess
    import sys

    import joblib

    X, y = reg_data
    est = NeuralEnsembleRegressor(n_members=2, epochs=20, random_state=0, engine="mlx").fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump(est, path)
    np.save(tmp_path / "X.npy", X.to_numpy())
    expected = est.predict(X)
    script = (
        "import sys, numpy as np, joblib\n"
        "sys.modules['mlx'] = None  # import mlx now fails, as on Windows\n"
        f"m = joblib.load({str(path)!r})\n"
        f"print(','.join(map(str, m.predict(np.load({str(tmp_path / 'X.npy')!r})))))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    got = np.array([float(v) for v in out.stdout.strip().split(",")])
    assert np.allclose(got, expected)


def test_nn_settings_are_clipped():
    from ascends.gui_train_run_routes import nn_settings

    out = nn_settings({"nn_layers": "40", "nn_width": "8", "nn_lr": "abc", "nn_members": ""})
    assert out == {"hidden_layers": 6, "width": 8}
