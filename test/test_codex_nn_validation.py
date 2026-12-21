"""Purpose: test NN boundary validation and portable CPU estimator behavior.
Created: 2026-12-21.
Authoring agent/model: Codex; exact runtime identifier unavailable.
Rationale: prevent silent invalid predictions, flattened targets, and lost labels.
Inputs: synthetic arrays, CPU fits, and temporary joblib files.
Outputs: pytest assertions; temporary serialized estimators.
"""

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from ascends.core.nn_ensemble import NeuralEnsembleClassifier, NeuralEnsembleRegressor


def make_model(cls):
    return cls(
        n_members=2,
        epochs=120,
        width=8,
        hidden_layers=1,
        engine="cpu",
        random_state=42,
        validation_fraction=0,
    )


@pytest.fixture
def data():
    X = np.random.default_rng(12).normal(size=(40, 2))
    return X, 2 * X[:, 0] - X[:, 1]


@pytest.mark.parametrize("cls", [NeuralEnsembleRegressor, NeuralEnsembleClassifier])
@pytest.mark.parametrize("delta", [-1, 1])
def test_fit_rejects_mismatched_lengths(cls, delta):
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        make_model(cls).fit(np.ones((12, 2)), np.arange(12 + delta) % 2)


@pytest.mark.parametrize("cls", [NeuralEnsembleRegressor, NeuralEnsembleClassifier])
def test_fit_rejects_multioutput(cls):
    with pytest.raises(ValueError, match="1d|1-dimensional|single"):
        make_model(cls).fit(np.ones((12, 2)), np.ones((12, 2)))


@pytest.mark.parametrize("cls", [NeuralEnsembleRegressor, NeuralEnsembleClassifier])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", [float, object])
def test_fit_rejects_nonfinite_targets(cls, bad, dtype):
    y = (np.arange(12, dtype=float) % 2).astype(dtype)
    y[0] = bad
    with pytest.raises(ValueError, match="NaN|infinity|finite"):
        make_model(cls).fit(np.ones((12, 2)), y)


@pytest.mark.parametrize("cls", [NeuralEnsembleRegressor, NeuralEnsembleClassifier])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_predict_rejects_nonfinite_features(cls, bad, data):
    X, y = data
    model = make_model(cls).fit(X, y if cls is NeuralEnsembleRegressor else y > 0)
    for method in (
        model.predict,
        model.predict_std if cls is NeuralEnsembleRegressor else model.predict_proba,
    ):
        with pytest.raises(ValueError, match="NaN|infinity|finite"):
            method([[bad, 0]])


@pytest.mark.parametrize("cls", [NeuralEnsembleRegressor, NeuralEnsembleClassifier])
def test_unfitted_predict_raises_standard_error(cls):
    with pytest.raises(NotFittedError):
        make_model(cls).predict([[0, 0]])


@pytest.mark.parametrize("cls", [NeuralEnsembleRegressor, NeuralEnsembleClassifier])
def test_clone_cpu_fit_joblib_and_feature_count(cls, data, tmp_path):
    X, y = data
    target = y if cls is NeuralEnsembleRegressor else np.where(y > 0, "high", "low")
    original = make_model(cls)
    model = clone(original).fit(X, target)
    assert not hasattr(original, "members_")
    predictions = model.predict(X)
    assert predictions.shape == (40,)
    assert model.n_features_in_ == 2
    path = tmp_path / "nn.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    np.testing.assert_array_equal(restored.predict(X), predictions)
    with pytest.raises(ValueError):
        restored.predict(np.ones((3, 3)))
    if cls is NeuralEnsembleRegressor:
        assert np.corrcoef(predictions, y)[0, 1] > 0.5
        assert np.isfinite(restored.predict_std(X)).all()
    else:
        probabilities = restored.predict_proba(X)
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        assert (predictions == target).mean() >= 0.7


def test_regression_accepts_single_column_target(data):
    X, y = data
    model = make_model(NeuralEnsembleRegressor).fit(X, y[:, None])
    assert model.predict(X).shape == (40,)


def test_nonfinite_probabilities_raise(data, monkeypatch):
    X, y = data
    model = make_model(NeuralEnsembleClassifier).fit(X, y > 0)
    monkeypatch.setattr(
        "ascends.core.nn_ensemble._softmax", lambda z: np.full_like(z, np.nan)
    )
    with pytest.raises(ValueError, match="finite"):
        model.predict(X)


def test_nonfinite_saved_weights_raise(data):
    X, y = data
    model = make_model(NeuralEnsembleClassifier).fit(X, y > 0)
    model.members_[0][-1][1][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.predict(X)
