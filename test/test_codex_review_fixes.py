"""Purpose: regressions for the six Codex review findings after v0.10.1.
Created: 2026-12-21. Authoring agent/model: Codex; exact runtime ID unavailable.
Rationale: distinguish Codex repairs from the pre-existing Claude implementation.
Inputs: synthetic frames, temporary models/manifests, and GUI handlers.
Outputs: assertions for prediction, paths, NN validation, candidates, association.
"""

from __future__ import annotations

import asyncio
import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import UploadFile
from fastapi.responses import HTMLResponse
from sklearn.linear_model import LinearRegression

from ascends.core.correlation import run_correlation
from ascends.core.plan import generate_candidates
from ascends.core.predict import prepare_prediction_frame
from ascends.gui_predict_routes import create_predict_router


class Templates:
    """Capture handler output without rendering the application's templates."""

    def TemplateResponse(self, name, context, status_code=200):  # noqa: N802
        self.context = context
        return HTMLResponse("ok", status_code=status_code)


def test_numeric_prediction_rejects_invalid_strings():
    manifest = {"inputs": ["x"], "features": ["x"], "target": "y"}
    with pytest.raises(ValueError, match="numeric|Numeric"):
        prepare_prediction_frame(pd.DataFrame({"x": ["4", "bad", "6"]}), manifest)


def test_numeric_prediction_converts_valid_strings():
    result = prepare_prediction_frame(
        pd.DataFrame({"x": ["4", "6"]}), {"inputs": ["x"], "features": ["x"]}
    )
    assert result["x"].tolist() == [4.0, 6.0]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, "NaN", "inf"])
def test_numeric_prediction_rejects_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite numeric"):
        prepare_prediction_frame(
            pd.DataFrame({"x": [value]}), {"inputs": ["x"], "features": ["x"]}
        )


def test_legacy_prefix_cannot_substitute_a_different_numeric_column():
    with pytest.raises(ValueError, match="Legacy manifest"):
        prepare_prediction_frame(
            pd.DataFrame({"heat": [100.0]}), {"features": ["heat_id"]}
        )


def test_workspace_path_rejects_escape(tmp_path, monkeypatch):
    import ascends_server as server

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(server, "WORKSPACE_DIR", workspace)
    for value in ("../runs/saved", str(tmp_path / "outside"), "..", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            server._save_manifest(value, {"target": None})
    server._save_manifest("abc123", {"target": "y"})
    assert server._load_manifest("abc123")["target"] == "y"


def test_nn_rejects_nan_instead_of_predicting_first_class():
    from ascends.core.nn_ensemble import NeuralEnsembleClassifier

    X = np.arange(24.0).reshape(12, 2)
    y = np.where(np.arange(12) > 5, "hi", "lo")
    model = NeuralEnsembleClassifier(n_members=1, epochs=2, width=4, engine="cpu").fit(
        X, y
    )
    with pytest.raises(ValueError, match="NaN|finite|nan"):
        model.predict([[np.nan, 0.0]])


def test_integer_candidates_reject_an_empty_feasible_range():
    with pytest.raises(ValueError, match="integer|whole"):
        generate_candidates({"temperature": (2.2, 2.8)}, integer=["temperature"])


def test_integer_candidates_stay_in_bounds():
    frame = generate_candidates(
        {"temperature": (2.2, 4.8)}, n=100, integer=["temperature"]
    )
    assert frame["temperature"].between(2.2, 4.8).all()
    assert set(frame["temperature"]) <= {3, 4}


@pytest.mark.parametrize("method", ["lhs", "grid"])
def test_integer_candidates_allow_one_feasible_value(method):
    frame = generate_candidates(
        {"temperature": (2.2, 3.8), "pressure": (0.1, 0.9)},
        n=10,
        method=method,
        integer=["temperature"],
    )
    assert frame["temperature"].eq(3).all()
    assert frame["pressure"].between(0.1, 0.9).all()


def test_multiclass_association_is_invariant_to_nominal_label_names():
    frame = pd.DataFrame(
        {"x": np.tile([0.0, 1.0, 2.0], 10), "class": np.tile(["a", "b", "c"], 10)}
    )
    renamed = frame.assign(
        **{"class": frame["class"].map({"a": "b", "b": "a", "c": "c"})}
    )
    metrics = ["pearson", "spearman", "dcor"]
    before = run_correlation(frame, "class", "c", metrics)
    after = run_correlation(renamed, "class", "c", metrics)
    for metric in metrics:
        assert before[metric]["x"] == pytest.approx(after[metric]["x"])


def test_gui_numeric_prediction_renames_casefold_match(tmp_path):
    run = tmp_path / "saved"
    run.mkdir()
    model = LinearRegression().fit(
        pd.DataFrame({"Feature": [1.0, 2.0, 3.0]}), [2.0, 4.0, 6.0]
    )
    joblib.dump(model, run / "model.joblib")
    (run / "manifest.json").write_text(
        json.dumps(
            {"inputs": ["Feature"], "features": ["Feature"], "target": "y", "task": "r"}
        ),
        encoding="utf-8",
    )
    templates = Templates()
    router = create_predict_router(
        templates=templates,
        runs_dir=tmp_path,
        list_saved_runs=lambda: [],
        slugify_name=lambda x: x,
    )
    handler = next(
        route.endpoint for route in router.routes if route.path == "/predict/run"
    )
    response = asyncio.run(
        handler(
            request=None,
            run_name="saved",
            csvfile=UploadFile(
                file=io.BytesIO(b"feature\n4\n5\n"), filename="input.csv"
            ),
            goal="max",
        )
    )
    assert response.status_code == 200
    assert templates.context.get("predict_errors") is None
    result = pd.read_csv(next((run / "predictions").glob("*.csv")))
    assert result["y_pred"].tolist() == pytest.approx([8.0, 10.0])
