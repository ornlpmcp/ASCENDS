"""Workflow-step and sample-data helpers for the ASCENDS GUI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Any
from uuid import uuid4

import pandas as pd


def build_workflow_steps(
    *,
    path: str,
    ws_id: str | None,
    manifest: dict[str, Any] | None = None,
    saved_runs: list[dict[str, Any]] | None = None,
    trained: bool = False,
    prediction_done: bool = False,
) -> list[dict[str, Any]]:
    """Return display state for the four-step loop: Explore, Train, Understand, Plan next."""
    mf = manifest or {}
    inputs = mf.get("inputs") or []
    target = mf.get("target")
    has_workspace_selection = bool(ws_id and target and inputs)
    has_saved_run = bool(saved_runs)
    has_training_result = bool(trained)

    understand_paths = ("/understand", "/train/shap", "/train/learning-curve", "/train/compare")
    on_understand = path.startswith(understand_paths)
    return [
        {
            "label": "1 Explore",
            "short_label": "Explore",
            "href": f"/correlation?ws_id={ws_id}" if ws_id else "/correlation",
            "active": path.startswith("/correlation"),
            "complete": has_workspace_selection,
        },
        {
            "label": "2 Train",
            "short_label": "Train",
            "href": f"/train?ws_id={ws_id}" if ws_id else "/train",
            "active": path.startswith("/train") and not on_understand,
            "complete": has_saved_run or has_training_result,
        },
        {
            "label": "3 Understand",
            "short_label": "Understand",
            "href": f"/understand?ws_id={ws_id}" if ws_id else "/understand",
            "active": on_understand,
            "complete": has_training_result,
        },
        {
            "label": "4 Plan next",
            "short_label": "Plan next",
            "href": f"/predict?ws_id={ws_id}" if ws_id else "/predict",
            "active": path.startswith("/predict"),
            "complete": bool(prediction_done),
            "accent": True,
        },
    ]


def create_sample_workspace(
    *,
    sample_csv: Path,
    workspace_dir: Path,
    target: str,
    task: str = "r",
    exclude: Optional[list[str]] = None,
    mission: Optional[str] = None,
) -> str:
    """Create a workspace manifest pointing at a bundled sample CSV."""
    df = pd.read_csv(sample_csv, nrows=1)
    columns = list(df.columns)
    if target not in columns:
        raise ValueError(f"Sample target '{target}' not found in {sample_csv.name}.")

    ws_id = uuid4().hex
    manifest = {
        "csv_path": str(sample_csv),
        "columns": columns,
        # Columns the data card keeps out of the inputs (e.g. a second target).
        "inputs": [column for column in columns if column != target and column not in (exclude or [])],
        "target": target,
        "task": task,
        "train_params": {"task": task, "model": "rf", "test_size": 0.2, "seed": 42, "resample": False},
        "selected": [column for column in columns if column not in (exclude or [])],
        "sample_data": sample_csv.name,
    }
    if mission:
        manifest["mission"] = mission
    ws_dir = workspace_dir / ws_id
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ws_id
