"""Run-directory naming and listing helpers for the ASCENDS GUI."""

from __future__ import annotations

import logging

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)}

# Anchored to the app folder (next to workspace/), not the current directory,
# so a shortcut started elsewhere still finds the same runs. ASCENDS_RUNS_DIR overrides.
RUNS_DIR = Path(os.environ.get("ASCENDS_RUNS_DIR") or Path(__file__).resolve().parent.parent / "runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def slugify_name(name: str) -> str:
    """Return a filesystem-friendly run-name stem."""
    name = name.strip()
    if not name:
        return ""
    slug = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_-")
    # Windows cannot create folders named CON, NUL, COM1 and so on.
    if slug.upper() in WINDOWS_RESERVED:
        slug = f"{slug}_run"
    return slug


def unique_run_name(base: str) -> str:
    """Return a unique run name and atomically create its directory under runs/."""
    base = slugify_name(base) or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    candidate = base
    n = 2
    while True:
        try:
            (RUNS_DIR / candidate).mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = f"{base}_{n}"
            n += 1


def list_saved_runs() -> list[dict[str, Any]]:
    """Scan runs/* and load manifest plus metrics for the ML Models pane."""
    out: list[dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return out
    for path in sorted(RUNS_DIR.iterdir()):
        if not path.is_dir():
            continue
        manifest_path = path / "manifest.json"
        metrics_path = path / "metrics.csv"
        item: dict[str, Any] = {"name": path.name}
        try:
            if manifest_path.exists():
                item.update(json.loads(manifest_path.read_text(encoding="utf-8")))
        except Exception as exc:
            logger.warning("Could not read saved-run manifest %s: %s", manifest_path, exc)

        if metrics_path.exists():
            try:
                metrics_df = pd.read_csv(metrics_path)
                test_row = metrics_df[metrics_df["split"].str.lower() == "test"]
                if not test_row.empty:
                    row = test_row.iloc[0]
                    item.setdefault("metrics", {})
                    for column in metrics_df.columns:
                        if column != "split":
                            try:
                                item["metrics"][column] = float(row.get(column, float("nan")))
                            except Exception:
                                item["metrics"][column] = row.get(column)
            except Exception as exc:
                logger.warning("Could not read saved-run metrics %s: %s", metrics_path, exc)
        _normalize_cli_run(item)
        out.append(item)
    return out


# CLI runs write lowercase metric names and "timestamp"; the GUI list uses these.
_METRIC_NAMES = {"r2": "R2", "mae": "MAE", "rmse": "RMSE", "accuracy": "Accuracy", "f1": "F1"}


def _normalize_cli_run(item: dict[str, Any]) -> None:
    metrics = item.get("metrics")
    if isinstance(metrics, dict):
        for key, name in _METRIC_NAMES.items():
            if key in metrics and name not in metrics:
                metrics[name] = metrics[key]
    if not item.get("created_at") and item.get("timestamp"):
        item["created_at"] = str(item["timestamp"])[:19]
    task = str(item.get("task") or "")
    if task in {"regression", "classification"}:
        item["task"] = task[0]
