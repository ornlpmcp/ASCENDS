"""Purpose: batch inference with manifest-based feature and numeric validation.
Created: pre-existing; original authorship/date unknown. Updated: 2026-12-21.
Authoring agent/model: Codex update; exact runtime model identifier unavailable.
Rationale: prevent numeric strings/invalid values from becoming zero-filled features.
Inputs: saved estimators/manifests and raw prediction DataFrames.
Outputs: validated model frames and prediction CSVs; invalid values raise ValueError.
"""

import logging
from typing import Any
import numpy as np
import pandas as pd
from pathlib import Path


import joblib

from ascends.utils.csv_io import read_user_csv


logger = logging.getLogger(__name__)


def manifest_input_columns(manifest: dict[str, Any]) -> list[str]:
    """Return raw input columns, including a safe fallback for legacy manifests."""
    configured = (
        manifest.get("inputs")
        or manifest.get("input_features")
        or manifest.get("X_features")
        or manifest.get("X_cols")
    )
    if configured:
        return list(configured)

    csv_path = manifest.get("csv_path")
    if csv_path and Path(csv_path).is_file():
        try:
            columns = list(read_user_csv(csv_path, nrows=0).columns)
        except Exception as exc:
            logger.warning("Could not read legacy training CSV schema: %s", exc)
        else:
            target = manifest.get("target")
            return [column for column in columns if column != target]
    return []


def _load_manifest(run_dir: str) -> dict[str, Any]:
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        import json

        with open(manifest_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Could not read manifest %s: %s", manifest_path, exc)
        return {}


def _casefold_columns_to_features(
    data: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    feature_by_lower: dict[str, list[str]] = {}
    for feature in features:
        feature_by_lower.setdefault(str(feature).lower(), []).append(feature)

    rename: dict[str, str] = {}
    existing = set(data.columns)
    for col in data.columns:
        matches = feature_by_lower.get(str(col).lower(), [])
        if len(matches) == 1 and col != matches[0] and matches[0] not in existing:
            rename[col] = matches[0]
    if not rename:
        return data
    return data.rename(columns=rename)


def _infer_legacy_inputs(
    data: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Infer raw columns only when they collectively explain every legacy feature."""
    rename: dict[object, str] = {}
    raw_inputs: list[str] = []
    covered: set[str] = set()
    for column in data.columns:
        column_text = str(column)
        lower = column_text.lower()
        matches = [
            feature
            for feature in features
            if str(feature).lower() == lower
            or (
                not pd.api.types.is_numeric_dtype(data[column])
                and str(feature).lower().startswith(lower + "_")
            )
        ]
        if not matches:
            continue
        exact = next(
            (feature for feature in matches if str(feature).lower() == lower), None
        )
        canonical = str(exact) if exact is not None else str(matches[0])[: len(column_text)]
        rename[column] = canonical
        raw_inputs.append(canonical)
        covered.update(str(feature) for feature in matches)

    normalized = data.rename(columns=rename)
    if covered != {str(feature) for feature in features}:
        return normalized, []
    return normalized, raw_inputs


def prepare_prediction_frame(
    data: pd.DataFrame, manifest: dict[str, Any]
) -> pd.DataFrame:
    """Transform raw prediction data into the model feature schema."""
    features = (
        manifest.get("features")
        or manifest.get("inputs")
        or manifest.get("input_features")
        or manifest.get("X_features")
        or manifest.get("X_cols")
    )
    if not features:
        return data
    feature_list = list(features)
    raw_inputs = manifest_input_columns(manifest)
    if raw_inputs:
        normalized = _casefold_columns_to_features(data, raw_inputs)
        missing = [column for column in raw_inputs if column not in normalized.columns]
        if missing:
            raise ValueError(
                "Input CSV is missing required features (case-insensitive): "
                + ", ".join(missing)
            )
    else:
        normalized, raw_inputs = _infer_legacy_inputs(data, feature_list)
        if not raw_inputs:
            raise ValueError(
                "Legacy manifest cannot safely validate the raw input columns. "
                "Re-train and save this model with ASCENDS 0.9.0 or later."
            )

    prepared = normalized[raw_inputs].copy()
    # A raw column preserved in the encoded schema was numeric during fitting.
    # Real categorical columns instead expand into <column>_<category> features.
    for column in raw_inputs:
        if column in feature_list:
            numeric = pd.to_numeric(prepared[column], errors="coerce")
            if not np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).all():
                raise ValueError(
                    f"Input column '{column}' must contain finite numeric values; "
                    "missing or invalid numeric values were found."
                )
            prepared[column] = numeric
    pred_dummies = pd.get_dummies(prepared, drop_first=False)
    ignored = sorted(set(pred_dummies.columns) - set(feature_list))
    if ignored:
        logger.warning(
            "Prediction data contains values not seen during training; "
            "some encoded features were ignored: %s",
            ignored,
        )
    return pred_dummies.reindex(columns=feature_list, fill_value=0)


def batch_predict(
    model_path: str,
    data: Any,
    out_dir: str = ".",
    run_dir: str = ".",
    with_proba: bool = False,
    uncertainty: bool = False,
    goal: str = "max",
) -> dict[str, Any]:
    """Perform batch predictions with the model.

    Args:
        model: The model to use for predictions.
        data: The dataset for predictions.

    Returns:
        A list of predictions.
    """
    # --- Load model with backward compatibility ---
    obj = joblib.load(model_path)
    # Older ASCENDS runs saved a dict with "model"
    if isinstance(obj, dict) and "model" in obj:
        est = obj["model"]
    else:
        est = obj

    # Sanity check: must be a fitted estimator
    if not hasattr(est, "predict"):
        raise TypeError(
            f"Loaded object from {model_path} is a {type(obj).__name__} "
            "and does not have a .predict(...) method. "
            "Re-train or convert the artifact so it contains a fitted estimator."
        )

    manifest = _load_manifest(run_dir)
    X_pred = prepare_prediction_frame(data, manifest)

    from ascends.core.plan import out_of_range, plan_table

    target = manifest.get("target", None)
    task = "c" if str(manifest.get("task", "r")).lower().startswith("c") else "r"
    ranges = manifest.get("input_ranges") or {}
    plan = plan_table(data, X_pred, est, target, task, ranges=ranges, goal=goal)
    pred_col = plan["pred_col"]

    # Keep the default output to the original columns plus the prediction;
    # extra columns are opt-in so existing scripts see the same CSV.
    keep = list(data.columns) + [pred_col]
    if with_proba and task == "c":
        keep += plan.get("proba_cols", []) + (["confidence"] if plan.get("proba_cols") else [])
    if uncertainty and task == "r":
        keep += [c for c in plan["frame"].columns if c == f"{pred_col}_std" or c.startswith("rank_")]
        if ranges:
            keep.append("outside_training_range")
    out_df = plan["frame"][keep]

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(out_dir) / "predictions.csv"
    out_df.to_csv(out_path, index=False)

    n_outside = sum(1 for f in out_of_range(X_pred, ranges) if f) if ranges else None
    return {
        "pred_col": pred_col,
        "out_path": str(out_path),
        "n_outside": n_outside,
        "spread_method": plan.get("spread_method"),
        "has_proba": bool(plan.get("proba_cols")),
        "task": task,
    }
