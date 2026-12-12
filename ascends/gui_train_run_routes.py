"""Train execution route for the ASCENDS FastAPI GUI."""

from __future__ import annotations

import logging

from datetime import datetime
from math import sqrt
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Form, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ascends.utils.csv_io import read_user_csv
from ascends.core.data import (
    NON_ASCII_COLUMN_MESSAGE,
    prepare_numeric_features,
    warn_non_ascii_columns,
)
from ascends.core.evaluation import (
    DEFAULT_SEED,
    baseline_predictions,
    cross_validate_model,
    cv_headline,
    learning_curve_summary,
    resolve_seed,
)
from ascends.utils.validation import task_code
from ascends.core.compare import compare_models, comparison_advice
from ascends.core.interpret import FLEXIBLE_MODELS, explain_metrics
from ascends.core.models import is_model_available, list_supported_models, make_model, model_info
from ascends.core.nn_ensemble import describe as describe_ensemble
from ascends.gui_interpretation import (
    format_cv_summary,
    get_metric_help,
    get_plot_guidance,
    interpret_classification_metrics,
    interpret_regression_metrics,
    small_dataset_warning,
)
from ascends.gui_messages import (
    append_notice,
    attach_error_recovery,
    format_missing_columns_message,
    friendly_error,
    identifier_columns_message,
    non_numeric_columns_message,
    rows_removed_message,
    stratify_disabled_message,
)
from ascends.gui_plotting import (
    parity_chart_data,
    save_comparison_plot,
    save_confusion_plot,
    save_learning_curve_plot,
    save_parity_plot,
    save_residual_plot,
)

logger = logging.getLogger(__name__)


def _make_regressor(key: str, seed: Optional[int] = 42):
    return make_model("regression", key or "rf", random_state=seed)


def _make_classifier(key: str, seed: Optional[int] = 42):
    return make_model("classification", key or "rf", random_state=seed)


def _save_parity_plot(
    static_dir: Path,
    ws_id: str,
    y_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    metrics_train: dict[str, float],
    metrics_test: dict[str, float],
) -> str:
    return save_parity_plot(
        static_dir,
        ws_id,
        y_train,
        y_pred_train,
        y_test,
        y_pred_test,
        metrics_train,
        metrics_test,
    )


def _save_confusion_plot(
    static_dir: Path,
    ws_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[Any],
) -> str:
    return save_confusion_plot(static_dir, ws_id, y_true, y_pred, labels)


RESULT_DISPLAY_KEYS = (
    "metrics_train",
    "metrics_test",
    "metrics_baseline",
    "metric_interpretation",
    "metric_help",
    "metric_explanations",
    "cv_summary_text",
    "plot_guidance",
    "parity_img_url",
    "residual_img_url",
    "parity_chart",
    "nn_info",
)


def _compute_cv_summary(
    est, X, y, task: str, seed: int
) -> tuple[dict[str, float | str] | None, str | None]:
    """Cross-validate on the training rows with the shared GUI/CLI policy."""
    scores, reason = cross_validate_model(est, X, y, task, seed)
    if reason:
        return None, reason
    return cv_headline(scores, task), None


# Live training progress for the neural-network ensemble, per workspace.
TRAIN_PROGRESS: dict[str, dict[str, Any]] = {}

# Advanced settings: form field -> (estimator parameter, type, low, high).
NN_FIELDS = {
    "nn_layers": ("hidden_layers", int, 1, 6),
    "nn_width": ("width", int, 4, 512),
    "nn_lr": ("learning_rate", float, 1e-5, 1.0),
    "nn_epochs": ("epochs", int, 10, 2000),
    "nn_members": ("n_members", int, 2, 30),
}
NN_ENGINES = {"auto", "mlx", "cpu"}


def nn_settings(form: dict[str, Any]) -> dict[str, Any]:
    """Advanced-mode settings from the form, clipped to safe ranges."""
    out: dict[str, Any] = {}
    for field, (param, cast, low, high) in NN_FIELDS.items():
        raw = form.get(field)
        if raw in (None, ""):
            continue
        try:
            out[param] = min(max(cast(float(raw)), low), high)
        except (TypeError, ValueError):
            continue
    if form.get("nn_engine") in NN_ENGINES:
        out["engine"] = form["nn_engine"]
    return out


def _progress_recorder(ws_id: str) -> Callable[..., None]:
    state = TRAIN_PROGRESS.setdefault(ws_id, {})

    def record(member: int, members: int, epoch: int, epochs: int, train: float, val: float) -> None:
        if state.get("member") != member:
            state.update(member=member, train=[], val=[])
        state.update(stage="fit", members=members, epochs=epochs, epoch=epoch)
        state["train"].append(float(train))
        state["val"].append(None if val != val else float(val))

    return record


def create_train_run_router(
    *,
    templates: Jinja2Templates,
    static_dir: Path,
    load_manifest: Callable[[str], dict[str, Any]],
    list_saved_runs: Callable[[], list[dict[str, Any]]],
    last_train: dict[str, Any],
) -> APIRouter:
    """Create the Train tab model-fitting route."""
    router = APIRouter()

    def _add_non_ascii_notice(ctx: dict[str, Any], columns) -> None:
        columns_with_non_ascii = warn_non_ascii_columns(columns)
        if columns_with_non_ascii:
            append_notice(
                ctx,
                f"{NON_ASCII_COLUMN_MESSAGE} Columns: {', '.join(columns_with_non_ascii)}",
                level="warning",
            )

    @router.post("/train/run", response_class=HTMLResponse)
    async def train_run(
        request: Request,
        ws_id: str = Form(...),
        task: str = Form(...),
        model: str = Form(...),
        test_size: float = Form(...),
        seed: Optional[str] = Form(None),
        resample: Optional[str] = Form(None),
    ) -> HTMLResponse:
        ctx: dict[str, Any] = {"request": request, "ws_id": ws_id}
        advanced = nn_settings(dict(await request.form())) if model == "nn" else {}
        mf = load_manifest(ws_id) or {}
        all_columns = mf.get("columns", [])
        inputs = mf.get("inputs", [])
        target = mf.get("target")

        seed_val = resolve_seed("auto" if resample else seed)

        ctx.update(
            {
                "csv_path": mf.get("csv_path"),
                "all_columns": all_columns,
                "selected": mf.get("selected", []),
                "inputs": inputs,
                "target": target,
                "train_params": {
                    "task": task,
                    "model": model,
                    "test_size": test_size,
                    "seed": seed_val,
                    "resample": bool(resample),
                },
            }
        )

        try:
            task = task_code(task)
        except ValueError:
            task = ""
        if task not in {"r", "c"}:
            ctx["train_error"] = (
                "Task must be 'r' (regression) or 'c' (classification)."
            )
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)
        if not is_model_available(task, model):
            task_name = "classification" if task == "c" else "regression"
            choices = ", ".join(
                (model_info(key).label_for(task_name) if model_info(key) else key)
                for key in list_supported_models(task_name, include_advanced=True)
            )
            ctx["train_error"] = (
                f"Model '{model}' is not available for {task_name}. Choose one of: {choices}."
            )
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)
        if not inputs or not target:
            ctx["train_error"] = "Please select at least one input and a target."
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)

        csv_path = mf.get("csv_path")
        try:
            df = read_user_csv(csv_path)
        except Exception as e:
            ctx["train_error"] = friendly_error(e, "train")
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)
        _add_non_ascii_notice(ctx, df.columns)

        selected_columns = list(inputs) + [target]
        missing_columns = [
            column for column in selected_columns if column not in df.columns
        ]
        if missing_columns:
            ctx["train_error"] = format_missing_columns_message(missing_columns)
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)
        prepared = prepare_numeric_features(df, list(inputs), target, task=task)
        df2 = prepared.frame
        usable_inputs = prepared.used_inputs
        if not usable_inputs:
            ctx["train_error"] = (
                "No usable numeric input features after excluding ID/text columns."
            )
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)
        if prepared.skipped_identifier_inputs:
            append_notice(
                ctx,
                identifier_columns_message(prepared.skipped_identifier_inputs),
                level="warning",
            )
        if prepared.skipped_non_numeric_inputs:
            append_notice(
                ctx,
                non_numeric_columns_message(prepared.skipped_non_numeric_inputs),
                level="warning",
            )

        rows_dropped = prepared.rows_in - prepared.rows_used
        if rows_dropped > 0:
            append_notice(ctx, rows_removed_message(rows_dropped), level="info")
        small_warning = small_dataset_warning(len(df2))
        if small_warning:
            append_notice(ctx, small_warning, level="warning")
        X = df2[usable_inputs]
        y = df2[target]

        try:
            ts = float(test_size)
        except Exception:
            ts = 0.2
        stratify_vec = None
        if task == "c":
            class_counts = y.value_counts(dropna=True)
            class_count = len(class_counts)
            test_rows = int(np.ceil(len(y) * ts))
            train_rows = len(y) - test_rows
            if class_count < 2:
                append_notice(ctx, stratify_disabled_message(), level="warning")
            elif int(class_counts.min()) < 2:
                append_notice(
                    ctx,
                    "Class counts are too small for a stratified split; using a random split instead.",
                    level="warning",
                )
            elif test_rows < class_count or train_rows < class_count:
                append_notice(
                    ctx,
                    "Selected test size cannot support every class in a stratified split; using a random split instead.",
                    level="warning",
                )
            else:
                stratify_vec = y
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=ts,
                random_state=seed_val,
                stratify=stratify_vec,
            )
        except ValueError:
            ctx["train_error"] = (
                "Unable to split this dataset for training. Choose a smaller test size or add data."
            )
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)

        est = (
            _make_regressor(model, seed=seed_val)
            if task == "r"
            else _make_classifier(model, seed=seed_val)
        )
        if model == "nn":
            est.set_params(**advanced)
            TRAIN_PROGRESS[ws_id] = {"stage": "cv"}
        # Off the event loop, so the page can poll /train/progress meanwhile.
        cv_summary, cv_warning = await run_in_threadpool(
            _compute_cv_summary, est, X_train, y_train, task, seed_val
        )
        if cv_summary:
            ctx["cv_summary"] = cv_summary
            ctx["cv_summary_text"] = format_cv_summary(cv_summary)
        if cv_warning:
            append_notice(ctx, cv_warning, level="warning")
        try:
            if model == "nn":
                est.set_params(progress=_progress_recorder(ws_id))
            await run_in_threadpool(est.fit, X_train, y_train)
            if model == "nn":
                # The callback is not needed after training and cannot be pickled.
                est.set_params(progress=None)
            y_pred_train = est.predict(X_train)
            y_pred_test = est.predict(X_test)
        except Exception as e:
            ctx["train_error"] = friendly_error(e, "train")
            attach_error_recovery(ctx, "train", ws_id=ws_id)
            return templates.TemplateResponse("train.html", ctx)

        # Plots from an earlier model in this workspace would mislabel the report.
        for stale in (
            "residuals.png",
            "learning_curve.png",
            "parity.png",
            "confusion.png",
            "model_comparison.png",
            "shap_importance_default.png",
            "shap_importance_ascends.png",
            "shap_importance.png",
        ):
            (static_dir / "workspace" / ws_id / "train" / stale).unlink(missing_ok=True)

        if task == "r":

            def _metrics_reg(y_true, y_pred):
                r2 = r2_score(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                rmse = sqrt(mean_squared_error(y_true, y_pred))
                return {"R2": r2, "MAE": mae, "RMSE": rmse}

            ctx["metrics_train"] = _metrics_reg(y_train, y_pred_train)
            ctx["metrics_test"] = _metrics_reg(y_test, y_pred_test)
            ctx["metrics_baseline"] = _metrics_reg(
                y_test, baseline_predictions(y_train, len(y_test), "r")
            )
            ctx["metric_interpretation"] = interpret_regression_metrics(
                ctx["metrics_test"]
            )
            ctx["metric_help"] = {
                metric: get_metric_help(metric) for metric in ctx["metrics_test"]
            }
            ctx["metric_explanations"] = explain_metrics(
                ctx["metrics_test"], ctx["metrics_baseline"], target
            )
            ctx["plot_guidance"] = get_plot_guidance("regression")
            try:
                ctx["parity_img_url"] = _save_parity_plot(
                    static_dir,
                    ws_id,
                    y_train,
                    y_pred_train,
                    y_test,
                    y_pred_test,
                    ctx["metrics_train"],
                    ctx["metrics_test"],
                )
                ctx["residual_img_url"] = save_residual_plot(
                    static_dir, ws_id, y_train, y_pred_train, y_test, y_pred_test
                )
                ctx["parity_chart"] = parity_chart_data(
                    y_train, y_pred_train, y_test, y_pred_test, target
                )
            except Exception as e:
                ctx["train_error"] = friendly_error(e, "train")
                attach_error_recovery(ctx, "train", ws_id=ws_id)
        else:

            def _metrics_clf(y_true, y_pred, estm, X_eval):
                out = {
                    "Accuracy": accuracy_score(y_true, y_pred),
                    "Precision": precision_score(
                        y_true, y_pred, average="macro", zero_division=0
                    ),
                    "Recall": recall_score(
                        y_true, y_pred, average="macro", zero_division=0
                    ),
                    "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                }
                try:
                    classes = pd.Series(y_true).dropna().unique()
                    if len(classes) == 2 and hasattr(estm, "predict_proba"):
                        y_proba = estm.predict_proba(X_eval)
                        out["ROC_AUC"] = roc_auc_score(y_true, y_proba[:, 1])
                except Exception as exc:
                    logger.warning("ROC-AUC was skipped: %s", exc)
                return out

            ctx["metrics_train"] = _metrics_clf(y_train, y_pred_train, est, X_train)
            ctx["metrics_test"] = _metrics_clf(y_test, y_pred_test, est, X_test)
            ctx["metrics_baseline"] = _metrics_clf(
                y_test, baseline_predictions(y_train, len(y_test), "c"), None, X_test
            )
            ctx["metric_interpretation"] = interpret_classification_metrics(
                ctx["metrics_test"]
            )
            ctx["metric_help"] = {
                metric: get_metric_help(metric) for metric in ctx["metrics_test"]
            }
            ctx["metric_explanations"] = explain_metrics(
                ctx["metrics_test"], ctx["metrics_baseline"], target
            )
            ctx["plot_guidance"] = get_plot_guidance("classification")
            try:
                labels = sorted(pd.Series(y).dropna().unique().tolist())
                ctx["parity_img_url"] = _save_confusion_plot(
                    static_dir,
                    ws_id,
                    np.asarray(y_test),
                    np.asarray(y_pred_test),
                    labels,
                )
            except Exception as e:
                ctx["train_error"] = friendly_error(e, "train")
                attach_error_recovery(ctx, "train", ws_id=ws_id)

        ctx["nn_info"] = describe_ensemble(est)
        if ctx["nn_info"]:
            ctx["train_params"]["nn"] = advanced
            TRAIN_PROGRESS.pop(ws_id, None)

        last_train_max = 20
        if ws_id not in last_train and len(last_train) >= last_train_max:
            del last_train[next(iter(last_train))]
        last_train[ws_id] = {
            "estimator": est,
            "params": ctx["train_params"],
            "inputs": usable_inputs,
            "original_inputs": inputs,
            "target": target,
            "csv_path": csv_path,
            "metrics_train": ctx["metrics_train"],
            "metrics_test": ctx["metrics_test"],
            "metrics_baseline": ctx.get("metrics_baseline"),
            "class_counts": (
                {str(k): int(v) for k, v in y.value_counts(dropna=True).items()}
                if task == "c"
                else None
            ),
            "cv_summary": ctx.get("cv_summary"),
            "parity_img_url": ctx.get("parity_img_url"),
            # Everything the result panel shows, so other Train actions
            # (SHAP, learning curve) can re-render it unchanged.
            "display": {key: ctx[key] for key in RESULT_DISPLAY_KEYS if key in ctx},
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "seed": seed_val,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "stratify_col": target if stratify_vec is not None else None,
        }

        ctx["saved_runs"] = list_saved_runs()
        return templates.TemplateResponse("train.html", ctx)

    def _result_context(request: Request, ws_id: str) -> tuple[dict[str, Any], Any]:
        """Context for an action on the last trained model, with its result panel restored."""
        mf = load_manifest(ws_id) or {}
        ctx: dict[str, Any] = {
            "request": request,
            "ws_id": ws_id,
            "csv_path": mf.get("csv_path"),
            "all_columns": mf.get("columns", []),
            "selected": mf.get("selected", []),
            "inputs": mf.get("inputs", []),
            "target": mf.get("target"),
            "train_params": mf.get("train_params", {"task": mf.get("task", "r")}),
            "saved_runs": list_saved_runs(),
        }
        rec = last_train.get(ws_id)
        if rec:
            ctx.update(rec.get("display") or {})
            ctx["train_params"] = rec.get("params", ctx["train_params"])
        return ctx, rec

    @router.get("/train/progress")
    async def train_progress(ws_id: str) -> JSONResponse:
        """Loss so far for the network being trained (Advanced mode)."""
        return JSONResponse(TRAIN_PROGRESS.get(ws_id) or {"stage": "idle"})

    @router.post("/train/learning-curve", response_class=HTMLResponse)
    async def train_learning_curve(request: Request, ws_id: str = Form(...)) -> HTMLResponse:
        """Answer "would more experiments help?" for the last trained model."""
        ctx, rec = _result_context(request, ws_id)
        if not rec or rec.get("X_train") is None:
            ctx["train_error"] = "Train a model first, then check whether more experiments would help."
            return templates.TemplateResponse("understand.html", ctx)
        try:
            curve = learning_curve_summary(
                rec["estimator"],
                rec["X_train"],
                rec["y_train"],
                rec["params"].get("task", "r"),
                rec.get("seed", DEFAULT_SEED),
                flexible=str(rec["params"].get("model", "")).lower() in FLEXIBLE_MODELS,
            )
            ctx["learning_curve_url"] = save_learning_curve_plot(static_dir, ws_id, curve)
            ctx["learning_curve_advice"] = curve["advice"]
            rec.setdefault("display", {}).update(
                {
                    "learning_curve_url": ctx["learning_curve_url"],
                    "learning_curve_advice": curve["advice"],
                }
            )
        except Exception as e:
            ctx["train_error"] = f"Learning curve failed: {friendly_error(e, 'train')}"
            ctx["error_section"] = "more"
        return templates.TemplateResponse("understand.html", ctx)

    @router.post("/train/compare", response_class=HTMLResponse)
    async def train_compare(request: Request, ws_id: str = Form(...)) -> HTMLResponse:
        """Train every lineup model on the same split as the last model."""
        ctx, rec = _result_context(request, ws_id)
        if not rec or rec.get("X_test") is None:
            ctx["train_error"] = "Train a model first; the comparison reuses its train/test split."
            return templates.TemplateResponse("understand.html", ctx)
        try:
            result = compare_models(
                rec["X_train"],
                rec["y_train"],
                rec["X_test"],
                rec["y_test"],
                rec["params"].get("task", "r"),
                seed=rec.get("seed", DEFAULT_SEED),
            )
            comparison = {
                "primary": result["primary"],
                "rows": result["rows"],
                "baseline": result["baseline"],
                "advice": comparison_advice(result),
                "img_url": save_comparison_plot(static_dir, ws_id, result),
                "current": rec["params"].get("model"),
            }
            ctx["comparison"] = comparison
            rec.setdefault("display", {})["comparison"] = comparison
        except Exception as e:
            ctx["train_error"] = f"Model comparison failed: {friendly_error(e, 'train')}"
            ctx["error_section"] = "compare"
        return templates.TemplateResponse("understand.html", ctx)

    return router
