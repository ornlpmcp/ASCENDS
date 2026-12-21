"""Saved-run and report routes for the ASCENDS FastAPI GUI.

Purpose: save/delete runs and serve reports within the configured runs directory.
Created: pre-existing; original date unknown. Header/update: 2026-12-21.
Authoring agent/model: Codex; exact runtime identifier unavailable.
Rationale: apply the existing safe run resolver to report requests.
Inputs: GUI requests, trained records, workspace callbacks, and saved-run files.
Outputs: HTTP responses and saved-run artifacts; invalid report paths return 404.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

import pandas as pd
from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from joblib import dump

from ascends.utils.csv_io import read_user_csv
from ascends.core.plan import input_ranges, integer_inputs
from ascends.core.explain import importance_table_rows
from ascends.core.interpret import explain_metrics, insight_level, interpret_run, overall_verdict
from ascends.utils.validation import task_code
from ascends.gui_interpretation import format_cv_summary, get_metric_help, get_plot_guidance

logger = logging.getLogger("ascends.gui")


def _safe_run_dir(runs_dir: Path, run_name: str) -> Path:
    """Resolve a run directory while preventing traversal outside runs_dir."""
    if not run_name or "/" in run_name or "\\" in run_name or run_name in {".", ".."}:
        raise ValueError("Invalid run name.")
    root = runs_dir.resolve()
    target = (runs_dir / run_name).resolve()
    if target.parent != root:
        raise ValueError("Invalid run name.")
    return target


def delete_saved_run_confirmation(runs_dir: Path, run_name: str) -> dict[str, str]:
    """Return confirmation context for a saved-run delete request."""
    target_dir = _safe_run_dir(runs_dir, run_name)
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Run not found: {run_name}")
    return {
        "run_name": run_name,
        "message": f"Delete saved model '{run_name}'? This cannot be undone.",
    }


def delete_saved_run(runs_dir: Path, run_name: str) -> str:
    """Delete a saved run after confirmation."""
    target_dir = _safe_run_dir(runs_dir, run_name)
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Run not found: {run_name}")
    shutil.rmtree(target_dir)
    return f"Deleted run: {run_name}"


def _build_run_manifest(
    rec: dict[str, Any], run_name: str, ws_id: str
) -> dict[str, Any]:
    """Build the shared schema used by GUI and CLI saved-run consumers."""
    params = rec.get("params", {})
    inputs = list(rec.get("inputs", []))
    test_size = params.get("test_size", 0.2)
    random_state = params.get("seed")
    x_train = rec.get("X_train")
    ranges = input_ranges(x_train) if x_train is not None else {}
    whole = integer_inputs(x_train) if x_train is not None else []
    return {
        "schema_version": 2,
        "artifact_type": "estimator-only",
        "name": run_name,
        "created_at": rec["timestamp"],
        "task": params.get("task", "r"),
        "model": params.get("model"),
        "seed": random_state,
        "random_state": random_state,
        "test_size": test_size,
        "inputs": inputs,
        "features": inputs,
        "target": rec.get("target"),
        "csv_path": rec.get("csv_path"),
        "ws_id": ws_id,
        # Plan next warns when a candidate falls outside these (P3-04).
        "input_ranges": ranges,
        "integer_inputs": whole,
        "split": {
            "method": "random",
            "test_size": test_size,
            "stratify_col": rec.get("stratify_col"),
        },
    }


def _train_context(
    request: Request,
    ws_id: str | None,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    return {
        "request": request,
        "ws_id": ws_id,
        "csv_path": manifest.get("csv_path"),
        "all_columns": manifest.get("columns", []),
        "selected": manifest.get("selected", []),
        "inputs": manifest.get("inputs", []),
        "target": manifest.get("target"),
    }


def _render_report_html(
    *,
    templates: Jinja2Templates,
    static_dir: Path,
    ws_dir: Callable[[str], Path],
    run_name: str,
    rec: dict[str, Any],
    ws_id: str,
    out_dir: Optional[Path] = None,
) -> str:
    """Render report.html from a LAST_TRAIN record and return HTML string."""
    task = task_code(rec["params"].get("task"), default="r")
    task_label = "Classification" if task == "c" else "Regression"
    train_metrics = dict(rec.get("metrics_train") or {})
    test_metrics = dict(rec.get("metrics_test") or {})
    inputs = rec.get("inputs", [])
    target = rec.get("target", "")
    n_train = rec.get("n_train") or 0
    n_test = rec.get("n_test") or 0
    metric_keys = list(dict.fromkeys(list(train_metrics.keys()) + list(test_metrics.keys())))
    cv_summary = rec.get("cv_summary")
    cv_summary_text = format_cv_summary(cv_summary) if cv_summary else None
    metric_help = {metric: get_metric_help(metric) for metric in metric_keys}
    plot_guidance = get_plot_guidance("classification" if task == "c" else "regression")

    importance_rows = []
    importance_df = None
    shap_csv = ws_dir(ws_id) / "train" / "shap_importance.csv"
    if shap_csv.exists():
        try:
            importance_df = pd.read_csv(shap_csv)
            importance_rows = importance_table_rows(importance_df, top_n=15)
        except Exception as exc:
            logger.warning("Could not read SHAP importance %s: %s", shap_csv, exc)

    target_values = None
    if task in ("r", "regression"):
        try:
            csv_path = rec.get("csv_path")
            if csv_path:
                df_tmp = read_user_csv(csv_path, usecols=[target])
                target_values = df_tmp[target].dropna().tolist()
        except Exception as exc:
            logger.warning("Could not read target values for the report: %s", exc)

    baseline_metrics = dict(rec.get("metrics_baseline") or {})
    raw_insights = interpret_run(
        task=task,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        n_train=n_train,
        n_test=n_test,
        target_values=target_values,
        class_counts=rec.get("class_counts"),
        importance_df=importance_df,
        cv_summary=cv_summary,
        model_kind=rec["params"].get("model"),
        baseline_metrics=baseline_metrics,
    )

    insights = [{"text": text, "level": insight_level(text)} for text in raw_insights]

    plot_files = []
    if out_dir is not None:
        for fname, label in [
            ("parity.png", "Parity Plot"),
            ("residuals.png", "Residuals"),
            ("learning_curve.png", "Learning Curve"),
            ("confusion.png", "Confusion Matrix"),
            ("shap_importance.png", "Feature Importance"),
        ]:
            if (out_dir / fname).exists():
                plot_files.append({"src": fname, "label": label})
    else:
        ws_train_dir = static_dir / "workspace" / ws_id / "train"
        for fname, label, url_name in [
            ("parity.png", "Parity Plot", "parity.png"),
            ("residuals.png", "Residuals", "residuals.png"),
            ("learning_curve.png", "Learning Curve", "learning_curve.png"),
            ("confusion.png", "Confusion Matrix", "confusion.png"),
            ("shap_importance_ascends.png", "Feature Importance", "shap_importance_ascends.png"),
        ]:
            if (ws_train_dir / fname).exists():
                plot_files.append({"src": f"/static/workspace/{ws_id}/train/{url_name}", "label": label})

    return templates.get_template("report.html").render(
        run_name=run_name,
        task_label=task_label,
        model=rec["params"].get("model", ""),
        target=target,
        created_at=rec.get("timestamp", ""),
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        baseline_metrics=baseline_metrics,
        baseline_label=(
            "Always predict the most common class" if task == "c" else "Always predict the training mean"
        ),
        metric_keys=metric_keys,
        metric_help=metric_help,
        verdict=overall_verdict(task, test_metrics),
        metric_explanations=explain_metrics(test_metrics, baseline_metrics, target),
        cv_summary_text=cv_summary_text,
        n_train=n_train,
        n_test=n_test,
        insights=insights,
        plot_files=plot_files,
        plot_guidance=plot_guidance,
        importance_rows=importance_rows,
        inputs=inputs,
        test_size=rec["params"].get("test_size", ""),
        seed=rec["params"].get("seed", ""),
    )


def _generate_report(
    *,
    templates: Jinja2Templates,
    static_dir: Path,
    ws_dir: Callable[[str], Path],
    run_name: str,
    out_dir: Path,
    rec: dict[str, Any],
    ws_id: str,
) -> None:
    rec_saved = dict(rec)
    html = _render_report_html(
        templates=templates,
        static_dir=static_dir,
        ws_dir=ws_dir,
        run_name=run_name,
        rec=rec_saved,
        ws_id=ws_id,
        out_dir=out_dir,
    )
    (out_dir / "report.html").write_text(html, encoding="utf-8")


def create_saved_run_router(
    *,
    templates: Jinja2Templates,
    runs_dir: Path,
    static_dir: Path,
    ws_dir: Callable[[str], Path],
    load_manifest: Callable[[str], dict[str, Any]],
    list_saved_runs: Callable[[], list[dict[str, Any]]],
    unique_run_name: Callable[[str], str],
    last_train: dict[str, Any],
) -> APIRouter:
    """Create routes for saving, deleting, and reporting model runs."""
    router = APIRouter()

    @router.post("/train/save", response_class=HTMLResponse)
    async def train_save(
        request: Request,
        ws_id: str = Form(...),
        save_name: Optional[str] = Form(None),
    ) -> HTMLResponse:
        ctx = _train_context(request, ws_id, load_manifest(ws_id) or {})
        rec = last_train.get(ws_id)
        if not rec:
            ctx["train_error"] = "No trained model available to save. Please Train first."
            ctx["saved_runs"] = list_saved_runs()
            return templates.TemplateResponse("train.html", ctx)

        base = save_name or (rec["params"].get("model", "model") + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        run_name = unique_run_name(base)
        out_dir = runs_dir / run_name

        try:
            dump(rec["estimator"], out_dir / "model.joblib")
        except Exception as e:
            ctx["train_error"] = f"Failed to save model: {e}"
            shutil.rmtree(out_dir, ignore_errors=True)
            ctx["saved_runs"] = list_saved_runs()
            return templates.TemplateResponse("train.html", ctx)

        try:
            train_metrics = dict(rec.get("metrics_train", {}))
            test_metrics = dict(rec.get("metrics_test", {}))
            metrics_df = pd.DataFrame(
                [
                    {"split": "Train", **train_metrics},
                    {"split": "Test", **test_metrics},
                ]
                + (
                    [{"split": "Baseline", **rec["metrics_baseline"]}]
                    if rec.get("metrics_baseline")
                    else []
                )
            )
            metrics_df.to_csv(out_dir / "metrics.csv", index=False)
        except Exception as e:
            ctx["train_error"] = f"Failed to write metrics.csv: {e}"
            shutil.rmtree(out_dir, ignore_errors=True)
            ctx["saved_runs"] = list_saved_runs()
            return templates.TemplateResponse("train.html", ctx)

        manifest = _build_run_manifest(rec, run_name=run_name, ws_id=ws_id)
        try:
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        except Exception as e:
            ctx["train_error"] = f"Failed to write manifest.json: {e}"
            shutil.rmtree(out_dir, ignore_errors=True)
            ctx["saved_runs"] = list_saved_runs()
            return templates.TemplateResponse("train.html", ctx)

        try:
            ws_train_dir = static_dir / "workspace" / ws_id / "train"
            parity_img = ws_train_dir / "parity.png"
            confusion_img = ws_train_dir / "confusion.png"
            shap_img = ws_train_dir / "shap_importance_ascends.png"
            if parity_img.exists():
                shutil.copyfile(parity_img, out_dir / "parity.png")
            if confusion_img.exists():
                shutil.copyfile(confusion_img, out_dir / "confusion.png")
            for extra in ("residuals.png", "learning_curve.png"):
                if (ws_train_dir / extra).exists():
                    shutil.copyfile(ws_train_dir / extra, out_dir / extra)
            if shap_img.exists():
                shutil.copyfile(shap_img, out_dir / "shap_importance.png")
        except Exception as exc:
            logger.warning("Could not copy plots into the saved run: %s", exc)

        try:
            _generate_report(
                templates=templates,
                static_dir=static_dir,
                ws_dir=ws_dir,
                run_name=run_name,
                out_dir=out_dir,
                rec=rec,
                ws_id=ws_id,
            )
        except Exception as e:
            logger.warning("Report generation failed for %s: %s", run_name, e)

        ctx["save_ok"] = f"Saved run: {run_name}"
        ctx["saved_runs"] = list_saved_runs()
        return templates.TemplateResponse("train.html", ctx)

    @router.get("/train/report", response_class=HTMLResponse)
    async def train_report_preview(request: Request, ws_id: str = Query(...)) -> HTMLResponse:
        """Render a live report from LAST_TRAIN without requiring Save."""
        rec = last_train.get(ws_id)
        if not rec:
            return HTMLResponse(content="No trained model found. Please train a model first.", status_code=404)
        return HTMLResponse(
            content=_render_report_html(
                templates=templates,
                static_dir=static_dir,
                ws_dir=ws_dir,
                run_name="(unsaved)",
                rec=rec,
                ws_id=ws_id,
            )
        )

    @router.get("/runs/{run_name}/report.html", response_class=HTMLResponse)
    async def serve_report(run_name: str) -> HTMLResponse:
        """Serve the saved report.html for a run."""
        try:
            run_dir = _safe_run_dir(runs_dir, run_name)
            report_path = (run_dir / "report.html").resolve()
            if report_path.parent != run_dir or not report_path.is_file():
                return HTMLResponse(content="Report not found.", status_code=404)
            content = report_path.read_text(encoding="utf-8")
        except (ValueError, OSError, RuntimeError):
            return HTMLResponse(content="Report not found.", status_code=404)
        return HTMLResponse(content=content)

    @router.post("/train/delete", response_class=HTMLResponse)
    async def train_delete(
        request: Request,
        run_name: str = Form(...),
        ws_id: Optional[str] = Form(None),
    ) -> HTMLResponse:
        try:
            confirmation = delete_saved_run_confirmation(runs_dir, run_name)
        except ValueError as e:
            return PlainTextResponse(str(e), status_code=400)
        except FileNotFoundError as e:
            ctx = _train_context(request, ws_id, load_manifest(ws_id) if ws_id else {})
            ctx["train_error"] = str(e)
            ctx["saved_runs"] = list_saved_runs()
            return templates.TemplateResponse("train.html", ctx)

        ctx = _train_context(request, ws_id, load_manifest(ws_id) if ws_id else {})
        ctx["delete_confirm"] = confirmation
        ctx["saved_runs"] = list_saved_runs()
        return templates.TemplateResponse("train.html", ctx)

    @router.post("/train/delete/confirm", response_class=HTMLResponse)
    async def train_delete_confirm(
        request: Request,
        run_name: str = Form(...),
        ws_id: Optional[str] = Form(None),
    ) -> HTMLResponse:
        ctx = _train_context(request, ws_id, load_manifest(ws_id) if ws_id else {})
        try:
            message = delete_saved_run(runs_dir, run_name)
            ctx["save_ok"] = message
        except ValueError as e:
            return PlainTextResponse(str(e), status_code=400)
        except Exception as e:
            ctx["train_error"] = f"Failed to delete run {run_name}: {e}"

        if ws_id:
            return RedirectResponse(url=f"/train?ws_id={quote(ws_id)}", status_code=303)

        ctx["saved_runs"] = list_saved_runs()
        return templates.TemplateResponse("train.html", ctx)

    return router
