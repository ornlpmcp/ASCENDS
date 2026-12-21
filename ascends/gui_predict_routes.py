"""Purpose: prediction and candidate-planning routes for the ASCENDS GUI.
Created: pre-existing; original authorship/date unknown. Updated: 2026-12-21.
Authoring agent/model: Codex update; exact runtime model identifier unavailable.
Rationale: restore training feature names after case-insensitive input matching.
Inputs: uploaded CSVs, saved manifests/models, candidate-generation forms.
Outputs: prediction views/CSVs and planning summaries within saved-run directories.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

import pandas as pd
from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from joblib import load

from ascends.utils.csv_io import read_user_csv
from ascends.core.data import (
    NON_ASCII_COLUMN_MESSAGE,
    compare_prediction_columns,
    prediction_column_notices,
    warn_non_ascii_columns,
)
from ascends.core.plan import (
    MAX_GENERATED,
    NO_SPREAD_NOTE,
    RANKING_GUIDE,
    generate_candidates,
    input_ranges,
    plan_table,
)
from ascends.core.predict import prepare_prediction_frame
from ascends.gui_messages import (
    append_notice,
    attach_error_recovery,
    friendly_error,
    rows_removed_message,
)


def _safe_run_dir(runs_dir: Path, run_name: str) -> Path:
    """Resolve a prediction run directory while preventing traversal outside runs_dir."""
    if not run_name or "/" in run_name or "\\" in run_name or run_name in {".", ".."}:
        raise ValueError("Invalid run name.")
    root = runs_dir.resolve()
    target = (runs_dir / run_name).resolve()
    if target.parent != root:
        raise ValueError("Invalid run name.")
    return target


def _safe_predictions_dir(run_dir: Path) -> Path:
    """Resolve a run's predictions directory while keeping it inside that run."""
    predictions_dir = (run_dir / "predictions").resolve()
    if predictions_dir.parent != run_dir:
        raise ValueError("Invalid predictions directory.")
    return predictions_dir


PREVIEW_ROWS = 15
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
DEMO_RUN = "fatigue_demo"
DEMO_CANDIDATES = "fatigue_inputs_sample50.csv"


def _train_demo_model(run_dir: Path) -> None:
    """Random forest on the fatigue data, saved like any other run."""
    from ascends.core.train import train_model

    train_model(
        csv_path=str(EXAMPLES_DIR / "fatigue.csv"),
        target="Fatigue",
        task="r",
        model="rf",
        out_dir=str(run_dir),
    )


def _fmt(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.4g}"
    return value


def _legacy_ranges(manifest: dict[str, Any], inputs: list[str]) -> dict[str, list[float]]:
    """Ranges for runs saved before input_ranges existed: read the training CSV if present."""
    csv_path = manifest.get("csv_path")
    if not csv_path or not Path(csv_path).is_file() or not inputs:
        return {}
    try:
        return input_ranges(read_user_csv(csv_path, usecols=lambda c: c in set(inputs)))
    except Exception:
        return {}


def _add_plan_context(
    ctx: dict[str, Any],
    plan: dict[str, Any],
    task: str,
    ranges: dict[str, list[float]],
    target: Optional[str],
) -> None:
    """What Plan next says above the table."""
    frame = plan["frame"]
    ctx["plan_task"] = task
    ctx["plan_spread_method"] = plan.get("spread_method")
    ctx["plan_no_spread_note"] = None if plan.get("spread_method") else NO_SPREAD_NOTE
    ctx["plan_has_ranges"] = bool(ranges)
    ctx["plan_n_outside"] = plan.get("n_outside", 0)
    ctx["plan_proba_cols"] = plan.get("proba_cols")
    if task == "c":
        ctx["plan_sort_col"] = None
        return
    picks = []
    for col in plan["rank_cols"]:
        kind = col.removeprefix("rank_")
        top = frame.nsmallest(3, col)
        picks.append(
            {
                "kind": kind,
                "title": {"exploit": "Exploit", "explore": "Explore", "balance": "Balance"}[kind],
                "guide": RANKING_GUIDE[kind],
                "rows": [int(i) + 1 for i in top.index],
                "values": [float(v) for v in top[plan["pred_col"]]],
            }
        )
    ctx["plan_picks"] = picks
    ctx["plan_pred_col"] = plan["pred_col"]
    ctx["plan_sort_col"] = "rank_balance" if "rank_balance" in plan["rank_cols"] else "rank_exploit"


def _plan_chart(
    plan: dict[str, Any], X: pd.DataFrame, target: Optional[str], goal: str
) -> Optional[dict[str, Any]]:
    """Prediction vs. uncertainty for every candidate (regression with spread only)."""
    frame = plan["frame"]
    std_col = f"{plan['pred_col']}_std"
    if std_col not in frame.columns:
        return None
    outside = frame.get("outside_training_range")
    return {
        "target": target or "prediction",
        "goal": goal,
        "pred": [float(v) for v in frame[plan["pred_col"]]],
        "std": [float(v) for v in frame[std_col]],
        "row": [int(i) + 1 for i in X.index],
        "outside": [bool(v) for v in outside] if outside is not None else [False] * len(frame),
        "balance": [int(v) for v in frame["rank_balance"]],
    }


async def _ws_id(request: Request) -> Optional[str]:
    """Workspace id carried through Plan next, so the mission panel stays."""
    if request is None or not hasattr(request, "query_params"):
        return None
    ws = request.query_params.get("ws_id")
    if not ws and request.method == "POST":
        ws = (await request.form()).get("ws_id")
    ws = str(ws or "")
    return ws if ws.isalnum() else None


def create_predict_router(
    *,
    templates: Jinja2Templates,
    runs_dir: Path,
    list_saved_runs: Callable[[], list[dict[str, Any]]],
    slugify_name: Callable[[str], str],
    workspace_target: Optional[Callable[[str], Optional[str]]] = None,
) -> APIRouter:
    """Create routes for prediction page, prediction run, and CSV download."""
    router = APIRouter()

    def _add_non_ascii_notice(ctx: dict[str, Any], columns) -> None:
        columns_with_non_ascii = warn_non_ascii_columns(columns)
        if columns_with_non_ascii:
            append_notice(
                ctx,
                f"{NON_ASCII_COLUMN_MESSAGE} Columns: {', '.join(columns_with_non_ascii)}",
                level="warning",
            )

    def _score(
        ctx: dict[str, Any],
        run_dir: Path,
        run_name: str,
        manifest: dict[str, Any],
        df: pd.DataFrame,
        filename: Optional[str],
    ) -> HTMLResponse:
        """Validate columns, predict, rank, save the CSV, and render Plan next."""
        inputs: list[str] = manifest.get("inputs", []) or []
        features: list[str] = manifest.get("features", []) or []
        target: Optional[str] = manifest.get("target") or None
        comparison = compare_prediction_columns(list(df.columns), list(inputs), target)
        missing: list[str] = comparison["missing"]
        mapping: dict[str, str] = {feature: feature for feature in inputs if feature in df.columns}
        mapping.update({expected: found for expected, found in comparison["case_matched"]})
        if not missing:
            for message in prediction_column_notices(comparison):
                append_notice(ctx, message, level="info")

        if missing:
            ctx["predict_errors"] = [
                "Missing required feature(s) in CSV (case-insensitive match failed): "
                + ", ".join(missing)
            ]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        try:
            encoded_schema = bool(features) and (
                not inputs or set(features) != set(inputs)
            )
            if encoded_schema:
                renamed = df.rename(
                    columns={actual: expected for expected, actual in mapping.items()}
                )
                df_aligned = prepare_prediction_frame(renamed, manifest)
                output_rows = df.copy()
            else:
                aligned_cols = [mapping[feature] for feature in inputs]
                df_aligned = df[aligned_cols].copy()
                df_aligned.columns = inputs
                for column in df_aligned.columns:
                    df_aligned[column] = pd.to_numeric(
                        df_aligned[column], errors="coerce"
                    )
                output_rows = df_aligned
        except ValueError as e:
            ctx["predict_errors"] = [str(e)]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        rows_read = len(df_aligned)
        df_used = df_aligned.dropna(axis=0, how="any")
        rows_used = len(df_used)
        dropped = rows_read - rows_used
        if dropped > 0:
            append_notice(ctx, rows_removed_message(dropped), level="info")

        if rows_used == 0:
            ctx["predict_errors"] = [
                f"All {rows_read} rows contained NA/invalid values in required inputs; nothing to predict."
            ]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        model_path = run_dir / "model.joblib"
        if not model_path.exists():
            ctx["predict_errors"] = [f"Run '{run_name}' is missing model.joblib."]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)
        try:
            est = load(model_path)
        except Exception as e:
            ctx["predict_errors"] = [friendly_error(e, "predict")]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        task = "c" if str(manifest.get("task", "r")).lower().startswith("c") else "r"
        ranges = manifest.get("input_ranges") or _legacy_ranges(manifest, inputs)
        try:
            plan = plan_table(
                output_rows.loc[df_used.index],
                df_used,
                est,
                target,
                task,
                ranges=ranges,
                goal=ctx["goal"],
            )
        except Exception as e:
            ctx["predict_errors"] = [friendly_error(e, "predict")]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        result_df = plan["frame"]
        result_df.insert(0, "data_row", df_used.index + 1)
        _add_plan_context(ctx, plan, task, ranges, target)

        try:
            pred_dir = _safe_predictions_dir(run_dir)
            pred_dir.mkdir(parents=True, exist_ok=True)
        except ValueError as e:
            ctx["predict_errors"] = [str(e)]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx, status_code=400)
        try:
            stem = Path(filename).stem if filename else "input"
        except Exception:
            stem = "input"
        safe_stem = slugify_name(stem) or "input"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = f"{safe_stem}_{ts}_pred.csv"
        out_path = (pred_dir / out_name).resolve()
        if out_path.parent != pred_dir:
            ctx["predict_errors"] = ["Invalid prediction filename."]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx, status_code=400)
        try:
            result_df.to_csv(out_path, index=False)
        except Exception as e:
            ctx["predict_errors"] = [friendly_error(e, "predict")]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        sort_col = ctx.get("plan_sort_col")
        preview_df = result_df.sort_values(sort_col) if sort_col else result_df
        preview = preview_df.head(PREVIEW_ROWS).astype(object).where(
            pd.notnull(preview_df.head(PREVIEW_ROWS)), None
        )
        ctx["predict_preview_headers"] = list(preview.columns)
        ctx["predict_preview_rows"] = [
            [_fmt(v) for v in row] for row in preview.values.tolist()
        ]
        ctx["predict_preview_total"] = len(result_df)
        ctx["plan_chart"] = _plan_chart(plan, df_used, target, ctx["goal"])

        ctx["rows_read"] = rows_read
        ctx["rows_used"] = rows_used
        ctx["rows_dropped"] = dropped
        ctx["saved_relpath"] = f"runs/{run_name}/predictions/{out_name}"
        ctx["predict_summary"] = None
        ctx["download_csv_url"] = (
            f"/predict/download?run={quote(run_name)}&file={quote(out_name)}"
        )
        ctx["predict_errors"] = None
        return templates.TemplateResponse("predict.html", ctx)


    @router.get("/predict", response_class=HTMLResponse)
    async def predict_page(request: Request, run: Optional[str] = None) -> HTMLResponse:
        """Render Predict tab with saved runs and optional preselected run."""
        selected_run = run or request.query_params.get("run")
        saved_runs = list_saved_runs()
        ws = await _ws_id(request)
        target = workspace_target(ws) if (ws and workspace_target) else None
        if not selected_run and saved_runs:
            # Start from the newest saved model, but only one that predicts this
            # workspace's target: a model for another dataset would mislead.
            matching = [r for r in saved_runs if not target or r.get("target") == target]
            selected_run = _most_recent_run(matching)
        ctx: dict[str, Any] = {
            "request": request,
            "ws_id": ws,
            "saved_runs": saved_runs,
            "selected_run": selected_run,
            "unsaved_target": target if (target and not selected_run) else None,
        }
        _add_generator_context(ctx, selected_run)
        return templates.TemplateResponse("predict.html", ctx)

    def _most_recent_run(saved_runs: list[dict[str, Any]]) -> Optional[str]:
        def saved_at(item: dict[str, Any]) -> float:
            path = runs_dir / str(item.get("name", ""))
            manifest = path / "manifest.json"
            try:
                return (manifest if manifest.exists() else path).stat().st_mtime
            except OSError:
                return 0.0

        newest = max(saved_runs, key=saved_at, default=None)
        return newest.get("name") if newest else None

    def _load_run(run_name: str) -> tuple[Path, dict[str, Any]]:
        run_dir = _safe_run_dir(runs_dir, run_name)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        return run_dir, manifest

    def _add_generator_context(ctx: dict[str, Any], run_name: Optional[str]) -> None:
        """Per-input low/high fields for P3-06, prefilled with the training range."""
        if not run_name:
            return
        try:
            _, manifest = _load_run(run_name)
        except Exception:
            return
        inputs = manifest.get("inputs") or []
        ranges = manifest.get("input_ranges") or _legacy_ranges(manifest, inputs)
        if not inputs or any(name not in ranges for name in inputs):
            ctx["gen_unavailable"] = (
                "Generating candidates needs numeric inputs with a recorded training range. "
                "Upload a CSV for this model instead."
            )
            return
        whole = set(manifest.get("integer_inputs") or [])
        ctx["gen_inputs"] = [
            {"name": name, "low": ranges[name][0], "high": ranges[name][1], "integer": name in whole}
            for name in inputs
        ]
        ctx["gen_max"] = MAX_GENERATED

    @router.post("/predict/generate", response_class=HTMLResponse)
    async def predict_generate(request: Request) -> HTMLResponse:
        """Score candidates generated inside ranges the user set (P3-06)."""
        form = await request.form()
        run_name = str(form.get("run_name") or "")
        method = "grid" if form.get("method") == "grid" else "lhs"
        goal = "min" if form.get("goal") == "min" else "max"
        ctx: dict[str, Any] = {
            "request": request,
            "ws_id": await _ws_id(request),
            "saved_runs": list_saved_runs(),
            "selected_run": run_name,
            "goal": goal,
            "gen_method": method,
        }
        try:
            n = int(form.get("n") or 200)
            run_dir, manifest = _load_run(run_name)
            _add_generator_context(ctx, run_name)
            if not ctx.get("gen_inputs"):
                raise ValueError(ctx.get("gen_unavailable") or "Choose a saved model first.")
            chosen: dict[str, tuple[float, float]] = {}
            for item in ctx["gen_inputs"]:
                low = float(form.get(f"low__{item['name']}", item["low"]))
                high = float(form.get(f"high__{item['name']}", item["high"]))
                if high < low:
                    raise ValueError(f"{item['name']}: high ({high:g}) is below low ({low:g}).")
                chosen[item["name"]] = (low, high)
                item["low"], item["high"] = low, high
            df = generate_candidates(
                chosen,
                n=n,
                method=method,
                seed=int(manifest.get("random_state") or 0),
                integer=[i["name"] for i in ctx["gen_inputs"] if i["integer"]],
            )
        except Exception as e:
            ctx["predict_errors"] = [friendly_error(e, "predict") if not isinstance(e, ValueError) else str(e)]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)
        ctx["gen_n"] = n
        append_notice(
            ctx,
            f"Generated {len(df)} candidate rows ({'grid' if method == 'grid' else 'Latin hypercube'}).",
            level="info",
        )
        return _score(ctx, run_dir, run_name, manifest, df, f"generated_{method}")

    @router.post("/predict/run", response_class=HTMLResponse)
    async def predict_run(
        request: Request,
        run_name: str = Form(...),
        csvfile: UploadFile = File(...),
        goal: str = Form("max"),
    ) -> HTMLResponse:
        """Schema validation, prediction, CSV save, and preview for uploaded features."""
        errors: list[str] = []
        ctx: dict[str, Any] = {
            "request": request,
            "ws_id": await _ws_id(request),
            "saved_runs": list_saved_runs(),
            "selected_run": run_name,
            "predict_summary": None,
            "predict_preview_headers": None,
            "predict_preview_rows": None,
            "download_csv_url": None,
            "download_xlsx_url": None,
            "goal": "min" if goal == "min" else "max",
        }

        if not run_name:
            errors.append("Please select a saved model (run).")
        if not csvfile or not csvfile.filename:
            errors.append("Please upload a CSV file.")
        if errors:
            ctx["predict_errors"] = errors
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        try:
            run_dir = _safe_run_dir(runs_dir, run_name)
        except ValueError as e:
            ctx["predict_errors"] = [str(e)]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx, status_code=400)

        man_path = run_dir / "manifest.json"
        if not man_path.exists():
            ctx["predict_errors"] = [f"Run '{run_name}' is missing manifest.json."]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
        except Exception as e:
            ctx["predict_errors"] = [friendly_error(e, "predict")]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        inputs: list[str] = manifest.get("inputs", []) or []
        features: list[str] = manifest.get("features", []) or []
        if not inputs and not features:
            ctx["predict_errors"] = [
                f"Run '{run_name}' has no recorded input features in manifest.json."
            ]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        try:
            raw = await csvfile.read()
            df = read_user_csv(raw)
        except Exception as e:
            ctx["predict_errors"] = [friendly_error(e, "predict")]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)
        _add_non_ascii_notice(ctx, df.columns)

        if df.empty:
            ctx["predict_errors"] = ["Uploaded CSV is empty."]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)

        _add_generator_context(ctx, run_name)
        return _score(ctx, run_dir, run_name, manifest, df, csvfile.filename)

    @router.post("/predict/demo", response_class=HTMLResponse)
    async def predict_demo(request: Request) -> HTMLResponse:
        """Worked example (P3-03): fatigue model scores 50 untested steels."""
        ctx: dict[str, Any] = {
            "request": request,
            "ws_id": await _ws_id(request),
            "saved_runs": list_saved_runs(),
            "selected_run": DEMO_RUN,
            "goal": "max",
            "plan_demo": True,
        }
        run_dir = _safe_run_dir(runs_dir, DEMO_RUN)
        try:
            if not (run_dir / "model.joblib").exists():
                await run_in_threadpool(_train_demo_model, run_dir)
                ctx["saved_runs"] = list_saved_runs()
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            df = pd.read_csv(EXAMPLES_DIR / DEMO_CANDIDATES)
        except Exception as e:
            ctx["predict_errors"] = [friendly_error(e, "predict")]
            attach_error_recovery(ctx, "predict")
            return templates.TemplateResponse("predict.html", ctx)
        _add_generator_context(ctx, DEMO_RUN)
        return _score(ctx, run_dir, DEMO_RUN, manifest, df, DEMO_CANDIDATES)

    @router.get("/predict/download")
    async def predict_download(
        run: str = Query(..., description="Saved run name"),
        file: str = Query(
            ..., description="Predictions filename in the run's predictions directory"
        ),
    ):
        """Serve a predictions CSV from runs/<run>/predictions/<file>."""
        try:
            pred_dir = _safe_predictions_dir(_safe_run_dir(runs_dir, run))
        except ValueError:
            return HTMLResponse(status_code=404, content="Not found")
        file_path = (pred_dir / file).resolve()
        try:
            file_path.relative_to(pred_dir)
        except ValueError:
            return HTMLResponse(status_code=404, content="Not found")
        if not file_path.is_file():
            return HTMLResponse(status_code=404, content="Not found")
        return FileResponse(file_path, media_type="text/csv", filename=file)

    return router
