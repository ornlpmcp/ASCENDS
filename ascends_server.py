"""Purpose: serve the ASCENDS GUI and workspace manifests.
Created: pre-existing; original date unknown. Header/update: 2026-12-21.
Authoring agent/model: Codex; exact runtime identifier unavailable.
Rationale: enforce a shared workspace boundary for manifest reads and writes.
Inputs: GUI HTTP requests, workspace identifiers, and local application files.
Outputs: HTTP responses and workspace artifacts; invalid paths raise ValueError.
"""

from __future__ import annotations

import logging
import re
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
import json
from typing import Optional, Dict, Any
from fastapi import Form, Request
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, PlainTextResponse
import pandas as pd
from urllib.parse import quote

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dataclasses import asdict
from ascends.utils.csv_io import read_user_csv
from ascends.core.missions import get_mission, missions_for_display
from ascends.core.datacards import load_card, list_cards
from ascends.core.nn_ensemble import mlx_available
from ascends.gui_correlation_routes import create_correlation_router
from ascends.gui_predict_routes import create_predict_router
from ascends.gui_run_registry import (
    RUNS_DIR,
    list_saved_runs as _list_saved_runs,
    slugify_name as _slugify_name,
    unique_run_name as _unique_run_name,
)
from ascends.gui_shap_routes import create_shap_router
from ascends.gui_saved_run_routes import create_saved_run_router
from ascends.gui_train_select_routes import create_train_select_router
from ascends.gui_train_run_routes import create_train_run_router
from ascends.core.data import diagnose_dataset
from ascends.core.models import lineup_for_display
from ascends.gui_workflow import build_workflow_steps, create_sample_workspace

logger = logging.getLogger("ascends.gui")

try:
    APP_VERSION = package_version("ascends")
except PackageNotFoundError:
    APP_VERSION = "0.10.1"

app = FastAPI(title="ASCENDS GUI", version=APP_VERSION)


@app.middleware("http")
async def _frame_policy(request: Request, call_next):
    """Refuse to be framed by other sites.

    frame-ancestors only works as an HTTP header (browsers ignore it in a
    <meta> tag). The rest of the policy stays in base.html's <meta> tag so
    standalone saved reports, which use inline styles, still render.
    """
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'self'")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response

BASE_DIR = Path(__file__).parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
WORKSPACE_DIR = BASE_DIR / "workspace"
UPLOADS_DIR = WORKSPACE_DIR / "uploads"


class InvalidWorkspaceID(ValueError):
    """An invalid identifier or a workspace path outside the configured root."""


@app.exception_handler(InvalidWorkspaceID)
async def _invalid_workspace(request: Request, exc: InvalidWorkspaceID):
    return PlainTextResponse("Invalid workspace ID.", status_code=400)


def _ws_dir(ws_id: str) -> Path:
    """Resolve one workspace identifier without following links outside its root."""
    if not isinstance(ws_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ws_id):
        raise InvalidWorkspaceID("Invalid workspace ID.")
    try:
        root = WORKSPACE_DIR.resolve()
        target = (root / ws_id).resolve()
    except (OSError, RuntimeError) as exc:
        raise InvalidWorkspaceID("Invalid workspace ID.") from exc
    if target.parent != root:
        raise InvalidWorkspaceID("Invalid workspace ID.")
    return target

TEMPLATES_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ASCENDSJinja2Templates(Jinja2Templates):
    """Keep existing template calls compatible with Starlette 1.0."""

    def TemplateResponse(self, *args, **kwargs):  # noqa: N802
        if args and isinstance(args[0], str):
            name = args[0]
            context = args[1] if len(args) > 1 else kwargs.pop("context", None)
            enricher = getattr(self, "context_enricher", None)
            if enricher is not None and context is not None:
                enricher(context)
            request = (context or {}).get("request")
            return super().TemplateResponse(request, name, context, *args[2:], **kwargs)
        if len(args) >= 2 and isinstance(args[1], str):
            context = args[2] if len(args) > 2 else kwargs.get("context")
            enricher = getattr(self, "context_enricher", None)
            if enricher is not None and context is not None:
                enricher(context)
        return super().TemplateResponse(*args, **kwargs)


templates = ASCENDSJinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.globals["model_lineup"] = lineup_for_display()
# Data card for a bundled CSV, or None (P4-01).
templates.env.globals["data_card_for"] = lambda path: load_card(path) if path else None
# Whether the neural-network ensemble can use the Apple GPU on this machine.
templates.env.globals["nn_gpu_available"] = mlx_available()


def _asset_url(path: str) -> str:
    """URL for a file under static/ with its modification time as a cache-buster.

    Without it, browsers keep running old JS/CSS after ASCENDS is updated.
    """
    try:
        version = int((STATIC_DIR / path).stat().st_mtime)
    except OSError:
        version = 0
    return f"/static/{path}?v={version}"


templates.env.globals["asset"] = _asset_url
# Show file names, never absolute paths, in the GUI (P2-13).
templates.env.filters["basename"] = lambda value: Path(str(value)).name if value else ""


def _manifest_path(ws_id: str) -> Path:
    workspace = _ws_dir(ws_id)
    try:
        manifest = (workspace / "manifest.json").resolve()
    except (OSError, RuntimeError) as exc:
        raise InvalidWorkspaceID("Invalid workspace ID.") from exc
    if manifest.parent != workspace:
        raise InvalidWorkspaceID("Invalid workspace ID.")
    return manifest


def _save_manifest(ws_id: str, data: Dict[str, Any]) -> None:
    """Save the manifest for a given workspace ID."""
    d = _ws_dir(ws_id)
    d.mkdir(parents=True, exist_ok=True)
    _manifest_path(ws_id).write_text(json.dumps(data, indent=2), encoding="utf-8")

def _load_manifest(ws_id: str) -> Dict[str, Any]:
    """Load the manifest for a given workspace ID."""
    p = _manifest_path(ws_id)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


_DATA_CHECK_CACHE: Dict[tuple, list] = {}


def _data_checks_for(mf: Dict[str, Any], task: str) -> list:
    """Run (and cache) pre-training data checks for a workspace manifest."""
    csv_path, target, inputs = mf.get("csv_path"), mf.get("target"), mf.get("inputs") or []
    if not csv_path or not target or not inputs:
        return []
    try:
        mtime = Path(csv_path).stat().st_mtime
    except OSError:
        return []
    key = (csv_path, mtime, target, tuple(inputs), task)
    if key not in _DATA_CHECK_CACHE:
        if len(_DATA_CHECK_CACHE) > 32:
            _DATA_CHECK_CACHE.clear()
        try:
            df = read_user_csv(csv_path)
            _DATA_CHECK_CACHE[key] = diagnose_dataset(df, target, list(inputs), task)
        except Exception as exc:
            logger.warning("Data check skipped: %s", exc)
            _DATA_CHECK_CACHE[key] = []
    return _DATA_CHECK_CACHE[key]


def _add_workflow_context(ctx: Dict[str, Any]) -> None:
    """Add workflow step state to every GUI template context."""
    request = ctx.get("request")
    path = request.url.path if request and request.url else ""
    ws = ctx.get("ws_id")
    if not ws and request:
        ws = request.query_params.get("ws_id")
    mf = _load_manifest(ws) if ws else {}
    if mf:
        ctx.setdefault("ws_id", ws)
        ctx.setdefault("inputs", mf.get("inputs", []))
        ctx.setdefault("target", mf.get("target"))
    # Every Train/Understand response (save, delete, column edits, SHAP, ...)
    # keeps showing the last trained model's result for this workspace.
    rec = LAST_TRAIN.get(ws) if ws else None
    if rec and path.startswith(("/train", "/understand")) and "metrics_test" not in ctx:
        for key, value in (rec.get("display") or {}).items():
            ctx.setdefault(key, value)
        if rec.get("params"):
            ctx.setdefault("train_params", rec["params"])
    if mf and path.startswith("/train") and "data_checks" not in ctx:
        params = ctx.get("train_params") or mf.get("train_params") or {}
        task = str(params.get("task") or mf.get("task") or "r")
        ctx["data_checks"] = _data_checks_for(
            {**mf, "inputs": ctx.get("inputs") or mf.get("inputs"), "target": ctx.get("target") or mf.get("target")},
            task,
        )
    saved_runs = ctx.get("saved_runs")
    if saved_runs is None:
        saved_runs = _list_saved_runs()
    ctx["workflow_steps"] = build_workflow_steps(
        path=path,
        ws_id=ws,
        manifest={**mf, "inputs": ctx.get("inputs", mf.get("inputs", [])), "target": ctx.get("target", mf.get("target"))},
        saved_runs=saved_runs,
        trained=bool(ws and ws in LAST_TRAIN) or bool(ctx.get("metrics_test")),
        prediction_done=bool(ctx.get("download_csv_url") or ctx.get("predict_preview_rows") or ctx.get("predict_preview_html")),
    )


templates.context_enricher = _add_workflow_context


_SAMPLE_SHAPES: Dict[str, tuple[int, int]] = {}


def _sample_shape(path: Path) -> tuple[int, int]:
    """Return (rows, columns) for a bundled sample CSV, cached per path."""
    key = str(path)
    if key not in _SAMPLE_SHAPES:
        df = pd.read_csv(path)
        _SAMPLE_SHAPES[key] = (int(df.shape[0]), int(df.shape[1]))
    return _SAMPLE_SHAPES[key]


TASK_LABELS = {"r": "Regression", "c": "Classification"}


def _available_samples() -> list[dict[str, Any]]:
    """Bundled practice datasets for the Home page, built from their data cards."""
    available: list[dict[str, Any]] = []
    for card in list_cards(BASE_DIR / "examples"):
        rows, columns = _sample_shape(Path(card["path"]))
        n_excluded = len(card.get("exclude") or [])
        available.append(
            {
                **card,
                "label": f"Start with {card['title']}",
                "task_label": TASK_LABELS.get(card["task"], card["task"]),
                "rows": rows,
                "n_inputs": columns - 1 - n_excluded,
            }
        )
    return available


@app.get("/data/{kind}", response_class=HTMLResponse)
async def data_card_page(request: Request, kind: str) -> HTMLResponse:
    """Full data card for one bundled dataset (P4-01)."""
    sample = next((s for s in _available_samples() if s["kind"] == kind), None)
    if not sample:
        return HTMLResponse("Not found", status_code=404)
    return templates.TemplateResponse("datacard.html", {"request": request, "card": sample})


@app.get("/favicon.ico")
@app.get("/favicon.svg")
async def _favicon_svg():
    # Serve the SVG to common favicon requests.
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

@app.get("/apple-touch-icon.png")
@app.get("/apple-touch-icon-precomposed.png")
async def _apple_touch_icon():
    # iOS prefers PNG, but serving SVG avoids 404 and is acceptable as a placeholder.
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "port": 7777}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "home.html",
        {
            "request": request,
            "sample_data": _available_samples(),
            "missions": _missions_with_datasets(),
            "app_version": APP_VERSION,
        },
    )


def _missions_with_datasets() -> list[dict[str, Any]]:
    """Missions whose dataset is bundled, with the dataset's display title."""
    titles = {s["kind"]: s["title"] for s in _available_samples()}
    return [
        {**m, "dataset_title": titles.get(m["dataset"], m["dataset"])}
        for m in missions_for_display()
        if m["dataset"] in titles
    ]


@app.get("/missions", response_class=HTMLResponse)
async def missions_page(request: Request) -> HTMLResponse:
    """Guided missions (P4-05)."""
    return templates.TemplateResponse(
        "missions.html", {"request": request, "missions": _missions_with_datasets()}
    )


def _mission_for_workspace(ws: Optional[str]) -> Optional[dict[str, Any]]:
    """The mission a workspace was started for, for the panel on every step page."""
    if not ws:
        return None
    mission = get_mission((_load_manifest(ws) or {}).get("mission"))
    return asdict(mission) if mission else None


templates.env.globals["mission_for"] = _mission_for_workspace


@app.post("/sample/start")
async def start_sample(kind: Optional[str] = Form(None), mission: Optional[str] = Form(None)) -> RedirectResponse:
    sample_by_kind = {sample["kind"]: sample for sample in _available_samples()}
    chosen = get_mission(mission)
    if chosen:
        kind = chosen.dataset
    sample = sample_by_kind.get(kind or "")
    if not sample:
        return RedirectResponse(url="/", status_code=303)
    ws_id = create_sample_workspace(
        sample_csv=Path(sample["path"]),
        workspace_dir=WORKSPACE_DIR,
        target=sample["target"],
        task=sample["task"],
        exclude=sample.get("exclude") or [],
        mission=chosen.id if chosen else None,
    )
    return RedirectResponse(url=f"/correlation?ws_id={quote(ws_id)}", status_code=303)

# Replace /train GET with context that loads manifest using ws_id or cookie
# Replace the /train GET to load manifest by ws_id (from query or cookie)
# Replace the /train GET with a version that logs what it sees
@app.get("/train", response_class=HTMLResponse)
async def train_page(request: Request, ws_id: Optional[str] = None) -> HTMLResponse:
    ws = ws_id or request.query_params.get("ws_id")
    ctx: Dict[str, Any] = {"request": request, "ws_id": ws}
    if ws:
        mf = _load_manifest(ws) or {}
        shap_view = str(mf.get("shap_view", "default")).lower()
        if shap_view not in {"ascends", "default"}:
            shap_view = "default"
        ctx.update({
            "csv_path": mf.get("csv_path"),
            "all_columns": mf.get("columns", []),
            "selected": mf.get("selected", []),
            "inputs": mf.get("inputs", []),
            "target": mf.get("target"),
            "train_params": mf.get("train_params", {"task": mf.get("task", "r")}),
            "shap_view": shap_view,
        })

        # Show the last result for this workspace (it lives in memory only).
        rec = LAST_TRAIN.get(ws)
        if rec:
            ctx.update(rec.get("display") or {})
            ctx["train_params"] = rec.get("params", ctx["train_params"])
    ctx["saved_runs"] = _list_saved_runs()
    return templates.TemplateResponse("train.html", ctx)


app.include_router(
    create_train_select_router(
        templates=templates,
        load_manifest=_load_manifest,
        save_manifest=_save_manifest,
        list_saved_runs=_list_saved_runs,
    )
)


app.include_router(
    create_correlation_router(
        templates=templates,
        workspace_dir=WORKSPACE_DIR,
        static_dir=STATIC_DIR,
        uploads_dir=UPLOADS_DIR,
        load_manifest=_load_manifest,
        save_manifest=_save_manifest,
    )
)

# Cache the last trained estimator & context by workspace (for quick Save)
LAST_TRAIN: Dict[str, Any] = {}


app.include_router(
    create_train_run_router(
        templates=templates,
        static_dir=STATIC_DIR,
        load_manifest=_load_manifest,
        list_saved_runs=_list_saved_runs,
        last_train=LAST_TRAIN,
    )
)

train_run = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/train/run")


app.include_router(
    create_shap_router(
        templates=templates,
        static_dir=STATIC_DIR,
        ws_dir=_ws_dir,
        load_manifest=_load_manifest,
        save_manifest=_save_manifest,
        list_saved_runs=_list_saved_runs,
        last_train=LAST_TRAIN,
    )
)


app.include_router(
    create_saved_run_router(
        templates=templates,
        runs_dir=RUNS_DIR,
        static_dir=STATIC_DIR,
        ws_dir=_ws_dir,
        load_manifest=_load_manifest,
        list_saved_runs=_list_saved_runs,
        unique_run_name=_unique_run_name,
        last_train=LAST_TRAIN,
    )
)


app.include_router(
    create_predict_router(
        templates=templates,
        runs_dir=RUNS_DIR,
        list_saved_runs=_list_saved_runs,
        slugify_name=_slugify_name,
        workspace_target=lambda ws: _load_manifest(ws).get("target"),
    )
)
