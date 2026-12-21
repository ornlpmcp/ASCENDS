"""Purpose: verify workspace and saved-report path boundaries.
Created: 2026-12-21.
Authoring agent/model: Codex; exact runtime identifier unavailable.
Rationale: cover traversal and symlink escapes without changing shared regressions.
Inputs: synthetic manifests, temporary directories, and local ASGI requests.
Outputs: assertions only; temporary filesystem writes are isolated by pytest.
"""

import asyncio
from types import SimpleNamespace
from urllib.parse import unquote, urlencode

import pytest
from fastapi import FastAPI

import ascends_server as server
from ascends.gui_saved_run_routes import create_saved_run_router


def _symlink(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation is not available on this platform: {exc}")


def _get(app, path, params=None):
    """Exercise the HTTP stack without an optional HTTP client dependency."""

    async def request():
        messages = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": unquote(path),
            "raw_path": path.encode(),
            "root_path": "",
            "query_string": urlencode(params or {}).encode(),
            "headers": [],
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 1),
        }
        await app(scope, receive, send)
        return SimpleNamespace(
            status_code=next(
                m["status"] for m in messages if m["type"] == "http.response.start"
            ),
            text=b"".join(
                m.get("body", b"")
                for m in messages
                if m["type"] == "http.response.body"
            ).decode(),
        )

    return asyncio.run(request())


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(server, "WORKSPACE_DIR", root)
    return root


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "../runs/saved",
        "a/b",
        "a\\b",
        "/tmp/escape",
        "C:\\escape",
        "bad\x00id",
    ],
)
def test_workspace_rejects_invalid_names(workspace, name):
    for operation in (server._ws_dir, server._load_manifest):
        with pytest.raises(ValueError):
            operation(name)
    with pytest.raises(ValueError):
        server._save_manifest(name, {"target": "y"})
    assert not list(workspace.iterdir())


def test_workspace_rejects_symlink_escape(workspace, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    manifest = outside / "manifest.json"
    manifest.write_text('{"target": "untouched"}')
    _symlink(workspace / "linked", outside, directory=True)
    with pytest.raises(ValueError):
        server._load_manifest("linked")
    with pytest.raises(ValueError):
        server._save_manifest("linked", {"target": "changed"})
    assert manifest.read_text() == '{"target": "untouched"}'


def test_workspace_valid_round_trip(workspace):
    server._save_manifest("valid_workspace-123", {"target": "y"})
    assert server._load_manifest("valid_workspace-123") == {"target": "y"}
    assert server._ws_dir("valid_workspace-123") == workspace / "valid_workspace-123"
    assert server._load_manifest("missing") == {}


def test_manifest_file_symlink_escape_is_blocked(workspace, tmp_path):
    directory = workspace / "valid"
    directory.mkdir()
    outside = tmp_path / "external.json"
    outside.write_text('{"target": "untouched"}')
    _symlink(directory / "manifest.json", outside)
    with pytest.raises(server.InvalidWorkspaceID):
        server._load_manifest("valid")
    with pytest.raises(server.InvalidWorkspaceID):
        server._save_manifest("valid", {"target": "changed"})
    assert outside.read_text() == '{"target": "untouched"}'
    response = _get(server.app, "/train", {"ws_id": "valid"})
    assert response.status_code == 400
    assert response.text == "Invalid workspace ID."


def test_manifest_file_symlink_within_workspace_round_trip(workspace):
    directory = workspace / "valid"
    directory.mkdir()
    target = directory / "local.json"
    _symlink(directory / "manifest.json", target)
    server._save_manifest("valid", {"target": "y"})
    assert target.is_file()
    assert server._load_manifest("valid") == {"target": "y"}


@pytest.mark.parametrize("route", ["/train", "/correlation", "/understand"])
@pytest.mark.parametrize("name", ["../runs/saved", "/tmp/escape", "a\\b", "linked"])
def test_invalid_workspace_http_is_friendly(workspace, tmp_path, route, name):
    if name == "linked":
        _symlink(workspace / "linked", tmp_path, directory=True)
    response = _get(server.app, route, params={"ws_id": name})
    assert response.status_code in (400, 404)
    assert "Invalid workspace" in response.text
    assert str(tmp_path) not in response.text


def test_unrelated_value_error_is_not_converted():
    assert ValueError not in server.app.exception_handlers
    app = FastAPI()
    app.add_exception_handler(server.InvalidWorkspaceID, server._invalid_workspace)

    @app.get("/business-error")
    async def business_error():
        raise ValueError("Unrelated business error")

    with pytest.raises(ValueError, match="Unrelated business error"):
        _get(app, "/business-error")


@pytest.fixture
def report_client(tmp_path):
    app = FastAPI()
    app.include_router(
        create_saved_run_router(
            templates=server.templates,
            runs_dir=tmp_path / "runs",
            static_dir=tmp_path / "static",
            ws_dir=server._ws_dir,
            load_manifest=server._load_manifest,
            list_saved_runs=lambda: [],
            unique_run_name=lambda name: name,
            last_train={},
        )
    )
    return lambda path: _get(app, path)


def test_report_rejects_symlink_escape(report_client, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "report.html").write_text("private report")
    _symlink(runs / "linked", outside, directory=True)
    response = report_client("/runs/linked/report.html")
    assert response.status_code == 404
    assert "private report" not in response.text


@pytest.mark.parametrize("name", ["a%5Cb", "%2E%2E", "missing"])
def test_report_rejects_invalid_or_missing_run(report_client, name):
    assert report_client(f"/runs/{name}/report.html").status_code == 404


def test_report_serves_valid_run(report_client, tmp_path):
    run = tmp_path / "runs" / "valid-run"
    run.mkdir(parents=True)
    (run / "report.html").write_text("<h1>Valid report</h1>")
    response = report_client("/runs/valid-run/report.html")
    assert response.status_code == 200
    assert response.text == "<h1>Valid report</h1>"
