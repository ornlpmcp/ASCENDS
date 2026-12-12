"""The GUI follows the four-step loop: Explore, Train, Understand, Plan next."""

from __future__ import annotations

from types import SimpleNamespace

from ascends.gui_workflow import build_workflow_steps


def _render(template: str, path: str) -> str:
    """Render a step page the way the server does, without an HTTP client."""
    from ascends_server import templates

    request = SimpleNamespace(url=SimpleNamespace(path=path), query_params={})
    return templates.get_template(template).render(
        request=request,
        workflow_steps=build_workflow_steps(path=path, ws_id=None),
        saved_runs=[],
    )


def test_four_steps_match_the_home_loop() -> None:
    steps = build_workflow_steps(path="/understand", ws_id="abc")
    assert [s["short_label"] for s in steps] == ["Explore", "Train", "Understand", "Plan next"]
    assert [s["active"] for s in steps] == [False, False, True, False]
    assert steps[2]["href"] == "/understand?ws_id=abc"
    # Understand actions are posted under /train/... but belong to step 3.
    assert build_workflow_steps(path="/train/shap", ws_id="abc")[2]["active"]
    assert not build_workflow_steps(path="/train/shap", ws_id="abc")[1]["active"]


def test_step_pages_render_with_headers() -> None:
    for template, url, title in [
        ("correlation.html", "/correlation", "Explore"),
        ("train.html", "/train", "Train"),
        ("understand.html", "/understand", "Understand"),
        ("predict.html", "/predict", "Plan next"),
    ]:
        html = _render(template, url)
        assert f'<h1 class="page-title">{title}</h1>' in html, url
        assert "of 4</p>" in html


def test_understand_without_a_model_points_to_train() -> None:
    html = _render("understand.html", "/understand")
    assert "Train a model first" in html


def test_no_inline_handlers_blocked_by_csp() -> None:
    from pathlib import Path

    for template in Path("templates").glob("*.html"):
        text = template.read_text(encoding="utf-8")
        for attr in ("onsubmit=", "onclick=", "onchange="):
            assert attr not in text, f"{template.name} uses {attr}"
