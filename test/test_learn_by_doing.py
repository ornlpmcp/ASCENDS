"""Phase 4: data cards, sample list, missions, tutorials, and macro F1."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ascends.core.datacards import list_cards, load_card
from ascends.core.missions import MISSIONS, get_mission

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def test_every_example_csv_has_a_valid_card() -> None:
    main_csvs = {p.name for p in EXAMPLES.glob("*.csv")} - {
        "fatigue_inputs_sample50.csv",
        "iris_test.csv",
        "BostonHousing_test.csv",
    }
    cards = list_cards(EXAMPLES)
    assert {c["file"] for c in cards} == main_csvs
    for card in cards:
        columns = list(pd.read_csv(card["path"], nrows=0).columns)
        assert [c["name"] for c in card["columns"]] == columns, card["file"]
        assert card["target"] in columns
        assert all(c["unit"] and c["meaning"] for c in card["columns"])
        assert card["license"]["name"] and card["source"]["citation"]
        assert set(card.get("exclude", [])) <= set(columns) - {card["target"]}


def test_card_kinds_are_unique_and_boston_is_a_lesson() -> None:
    cards = list_cards(EXAMPLES)
    kinds = [c["kind"] for c in cards]
    assert len(kinds) == len(set(kinds))
    boston = next(c for c in cards if c["kind"] == "boston")
    assert not boston["featured"] and boston["cautions"]
    # The regression sample button now opens concrete, not Boston.
    assert next(c for c in cards if c["kind"] == "regression")["file"] == "concrete.csv"


def test_load_card_ignores_broken_cards(tmp_path) -> None:
    (tmp_path / "x.csv").write_text("a,b\n1,2\n")
    assert load_card(tmp_path / "x.csv") is None
    (tmp_path / "x.card.json").write_text("{not json")
    assert load_card(tmp_path / "x.csv") is None
    (tmp_path / "x.card.json").write_text(json.dumps({"kind": "x"}))
    assert load_card(tmp_path / "x.csv") is None


def test_sample_workspace_leaves_excluded_columns_out(tmp_path) -> None:
    from ascends.gui_workflow import create_sample_workspace

    ws = create_sample_workspace(
        sample_csv=EXAMPLES / "energy_efficiency.csv",
        workspace_dir=tmp_path,
        target="HeatingLoad",
        task="r",
        exclude=["CoolingLoad"],
        mission="catch-a-leak",
    )
    manifest = json.loads((tmp_path / ws / "manifest.json").read_text())
    assert "CoolingLoad" not in manifest["inputs"]
    assert manifest["mission"] == "catch-a-leak"


def test_missions_point_at_real_datasets_and_tutorials() -> None:
    kinds = {c["kind"] for c in list_cards(EXAMPLES)}
    ids = [m.id for m in MISSIONS]
    assert len(ids) == len(set(ids))
    readme = (ROOT / "tutorials" / "README.md").read_text(encoding="utf-8")
    for mission in MISSIONS:
        assert mission.dataset in kinds, mission.id
        assert mission.steps and mission.look_for
        tutorial = ROOT / "tutorials" / mission.tutorial
        assert tutorial.is_file(), mission.tutorial
        assert mission.look_for in tutorial.read_text(encoding="utf-8"), mission.tutorial
        assert mission.tutorial in readme
    assert get_mission("nope") is None


def test_templates_render_cards_and_missions() -> None:
    from types import SimpleNamespace

    from ascends.core.missions import missions_for_display
    from ascends_server import _available_samples, templates

    request = SimpleNamespace(url=SimpleNamespace(path="/"), query_params={})
    samples = _available_samples()
    home = templates.get_template("home.html").render(request=request, sample_data=samples, app_version="x")
    assert "More practice datasets" in home and "/data/boston" in home
    card = templates.get_template("datacard.html").render(request=request, card=samples[0])
    assert samples[0]["columns"][0]["name"] in card
    missions = [{**m, "dataset_title": "t"} for m in missions_for_display()]
    page = templates.get_template("missions.html").render(request=request, missions=missions)
    assert page.count("Start mission") == len(MISSIONS)
    for html in (home, card, page):
        assert " onclick=" not in html and " style=" not in html


@pytest.mark.parametrize("csv,target", [("machine_failure.csv", "Failure")])
def test_macro_f1_exposes_the_accuracy_trap(tmp_path, csv, target) -> None:
    """Always predicting the common class must not get a good F1."""
    from ascends.core.train import train_model

    out = train_model(str(EXAMPLES / csv), target, "c", "rf", out_dir=str(tmp_path / "run"))
    assert out["baseline_metrics"]["accuracy"] > 0.95
    assert out["baseline_metrics"]["f1"] < 0.55
    assert out["metrics"]["f1"] > out["baseline_metrics"]["f1"] + 0.2


def test_start_mission_without_kind(tmp_path, monkeypatch) -> None:
    """The Missions page posts only the mission id; the dataset comes from the mission."""
    import asyncio

    import ascends_server

    monkeypatch.setattr(ascends_server, "WORKSPACE_DIR", tmp_path)
    response = asyncio.run(ascends_server.start_sample(kind=None, mission="catch-a-leak"))
    assert response.status_code == 303 and "/correlation?ws_id=" in response.headers["location"]
    (ws,) = list(tmp_path.iterdir())
    manifest = json.loads((ws / "manifest.json").read_text())
    assert manifest["mission"] == "catch-a-leak" and manifest["target"] == "HeatingLoad"
