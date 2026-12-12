"""Vendored front-end libraries, cache-busting, and interactive chart data."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "static" / "vendor"


def test_vendored_files_match_the_recorded_checksums() -> None:
    readme = (VENDOR / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"\| `([^`]+\.js)` .*?\| `([0-9a-f]{64})` \|", readme)
    assert len(rows) == 2
    for name, digest in rows:
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == digest, name


def test_templates_load_static_files_through_asset_urls() -> None:
    for template in (ROOT / "templates").glob("*.html"):
        text = template.read_text(encoding="utf-8")
        plain = re.findall(r'(?:src|href)="/static/(?:js|vendor)/', text)
        assert not plain, f"{template.name} loads a script without asset(): cached copies go stale"


def test_asset_url_carries_a_version() -> None:
    from ascends_server import _asset_url

    assert re.fullmatch(r"/static/js/charts\.js\?v=\d+", _asset_url("js/charts.js"))


def test_chart_data_is_json_safe_with_row_numbers() -> None:
    from ascends.gui_plotting import feature_target_data, parity_chart_data

    y = pd.Series([1.0, 2.0, 3.0], index=[4, 7, 9])
    data = parity_chart_data(y, np.array([1.1, 1.9, 3.2]), y.iloc[:1], np.array([0.9]), "strength")
    assert data["train"]["row"] == [5, 8, 10]  # 1-based data rows
    json.dumps(data)

    iris = pd.read_csv(ROOT / "examples" / "iris.csv")
    strip = feature_target_data(iris, iris.columns[0], "Name", "c")
    assert strip["categorical"] and len(strip["x"]) == len(strip["y"]) == len(iris)
    json.dumps(strip)


def test_chart_attribute_survives_quotes_in_names() -> None:
    from ascends_server import templates

    html = templates.env.from_string("<div data-json='{{ v|tojson }}'></div>").render(
        v={"target": "it's <b>"}
    )
    payload = re.search(r"data-json='([^']*)'", html).group(1)
    assert json.loads(payload.replace("&#39;", "'"))["target"] == "it's <b>"
