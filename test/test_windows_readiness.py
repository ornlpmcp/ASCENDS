"""Windows readiness (P5-06): Excel CSV encodings, folder names, script files."""

from __future__ import annotations

from pathlib import Path

import pytest

from ascends.gui_run_registry import slugify_name
from ascends.utils.csv_io import decode_csv_bytes, read_user_csv, to_utf8

ROOT = Path(__file__).resolve().parent.parent
TEXT = "시편,온도(°C),강도\nA-1,850,412.5\nB-2,900,398.0\n"


@pytest.mark.parametrize(
    "encoding,expected",
    [("utf-8", "utf-8-sig"), ("utf-8-sig", "utf-8-sig"), ("cp949", "cp949")],
)
def test_korean_excel_csv_reads(tmp_path, encoding, expected) -> None:
    path = tmp_path / "lab.csv"
    path.write_bytes(TEXT.encode(encoding))
    df = read_user_csv(path)
    assert list(df.columns) == ["시편", "온도(°C)", "강도"]
    assert df["강도"].tolist() == [412.5, 398.0]
    assert decode_csv_bytes(path.read_bytes())[1] == expected


def test_western_excel_csv_reads() -> None:
    raw = "Sample,Temp (°C),Strength\nA,850,412.5\n".encode("cp1252")
    df = read_user_csv(raw)
    assert list(df.columns) == ["Sample", "Temp (°C)", "Strength"]


def test_uploads_are_stored_as_utf8() -> None:
    utf8, source = to_utf8(TEXT.encode("cp949"))
    assert source == "cp949"
    assert utf8.decode("utf-8") == TEXT


@pytest.mark.parametrize("name", ["CON", "nul", "Com1", "LPT9", "aux"])
def test_run_names_avoid_windows_reserved_names(name) -> None:
    slug = slugify_name(name)
    assert slug.upper() not in {"CON", "PRN", "AUX", "NUL", "COM1", "LPT9"}
    assert slug.lower().startswith(name.lower())


def test_windows_scripts_are_ascii() -> None:
    """Windows PowerShell 5.1 misreads non-ASCII in files without a BOM."""
    scripts = [*ROOT.glob("scripts/*.ps1"), *ROOT.glob("scripts/*.bat"), *ROOT.glob("bundle/*.ps1"), *ROOT.glob("test/*.ps1")]
    assert scripts
    for path in scripts:
        bad = {c for c in path.read_text(encoding="utf-8") if ord(c) > 127}
        assert not bad, f"{path.name}: {sorted(bad)}"


def test_gitattributes_pins_line_endings() -> None:
    text = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.ps1 text eol=crlf" in text and "*.sh text eol=lf" in text


def test_ambiguous_western_bytes_are_not_read_as_korean() -> None:
    """Bytes B0 43 ("°C" in cp1252) are also valid cp949; the reader must pick cp1252."""
    raw = "Temp (°C),Ø mm,Strength\n850,10,412.5\n".encode("cp1252")
    text, encoding = decode_csv_bytes(raw)
    assert encoding == "cp1252" and "°C" in text


def test_app_start_does_not_import_dcor() -> None:
    """dcor compiles numba code on import; keep it out of app start-up."""
    import subprocess
    import sys

    code = "import sys, ascends_server; print('dcor' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"
