"""Slim and precompile a built ASCENDS bundle (P5-03, P5-07).

Run with the bundle's own Python after the environment is installed:

    <bundle>/app/python/bin/python3 bundle/finish_bundle.py <bundle>/app

Steps:
1. Remove test suites, caches, and type stubs from site-packages.
2. Precompile all Python files with unchecked-hash .pyc files. Zip
   extraction resets file times, so timestamp-based .pyc files would be
   treated as stale and recompiled on every launch.
3. Import the app and its heavy dependencies to prove nothing needed was removed.
"""

from __future__ import annotations

import compileall
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

# Folder names removed anywhere under site-packages. Only test suites and caches:
# packages never import these at run time.
STRIP_DIRS = {"tests", "test", "__pycache__"}
# Exceptions: modules that are real run-time code despite the name.
KEEP_DIRS = {
    ("numpy", "testing"),
}
STRIP_SUFFIXES = {".pyi", ".pyx", ".pxd"}
# Top-level folders of the bundled standard library that never run in ASCENDS:
# CPython's own test suite (about 60 MB), the IDLE editor, and pip bootstrap.
STDLIB_STRIP = {"test", "idlelib", "ensurepip"}
SMOKE_IMPORTS = "import ascends_server, ascends.cli, shap, numba, sklearn.ensemble, scipy.stats, matplotlib; print(\"ok\")"


def site_packages(app_dir: Path) -> Path:
    venv = app_dir / "ASCENDS" / ".venv"
    found = [*venv.glob("lib/python*/site-packages"), *venv.glob("Lib/site-packages")]
    if not found:
        raise SystemExit(f"[ASCENDS] ERROR: site-packages not found under {venv}")
    return found[0]


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def strip_stdlib(stdlib: Path) -> int:
    removed = 0
    for name in STDLIB_STRIP:
        path = stdlib / name
        if path.is_dir():
            removed += dir_size(path)
            shutil.rmtree(path)
    return removed + strip(stdlib)


def strip(site: Path) -> int:
    removed = 0
    for path in sorted(site.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if not path.exists() or path.is_symlink():
            continue
        rel = path.relative_to(site).parts
        if path.is_dir() and path.name in STRIP_DIRS and tuple(rel[-2:]) not in KEEP_DIRS:
            # A top-level package literally named "test(s)" would be real code.
            if len(rel) == 1:
                continue
            removed += dir_size(path)
            shutil.rmtree(path)
        elif path.is_file() and path.suffix in STRIP_SUFFIXES:
            removed += path.stat().st_size
            path.unlink()
    return removed


def precompile(paths: list[Path]) -> None:
    mode = py_compile.PycInvalidationMode.UNCHECKED_HASH
    for path in paths:
        if path.is_dir():
            ok = compileall.compile_dir(path, quiet=1, workers=0, invalidation_mode=mode)
        else:
            ok = compileall.compile_file(path, quiet=1, invalidation_mode=mode)
        if not ok:
            # Some packages ship Python 2 examples or templates; they never run.
            print(f"[ASCENDS] note: some files under {path.name} did not compile (ignored)")


def smoke_test(app_dir: Path, site: Path) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "CONDA"))}
    env.update({"PYTHONNOUSERSITE": "1", "PYTHONPATH": str(site), "PYTHONDONTWRITEBYTECODE": "1"})
    subprocess.run([sys.executable, "-c", SMOKE_IMPORTS], cwd=app_dir / "ASCENDS", env=env, check=True)


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit("usage: finish_bundle.py <bundle>/app")
    app_dir = Path(argv[1]).resolve()
    site = site_packages(app_dir)
    before = dir_size(app_dir)
    freed = strip(site)
    prefix = Path(sys.prefix).resolve()
    # Windows keeps the standard library in Lib, other systems in lib/python3.x.
    pattern = "Lib" if os.name == "nt" else "lib/python3*"
    stdlibs = [p for p in prefix.glob(pattern) if p.is_dir()] if app_dir in prefix.parents else []
    for stdlib in stdlibs:
        freed += strip_stdlib(stdlib)
    print(f"[ASCENDS] Removed {freed / 1e6:.0f} MB of tests, caches, and sources not needed at run time")
    project = app_dir / "ASCENDS"
    # The bundled standard library too, when it lives inside this bundle.
    precompile([site, project / "ascends", project / "ascends_server.py", *stdlibs])
    smoke_test(app_dir, site)
    after = dir_size(app_dir)
    print(f"[ASCENDS] app folder: {before / 1e6:.0f} MB before, {after / 1e6:.0f} MB after (with .pyc)")


if __name__ == "__main__":
    main(sys.argv)
