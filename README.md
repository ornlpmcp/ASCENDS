# ASCENDS

**Bring your experiment data. Learn machine learning by doing. Let the data tell you what to try next.**

[![CI](https://github.com/ornlpmcp/ASCENDS/actions/workflows/ci.yml/badge.svg)](https://github.com/ornlpmcp/ASCENDS/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ornlpmcp/ASCENDS)](https://github.com/ornlpmcp/ASCENDS/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

ASCENDS (Advanced data SCiEnce toolkit for Non-Data Scientists) is for people who run experiments — engineers, materials scientists, students in a lab course — and end up with a spreadsheet of results. You do not need to be a data scientist. You need a question and a CSV.

![ASCENDS home page: the experiment loop of Explore, Train, Understand, and Plan next](docs/images/home.png)

**[Download the latest release](https://github.com/ornlpmcp/ASCENDS/releases/latest)** · [Install guide](docs/INSTALL.md) · [Lab walkthroughs](tutorials/README.md) · [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md)

## Philosophy

ASCENDS makes three promises.

1. **Your own data, from the first minute.** The bundled samples are there to learn the buttons. The real lesson starts when you load the CSV from your own bench, furnace, test rig, or simulation. Everything runs locally; no data leaves your machine.
2. **Learn by doing, honestly.** A number on its own teaches nothing. Every result sits next to something to compare against — train vs. test, cross-validation, a "predict the mean" baseline — and comes with a plain-language note on what it means and when not to trust it.
3. **Close the loop.** A trained model is not the end of the work. It helps you decide which experiment to run next: which variables actually matter, where the model is unsure, and which part of your design space you have not explored yet.

### One loop, four questions

```text
  run experiments ──► CSV ──► 1 Explore ──► 2 Train ──► 3 Understand ──► 4 Plan next
        ▲                                                                     │
        └─────────────────────────────────────────────────────────────────────┘
```

| Step | The question it answers | What you get |
|------|-------------------------|--------------|
| 1 Explore | Which inputs move my output at all? | Pearson, Spearman, mutual information, and distance correlation side by side; any input plotted against the target |
| 2 Train | Can a model learn it, on data it has not seen? | Train/test split, cross-validation, a baseline to beat, a data check (leaks, ID-like columns, imbalance), interactive parity and residual plots |
| 3 Understand | Should I trust it, and why does it predict that? | A plain-language verdict, SHAP feature effects with direction, a learning curve ("would more experiments help?"), every model compared on the same split |
| 4 Plan next | What should I test next? | Score candidate conditions with uncertainty, rank them by exploit / explore / balance, and flag conditions outside the training range |

## What's new in 0.10.0

- **Missions:** nine 10–15 minute guided tasks — overfit on purpose, catch a leak, see when accuracy lies, plan your next three experiments — each with a checklist on the step pages and a lab walkthrough in [`tutorials/`](tutorials/README.md).
- **Data cards:** every practice dataset says where it came from, its license, column units, and what to learn from it. New datasets: concrete strength, airfoil noise, building energy, and machine failure (imbalanced).
- **Uncertainty-aware planning:** Gaussian process, random forest, and a neural-network ensemble report how sure they are; Plan next ranks candidates and can generate them inside ranges you choose.
- **Neural networks:** an advanced-mode ensemble with a live loss curve; on Apple Silicon it can train on the GPU with Apple MLX.
- **Windows-ready:** Korean and Western Excel CSVs (cp949, cp1252, UTF-8 with BOM) load as-is, and CI runs on Windows and Linux.
- **One-launcher bundles:** unzip and double-click **Start ASCENDS**; first start on macOS is about 14 s, later starts about 1.4 s.

Full list: [CHANGELOG.md](CHANGELOG.md).

---

## For End Users — Portable Bundle

Download the zip for your platform from the [Releases page](https://github.com/ornlpmcp/ASCENDS/releases/latest), unzip it anywhere, and double-click **Start ASCENDS**. The browser opens at `http://127.0.0.1:7777`.

First-time users, including the one-time Windows SmartScreen and macOS Gatekeeper prompts: see **[docs/INSTALL.md](docs/INSTALL.md)**.

The bundles include Python and every package. End users do not need Python or `uv`. Linux: use the developer setup below.

### Practice datasets

From the Home page you can start immediately with bundled data:

- **Steel fatigue**, **Concrete strength**, and **Machine failure** are the featured samples; airfoil noise, building energy, Iris, and Boston housing are listed below them.
- Each dataset has a data card (source, license, column units, and what to learn from it): **About this data** on the Home page and in Explore.
- Boston housing is kept only as a lesson on questioning inputs: its `b` column is racially derived. See `examples/BostonHousing.card.json`.

All processing runs locally; no data leaves your machine.

---

## For Developers — Quick Start

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ascends gui
```

Or use the helper scripts:

```bash
# macOS / Linux
./scripts/install.sh
./scripts/run_gui.sh

# Windows (cmd)
scripts\install.bat
scripts\run_gui.bat

# Windows (PowerShell)
./scripts/install.ps1
./scripts/run_gui.ps1
```

Open: `http://127.0.0.1:7777`

---

## CLI Examples

```bash
uv run ascends correlation --csv examples/concrete.csv --target Strength --task r --view wide
uv run ascends compare --csv examples/concrete.csv --target Strength --task r
uv run ascends train --csv examples/fatigue.csv --target Fatigue --task r --model rf --out runs/fatigue_rf
uv run ascends parity-plot runs/fatigue_rf --scope combined --out runs/fatigue_rf
uv run ascends predict runs/fatigue_rf --csv examples/fatigue_inputs_sample50.csv --out runs/fatigue_rf/predict --uncertainty
uv run ascends predict runs/iris_rf --csv examples/iris_test.csv --out runs/iris_rf/predict
```

---

## Building a Portable Bundle

```bash
# macOS
bash ./bundle/make_bundle.sh

# Windows (cmd)
bundle\make_bundle.bat

# Windows (PowerShell)
./bundle/make_bundle.ps1
```

Output:
- `dist/ASCENDS-v<version>-<YYYYMMDD>-macOS-<arch>.zip`
- `dist/ASCENDS-v<version>-<YYYYMMDD>-windows-<arch>.zip`

The Windows and macOS bundles include a Python runtime and launch without `uv` on the target machine. `uv` is only required on the build machine.

> **Note:** Linux portable bundles are intentionally not supported right now. Linux users should use the developer workflow (`git pull`, `uv sync`, `uv run ascends gui`).

---

## Developer Smoke Test

```bash
# macOS / Linux
./test/test.sh

# Windows (PowerShell)
./test/test.ps1
```

The public regression suite also runs on GitHub Actions:

```bash
uv run pytest -q
uv run ruff check .
```

Developer-only historical phase tests (`test/test_phase*.py`) remain local and are not part of the public repository.

---

## License

MIT
