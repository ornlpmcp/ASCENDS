# ASCENDS

**Bring your experiment data. Learn machine learning by doing. Let the data tell you what to try next.**

ASCENDS (Advanced data SCiEnce toolkit for Non-Data Scientists) is for people who run experiments — engineers, materials scientists, students in a lab course — and end up with a spreadsheet of results. You do not need to be a data scientist. You need a question and a CSV.

## Philosophy

ASCENDS makes three promises.

1. **Your own data, from the first minute.** The bundled samples are there to learn the buttons. The real lesson starts when you load the CSV from your own bench, furnace, test rig, or simulation. Everything runs locally; no data leaves your machine.
2. **Learn by doing, honestly.** A number on its own teaches nothing. Every result should sit next to something to compare against — train vs. test, cross-validation, a "predict the mean" baseline — and come with a plain-language note on what it means and when not to trust it.
3. **Close the loop.** A trained model is not the end of the work. It should help you decide which experiment to run next: which variables actually matter, where the model is unsure, and which part of your design space you have not explored yet.

### The experiment loop

```text
  run experiments ──► CSV ──► Explore ──► Train ──► Understand ──► Plan next experiment
        ▲                                                                   │
        └───────────────────────────────────────────────────────────────────┘
```

| Loop step | What you ask | In ASCENDS today |
|-----------|--------------|------------------|
| Explore | Which inputs move my output at all? | Correlation step (Pearson, Spearman, MI, dCor) |
| Train | Can a model learn the relationship? | Train step, train/test metrics, cross-validation |
| Understand | Should I trust it? Why does it predict that? | Parity / confusion plots, SHAP, run report |
| Plan next | What should I test next? | Predict step: score candidate conditions before running them (see `examples/fatigue_inputs_sample50.csv`) |

Planned work toward closing the loop — baseline comparison, uncertainty-aware models, and next-experiment suggestions — is tracked in [docs/ROADMAP.md](docs/ROADMAP.md).

## What It Does

- Correlation analysis: Pearson, Spearman, MI, dCor
- Model training and prediction workflows
- Regression outputs with parity plots and SHAP feature importance
- Classification backend support with confusion matrix generation
- Guided GUI workflow steps: Correlation -> Train -> Predict
- Built-in regression and classification sample data starters
- Reproducible run artifacts in `runs/`

All processing runs locally — no data leaves your machine.

---

## For End Users — Portable Bundle

Download the archive for your platform from the Releases page, unpack it anywhere, and run:

| Platform | Launcher |
|----------|----------|
| Windows | Double-click `launch_gui.bat` |
| macOS | Double-click `launch_gui.command` |
| Linux | Use the developer setup below |

The browser opens automatically at `http://127.0.0.1:7777`.

> **First launch on Windows/macOS** may take 1–2 minutes while math libraries compile. Subsequent launches are fast.

The Windows and macOS bundles include Python and the package environment. End users do not need Python or `uv`.

---

## GUI Workflow

The GUI is organized as a three-step flow:

1. **Correlation**: upload a CSV, choose a target, and select input features.
2. **Train**: train a regression or classification model, review metrics and plots, then save the model.
3. **Predict**: apply a saved model to a new CSV file.

From the Home page, you can start immediately with bundled sample data:

- **Steel fatigue**, **Concrete strength**, and **Machine failure** are the featured samples; airfoil noise, building energy, Iris, and Boston housing are listed below them.
- Each dataset has a data card (source, license, column units, and what to learn from it): **About this data** on the Home page, and **About this data** in Explore.
- Boston housing is kept only as a lesson on questioning inputs: its `b` column is racially derived. See `examples/BostonHousing.card.json`.
- **Missions** (top bar) are short guided tasks; the matching lab walkthroughs are in [`tutorials/`](tutorials/README.md).

All processing runs locally in your browser-backed desktop session.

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
