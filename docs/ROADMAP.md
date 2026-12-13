# ASCENDS Roadmap

> Last updated: 2026-12-13 (v0.10.1). This file is the single checklist for planned work; `docs/TODO.md` points here.

## Design Philosophy

> **"Bring your experiment data. Learn machine learning by doing. Let the data tell you what to try next."**

ASCENDS is built for experimentalists — engineers, materials scientists, and students in lab courses — not for data scientists. Simplicity is a feature, not a limitation. The product is the experiment loop:

> **Run experiments → Explore → Train → Understand → Plan the next experiment → repeat.**

Every feature must pass at least one of these tests, and must not work against any of them:

1. **Own data** — Does it help a user get from *their* CSV to a first honest result quickly?
2. **Learn by doing** — Does it show the result next to a comparison (baseline, train vs. test, CV, another model) and explain in plain language what it means and when not to trust it?
3. **Next experiment** — Does it help the user decide what to measure, vary, or test next?

---

## How to read this roadmap

- Work is grouped into **phases** that follow the experiment loop. Finish a phase before starting the next unless an item says otherwise.
- Each item has an ID (`P1-03`) so commits, PRs, and notes can refer to it.
- **Done when** states the check that closes the item.
- Choices that shaped the plan are recorded under [Decisions](#decisions).
- Every phase ends with: tests pass (`uv run pytest -q`), lint passes (`uv run ruff check .`), saved runs from earlier versions still load, and `CHANGELOG.md` is updated.

| Phase | Theme | Status |
|-------|-------|--------|
| 0 | Direction and landing page | Done |
| 1 | Trustworthy foundations: bugs, model lineup, baselines | Next |
| 2 | Understand: one interpretation, better visuals, consistent UI | Planned |
| 3 | Plan next: uncertainty and next-experiment suggestions | Planned |
| 4 | Learn by doing: datasets, data cards, guided exercises | Planned |
| 5 | Ship: packaging, size, cleanup | Planned |
| — | Later / backlog | Parked |

---

## Phase 0 — Direction and landing page `Done`

- [x] **P0-01 Philosophy** — New motto and experiment loop in README and this roadmap `2026-12-12`
- [x] **P0-02 Home page redesign** — Hero with motto and loop diagram, four-step loop overview, practice dataset cards, "bring your own data" guide `2026-12-12`
- [x] **P0-03 Steel fatigue sample starter** — Fatigue dataset available from Home as the recommended sample `2026-12-12`

---

## Phase 1 — Trustworthy foundations `Next`

Goal: every number the user sees is correct, consistent between GUI, CLI, and report, and shown next to a baseline. Nothing new is taught on top of numbers we cannot trust.

### 1A. Bugs found in the learner review

- [x] **P1-01 Report interpretation drops metric insights** — GUI stores metrics as `R2`/`MAE`/`Accuracy`; `ascends/core/interpret.py` looks up `r2`/`mae`/`accuracy`, so R², overfitting, and MAE notes never appear in the report. Classification reports also never receive `class_counts`.
  - Done when: a Boston RF report shows R², train/test gap, and MAE notes; an imbalanced classification report shows the imbalance note; a regression test covers both.
- [x] **P1-02 XGBoost classification fails on text labels** — `XGBClassifier` rejects string classes (e.g. Iris `Name`) in GUI and CLI.
  - Done when: XGB (or its replacement, see P1-08) trains on Iris from both GUI and CLI, and predictions come back as the original labels.
- [x] **P1-03 SVR is misconfigured** — Target is not scaled and `C` is fixed, so SVR scores R² 0.62 on fatigue while linear scores 0.97.
  - Done when: SVR is either fixed (scaled target, sensible defaults) or removed by P1-08.
- [x] **P1-04 CV rules differ between GUI and CLI** — GUI runs 3-fold CV only at ≥300 rows (Iris gets none); CLI runs 5-fold at ≥10 rows and never prints the result.
  - Done when: one shared CV policy in `core`, used by GUI and CLI, CLI prints CV mean ± std, and small datasets get CV whenever folds are valid.
- [x] **P1-05 Seed default differs** — GUI defaults to seed 42, CLI to a time-based seed, so README commands do not reproduce GUI numbers.
  - Done when: both default to the same fixed seed; time-based seeding stays opt-in.
- [x] **P1-06 Overfitting rule always fires for random forests** — Train R² ≈ 0.98 is normal for RF, so the gap rule labels almost every RF run as overfitting.
  - Done when: the overfitting verdict uses CV vs. test (or model-aware thresholds) and an RF run with good CV is not flagged.
- [x] **P1-07 Classification shows regression-only models** — SVR, Lasso, and ElasticNet appear in the model list when Classification is selected.
  - Done when: the model list depends on the selected task.

### 1B. Model lineup

- [x] **P1-08 Curated model lineup** — Today four linear options give identical results (R² 0.720 on Boston, 0.965 on fatigue) and three tree ensembles overlap. Proposed set:

  | Model | Role for the learner |
  |-------|----------------------|
  | Linear / Logistic | Interpretable reference; "is the relationship simple?" |
  | Ridge (alpha chosen by CV) | Many correlated inputs, small data |
  | Random forest | First choice, little tuning |
  | Gradient boosting (HGB) | Best accuracy on larger tables |
  | Gaussian process (regression) | Small data, gives uncertainty (needed for Phase 3) |
  | k-nearest neighbors | Teaching contrast: "similar experiments give similar results" |

  - Done when: the GUI and CLI expose only the agreed set; each model has a one-line "when to use" note in the UI; old model names in saved runs still load and predict.
- [x] **P1-09 Scale inputs where the model needs it** — Logistic regression runs without scaling; scaled pipelines should be consistent across linear, KNN, GP.
- [x] **P1-10 Drop RidgeClassifier** — No `predict_proba`, so no ROC-AUC; lowest accuracy on Iris (0.83). Covered by P1-08 unless kept on purpose.

### 1C. Baselines and data checks

- [x] **P1-11 Baseline everywhere** — Show a "predict the mean" (regression) or "predict the most common class" (classification) score next to every metric in Train, the report, and the CLI.
- [x] **P1-12 Data quality diagnostics before training** — Detect missing values, outliers, constant or ID-like columns, and class imbalance; show warnings before the Train button. *(carried over from v0.4.x)*
- [x] **P1-13 Feature alignment warning in Predict** — Warn when prediction data has missing or extra columns compared with training (`data.py:align_to_features`). *(carried over from v0.4.x)*
- [x] **P1-14 Fix `iris_test.csv`** — All 12 rows are copies of training rows, which suggests a perfect score on "new" data. Replace with held-out rows or label it as a demo file.

### 1D. Code health needed by later phases

- [x] **P1-15 Promote correlation logic to `core`** — Move computation out of `gui_correlation_routes.py` and share it with the CLI. *(carried over from v0.5.0 / TODO)*
- [x] **P1-16 Unify task representation** — Apply `canonicalize_task()` at every entry point (server and CLI). *(carried over from v0.5.0)*
- [x] **P1-17 Replace silent exception handling** — 27 bare `except Exception:` blocks; log a warning instead of passing silently. *(carried over from v0.4.x)*
- [x] **P1-18 Confusion matrix label warning** — Pass the full label set so single-class test splits do not warn (seen in `test_split_cv_reliability.py`).

---

## Phase 2 — Understand `Planned`

Goal: the user can tell whether to trust the model and why it predicts what it predicts, with the same verdict on every screen.

### 2A. One interpretation

- [x] **P2-01 Single interpretation source** — Merge `ascends/gui_interpretation.py` and `ascends/core/interpret.py`. Today the Train screen calls R² ≥ 0.8 "Strong" while the report calls 0.7–0.9 "Good".
  - Done when: one module and one set of thresholds; Train screen, report, and CLI print the same verdict for the same run.
- [x] **P2-02 Plain-language metric explanations** — Each metric shows what it means, its unit, and how it compares with the baseline (P1-11).
- [x] **P2-03 SHAP direction, not just size** — Explain "higher X pushes the prediction up/down", not only a 6-digit importance number.
- [x] **P2-04 SHAP multi-class fix** — Average absolute SHAP values across classes for multi-class classification (`explain.py:save_default_shap_plot`). *(carried over from v0.4.x)*

### 2B. Visuals that teach

- [x] **P2-05 Feature vs. target scatter in Explore** — Click a feature to see its scatter plot with the target, so Pearson vs. MI differences become visible.
- [x] **P2-06 Residual plot** — Residuals vs. predicted value next to the parity plot.
- [x] **P2-07 Learning curve** — Score vs. number of training rows: "would more experiments help?"
- [x] **P2-08 Model comparison** — Run several models on the same split and show one table and one chart; later, compare saved runs side by side. *(model comparison view carried over from v0.6.0)*

### 2C. Consistent UI

- [x] **P2-09 Rename steps to the loop** — Tabs and page titles become Explore / Train / Understand / Plan next to match Home.
- [x] **P2-10 Apply the Home visual language to every page** — Same type scale, colors, buttons, and card style on Correlation, Train, Predict, and report. *(UI refresh pass carried over from TODO)*
- [x] **P2-11 Train page reads top to bottom** — Replace the four side-by-side panels with setup → result → explanation order.
- [x] **P2-12 Tooltips for setup choices** — Test size, seed, and "Resample each run" explain what they do and why they matter.
- [x] **P2-13 Hide absolute file paths** — Correlation shows `/Users/...` for the loaded file; show the file name only.

### 2D. Front-end stack (supports 2B and 2C)

- [x] **P2-14 Partial page updates with htmx** — Vendor htmx (no build step, works with Jinja and the current CSP) so changing a model or a setting does not reload the whole page. *(replaces "Frontend modernization: TypeScript + Tailwind")*
- [x] **P2-15 Interactive charts** — Vendor an offline chart library (e.g. Plotly.js) for hover and click on parity, scatter, and SHAP plots; keep matplotlib for report and PNG export.

---

## Phase 3 — Plan next `Done (Windows check with P5-06)`

Goal: a trained model helps the user choose the next experiment.

- [x] **P3-01 Uncertainty in predictions** — Gaussian process (from P1-08) returns mean ± standard deviation; random forest can report spread across trees.
  - Done when: Predict shows an uncertainty column for models that support it and says so plainly for models that do not.
- [x] **P3-02 Rank candidate conditions** — In Predict, sort candidates by predicted value (exploit) and by uncertainty (explore), with a short explanation of the trade-off.
- [x] **P3-03 Candidate demo with fatigue** — Use `examples/fatigue_inputs_sample50.csv` as the worked example: train on fatigue, score 50 untested steels, pick the next three to test.
- [x] **P3-04 Out-of-range warning** — Flag candidate rows outside the training range of any input ("the model is guessing here").
- [x] **P3-05 Probability output for classification** — Show class probabilities in GUI Predict and add `--with-proba` to the CLI when the model supports `predict_proba`. *(carried over from v0.7.0 / TODO)*
- [x] **P3-06 Generate candidates** — Optional: build a candidate grid or random sample from input ranges the user sets, instead of requiring a prepared CSV.
- [ ] **P3-07 Neural network ensemble (Advanced)** — Shown only when the user turns on Advanced mode.
  - One scikit-learn-compatible estimator that trains an ensemble of small networks (e.g. 10) and reports mean ± spread as uncertainty, feeding P3-01/P3-02.
  - Engines: Apple MLX on the GPU when running on an Apple Silicon Mac with macOS 14+; scikit-learn MLP on the CPU everywhere else (Windows, Intel Macs, older macOS). The UI states which engine ran.
  - Trained weights are saved as NumPy arrays, so a model trained on a Mac GPU predicts on any machine without MLX.
  - Shows a live train/validation loss curve so learners can watch overfitting happen.
  - Advanced settings: layers, width, learning rate, epochs, ensemble size; sensible defaults for intermediate users.
  - Dependency: `mlx` with a marker for macOS arm64 only (about +50–80 MB download, +245 MB on disk, measured 2026-12-12). No PyTorch.
  - Done when: the same run works on a Mac GPU and on Windows CPU, the saved model predicts on both, and CV/baseline/SHAP behave as for other models.
  - Status (2026-12-12): done on macOS. MLX 0.32.5 (macOS arm64 only) trains on the GPU with the same accuracy as the CPU engine, and a GPU-trained model predicts where mlx cannot be imported. Measured: the CPU is faster below roughly 10,000 rows or width 128, so "Auto" picks the engine by job size and the UI says why. Remaining: run it on a real Windows machine (with P5-06).

---

## Phase 4 — Learn by doing `Done`

Goal: a student can learn the loop without a teacher in the room.

- [x] **P4-01 Data cards** — For each bundled dataset: source, license, column meanings and units, target, and "what you can learn from it". Shown in the GUI and stored next to the CSV.
- [x] **P4-02 Boston housing decision** — Replace with a dataset without the racially derived `b` column (e.g. California housing), or keep it as an explicit lesson on questioning inputs.
- [x] **P4-03 More engineering datasets** — Candidates: concrete compressive strength, airfoil self-noise, building energy efficiency, combined-cycle power plant. Check each license before bundling.
- [x] **P4-04 Imbalanced classification example** — An engineering pass/fail or defect dataset where accuracy is misleading and F1 matters.
- [x] **P4-05 In-app guided missions** — Short task cards, e.g. "train Linear on one input, then RF on all inputs — what changed?", "overfit on purpose", "question the top SHAP feature".
- [x] **P4-06 `tutorials/` walkthroughs** — Markdown walkthroughs that match the missions, usable in a lab course.
- Notes (2026-12-12): Boston was replaced as the default regression sample by concrete strength and kept as a lesson (P4-02). Added concrete, airfoil self-noise, building energy efficiency, and AI4I machine failure, all CC BY 4.0 from the UCI repository (P4-03/04). F1, precision, and recall are now macro averages so a rare class counts; with weighted F1 the always-"ok" baseline scored 0.95. Nine missions with matching walkthroughs; every claim in their notes was measured with seed 42.

---

## Phase 5 — Ship `In progress`

- [ ] **P5-01 Validate bundles on clean machines** — Double-click launch on clean Windows and macOS; document Gatekeeper and SmartScreen prompts. *(carried over from v0.6.0 / TODO)*
- [x] **P5-02 Beginner install and launch guide** — One page for Windows and macOS first-time users. *(carried over from TODO)*
- [ ] **P5-03 Bundle size** — Measured 2026-12-12: about 150 MB download / 510 MB on disk today. Targets: Windows ≤ 140 MB download; macOS (with MLX) ≤ 210 MB download. Strip `tests/` folders from site-packages (about 50 MB on disk) and caches; clean duplicate `dist` outputs. numba + llvmlite (about 127 MB on disk) stay while SHAP is used. Revisit the XGBoost dependency once no saved runs need it. *(carried over from TODO)*
  - Status 2026-12-12 (macOS arm64): zip 232 MB, over the 210 MB target by 22 MB. Done: zip entries are now compressed (they were stored uncompressed: 753 MB), test suites, caches, and stubs removed from site-packages and the bundled standard library (84 MB). Largest remaining: MLX GPU kernels `mlx.metallib` (225 MB on disk, 73 MB zipped; needed for GPU training), llvmlite (112 MB, 37 MB zipped; needed by SHAP via numba), scipy 69 MB. Candidates: drop XGBoost (10 MB) once no saved runs need it; MLX headers and CMake files (5 MB). Windows not yet measured.
- [ ] **P5-07 Unzip-and-run packaging** — Beginners download one zip, unzip, and double-click one clearly named launcher.
  - Precompile Python bytecode at build time; launchers currently set `PYTHONDONTWRITEBYTECODE=1` with no precompiled `.pyc`, which likely recompiles on every launch. Measure startup before and after.
  - Keep the launcher folder clean: one launcher, one short "Start here" text, everything else in a subfolder.
  - Code signing: macOS Developer ID signing and notarization, Windows code-signing certificate, so Gatekeeper and SmartScreen do not block first launch. Until then, a screenshot guide for "right-click → Open" and "More info → Run anyway".
  - Status 2026-12-12: layout, precompile, and the screenshot-free guide (docs/INSTALL.md, START HERE.txt) are in the build scripts. `bundle/finish_bundle.py` strips tests/caches/stubs, writes unchecked-hash `.pyc`, and import-checks the result. On a copy of the dev environment, importing the app took 2.6 s with precompiled files and 4.8–10.4 s without. macOS arm64 bundle built and tested from a fresh unzip on 2026-12-12: zip 232 MB, 705 MB on disk; first start 13.6 s, later starts 1.4 s (before this work: 35 s and 3.3 s); no .pyc written at run time; correlation with dCor, RF, SHAP, NN, gradient boosting, and MLX on the GPU all ran. Open: Windows build, and code signing.
- [x] **P5-04 Remove dead front-end experiments** — `/ui-lab`, `static/ts/`, `static/css/tw-poc.css`, `static/js/ui-lab.js`, and stub files `static/css/app.css`, `templates/index.html`, `templates/table.html`. *(closes the TypeScript + Tailwind PoC from TODO)*
- [ ] **P5-05 App factory** — Convert `ascends_server.py` wiring into an app factory if tests or packaging need it. *(carried over from v0.5.0)*
- [ ] **P5-06 Windows readiness** — Audit done 2026-12-12; fix after Phases 1–4 so new code is covered too. Findings:
  - CSV files saved by Excel on Korean Windows are cp949 (Western: cp1252, or UTF-8 with BOM); pandas assumes UTF-8 and fails. Add one encoding-tolerant reader for every user CSV (GUI upload, GUI predict upload, CLI `--csv`, saved `csv_path`) and normalize uploads to UTF-8.
  - `open()` calls without `encoding=` in `cli_parity.py`, `core/predict.py`, `core/train.py`, `core/reporting.py`.
  - Console output with non-ASCII (`cli_gui.py` prints an emoji) can crash when output is redirected on Windows; reconfigure stdout/stderr or keep CLI output ASCII; set `PYTHONUTF8=1` in `scripts/run_gui.bat`, `scripts/run_gui.ps1`, and the bundle's `launch_gui.ps1`.
  - `bundle/make_bundle.ps1` and `test/test.ps1` contain non-ASCII characters without a BOM; Windows PowerShell 5.1 misreads them. Make them ASCII-only.
  - No `.gitattributes`: add `*.bat`/`*.cmd`/`*.ps1` as CRLF and `*.sh` as LF.
  - `slugify_name` allows Windows reserved names (`CON`, `NUL`, `AUX`, `PRN`, `COM1`–`COM9`, `LPT1`–`LPT9`) as run folder names.
  - `RUNS_DIR = Path("runs")` depends on the working directory; launchers `cd` to the project root, but a shortcut started elsewhere would scatter runs.
  - CI runs only on Ubuntu; add `windows-latest` to the test matrix.
  - Done when: the CI suite passes on Windows, a cp949 CSV from Excel loads in GUI and CLI, and the bundle launches on a clean Windows machine (with P5-01).
  - Status 2026-12-12: code fixes done on macOS. `ascends/utils/csv_io.py` reads UTF-8 (with or without BOM), cp949, and cp1252 at every entry point and stores uploads as UTF-8; cp1252 bytes that also decode as cp949 (such as "°C") are told apart by checking for KS X 1001 syllables. Explicit UTF-8 on file opens, CLI output never crashes on unencodable characters, `PYTHONUTF8=1` in all Windows launchers, ASCII-only `.ps1`/`.bat`, `.gitattributes`, reserved run names get a suffix, runs anchored to the app folder (`ASCENDS_RUNS_DIR` overrides), CI matrix includes `windows-latest`. Open: the first Windows CI run, and a clean-machine launch with P5-01.

---

## Later / backlog

Parked until Phases 1–3 are done. Each must still pass the three philosophy tests.

- [ ] **Hyperparameter tuning** — One "Tune" button; quick search first, Optuna only if needed. *(carried over from v0.6.0 / TODO)*
- [ ] **Time-series split in GUI** — Time-based split already exists in core. *(carried over from v0.7.0)*
- [ ] **Optional LLM interpretation** — Richer explanations via the Claude API; offline rule-based text stays the default. *(carried over from v0.7.0)*

---

## Decisions

Accepted by the project lead on 2026-12-12.

| ID | Question | Decision |
|----|----------|----------|
| P1-08 | Final model lineup; keep XGBoost? | Six models listed in P1-08. XGBoost leaves the lineup for new runs; the package stays installed so earlier saved XGBoost runs still load. Removing the dependency is reviewed under P5-03. |
| P2-14 | Partial page updates | htmx, vendored |
| P2-15 | Interactive chart library | Plotly.js, vendored for offline use |
| P4-02 | Boston housing | Replace as the default sample; keep only as an optional "question your inputs" lesson |
| P3-07 | Neural networks and GPU | Advanced-only neural network. CPU engine (scikit-learn MLP) everywhere; Apple MLX GPU engine on Apple Silicon Macs, shipped inside the regular macOS bundle (no separate download). PyTorch is out: 616 MB installed on macOS, and GPU on Windows would need multi-GB CUDA builds. |
| P5-07 | Packaging | One zip per platform, unzip and double-click; no Python or uv needed on the target machine. Size targets in P5-03. |

---

## Completed (history)

- [x] Run report: auto-generated `report.html` with metrics, plots, SHAP, rule-based interpretation `v0.4.1 · 2026-04-11`
- [x] Loading spinner for Train / SHAP / Correlation `v0.4.2 · 2026-04-11`
- [x] Prediction feature alignment fix `v0.4.3 · 2026-05-05`
- [x] Dependency security refresh `v0.4.3 · 2026-05-05`
- [x] Split `ascends_server.py` into router files `v0.5.0 · 2026-05-06`
- [x] Move plotting and run-registry helpers out of `ascends_server.py` `v0.5.0 · 2026-05-06`
- [x] Self-contained Windows/macOS bundles and macOS double-click launcher `v0.5.0 · 2026-05-06`
- [x] SHAP beeswarm as default GUI view `v0.5.0 · 2026-05-06`
- [x] Classification GUI support, SHAP dual view, 50 MB upload limit, path traversal fix, `LAST_TRAIN` cache cap, assorted cleanup `v0.4.0 · 2026-04-11`
- [x] Reliability release: artifact interoperability tests, CI, saved-run schema v2, shared model factory `v0.9.0 · 2026-07-15`
- [x] Learn-by-doing release: experiment-loop step pages, baselines and data checks, uncertainty-ranked Plan next, neural-network ensemble with Apple MLX, missions and data cards, Windows-ready CSVs and CI, one-launcher bundles `v0.10.0 · 2026-12-12`
- [x] Laptop-friendly layout: main buttons on the first screen of a 1366×768 laptop, sticky step tabs, Missions moved out of the step tabs, Plan next matches the saved model to the current target `v0.10.1 · 2026-12-13`
