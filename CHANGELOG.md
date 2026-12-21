# Changelog

## [Unreleased]

## [0.10.2] - 2026-12-21

### Fixed (Codex)

These six review fixes were implemented by Codex on top of Claude's v0.10.1 implementation (baseline commit `53563f5`). The regression tests in `test/test_codex_review_fixes.py` identify this repair round; they do not attribute the pre-existing v0.10.0/0.10.1 features to Codex.

- Numeric prediction inputs are converted explicitly; invalid or non-finite values raise an error instead of becoming zero-filled model features.
- Workspace paths are validated before manifest access to prevent traversal or symlink escapes; saved-report paths receive the same containment protection.
- Neural-network estimators reject non-finite input and invalid training dimensions instead of silently producing a class or truncating targets.
- Integer candidate generation stays within the requested bounds and rejects ranges containing no feasible integer.
- Multiclass nominal associations no longer depend on class names. Pearson/Spearman aggregate absolute one-vs-rest scores; distance correlation uses a one-hot class representation. Binary signed scores and regression semantics are preserved. Recompute earlier multiclass correlation results; saved prediction models remain loadable.
- GUI prediction restores training-time column names after case-insensitive matching.

## [0.10.1] - 2026-12-13

### Changed

- Step tabs stay at the top while a page scrolls, and step pages use more of a wide screen with a shorter header.
- Train: the Train button stays in view while the settings are on screen; the settings fit on one row.
- Explore: the three panes fit the window without a sideways scrollbar, the page returns to where you clicked after each column change or run, and "Next: Train a model" appears once correlations are shown.
- Home: practice datasets come right after the introduction.
- Missions left the step tabs: a quiet link at the right end of the tabs, and three missions on Home after the practice datasets.
- Plan next starts with the newest saved model for the current target, or says to save one first; it never preselects a model for another dataset.
- Understand scrolls each new result (feature effects, learning curve, comparison) into view, and static plots fit a laptop screen.
- Explore column lists drop the bullets and use smaller buttons, so column names are not cut off; hover shows a long name in full.
- Laptop screens (768–860 px tall): a one-line page header, a shorter Home introduction, charts sized to the window, and the first rows of the data table folded away once a target is set, so the main button is on the first screen.

### Removed

- Explore: the Top-K box, the unused "Use Top-K as Inputs" button, and the empty chart list.

### Fixed

- Neural-network settings showed for every model in advanced mode, not only for the neural-network ensemble.

## [0.10.0] - 2026-12-12

### Added

- Korean and Western Excel CSV files (cp949, cp1252, UTF-8 with BOM) load in the GUI and CLI; uploads are stored as UTF-8.
- `docs/INSTALL.md`: first-time install and launch guide for Windows and macOS, including the one-time SmartScreen and Gatekeeper prompts.
- CI also runs on Windows.
- Missions: nine 10–15 minute guided tasks (overfit on purpose, catch a leak, when accuracy lies, question the top feature, plan the next three experiments, and more). A mission opens its dataset and keeps a checklist on every step page; "What to look for" stays hidden until asked for. Matching lab walkthroughs in `tutorials/`.
- Data cards: every bundled dataset has `<name>.card.json` with source, license, citation, column units and meanings, and teaching notes, shown on the Home page, at `/data/<kind>`, and in Explore.
- New practice datasets (CC BY 4.0, UCI): concrete compressive strength, airfoil self-noise, building energy efficiency, and AI4I machine failure (imbalanced: 3.4% failures).
- Plan next ranks candidate conditions three ways: exploit (best predicted), explore (most uncertain), and balance (prediction + one standard deviation). A chart plots every candidate by prediction and uncertainty.
- Uncertainty for Gaussian process (its standard deviation), random forest (spread across trees), and the neural-network ensemble; models without it say so.
- Candidates outside the training range are flagged, in the GUI and as a CLI warning. Saved models now record each input's training range.
- Class probabilities and a confidence column in Plan next; `ascends predict --with-proba` in the CLI. `--uncertainty` and `--goal` add spread, ranks, and the range check to the CSV.
- Generate candidates inside ranges you choose (Latin hypercube or grid) instead of preparing a CSV.
- "Try the fatigue example" in Plan next trains a fatigue model and scores 50 untested steels in one click.
- Advanced mode on Train: a neural-network ensemble (`--model nn` in the CLI) with layers, width, learning rate, epochs, and ensemble size, a live loss curve while it trains, and a training/validation loss chart afterwards. Weights are saved as NumPy arrays, so a saved model predicts on any machine. On Apple Silicon Macs it can train on the GPU with Apple MLX (`mlx` is installed only there); "Auto" uses the GPU only for jobs large enough to benefit, since the CPU is faster on small tables.
- Interactive charts (Plotly.js 4.3.1, vendored for offline use): parity, residuals, Explore scatter, model comparison, and feature importance, with hover showing the data row. PNGs remain for reports.
- Train and Understand actions update only the part of the page that changed (htmx 2.0.11, vendored), so the page no longer reloads and jumps to the top.
- Four step pages that follow the experiment loop: 1 Explore, 2 Train, 3 Understand (new), 4 Plan next. Each opens with the question it answers.
- Understand page: verdict and metric meanings, feature effects with direction ("higher X pushes the prediction up"), learning curve ("would more experiments help?"), and a comparison of every model on the same split.
- `ascends compare` runs the same model comparison from the CLI.
- Explore: pick any input to see it plotted against the target.
- Train: residual plot next to the parity plot, and a short explanation under every setting.
- New philosophy and home page: practice datasets with a question to answer, an experiment-loop diagram, and a checklist for bringing your own data.
- Every result is compared with a baseline (always predict the training mean, or the most common class) in the GUI, CLI, metrics.csv, and the report.
- Data check on the Train page: missing values, ID-like, constant and text inputs, rare extreme values, duplicate rows, too few rows per input, class imbalance, and targets that look like the wrong task.
- Predict (GUI and CLI) reports columns matched ignoring case and columns the model ignores.
- Model picker explains when to use each model and only lists models valid for the chosen task.

### Changed

- Faster first start: distance correlation (dcor) is imported only when used, since it compiles numba code on import. macOS bundle: first start 35 s → 13.6 s, later starts 3.3 s → 1.4 s.
- Bundles: the unzipped folder now holds only **Start ASCENDS** and `START HERE.txt`; everything else is in `app/`. Python files are precompiled at build time, and test suites and caches are removed from the package environment.
- Saved runs are kept next to the app (`runs/` beside `workspace/`) instead of the folder ASCENDS was started from; `ASCENDS_RUNS_DIR` overrides.
- Concrete strength replaces Boston housing as the sample regression dataset. Boston stays as a lesson on questioning inputs (its `b` column is racially derived).
- F1, precision, and recall are macro averages (every class counts equally). Weighted averages let an always-majority baseline look good on imbalanced data. Scores from earlier saved runs are not comparable.
- One verdict scale (Worse than baseline / Weak / Moderate / Good / Very good / Suspiciously perfect) on the Train page, Understand page, report, and CLI.
- Train reads top to bottom (data → settings → result) instead of four side-by-side panels, and shows the last result when you come back.
- Multi-class SHAP plots show every class instead of only the first.
- Explore shows the file name instead of the full path.
- Model lineup: random forest, linear/logistic, ridge (auto-tuned), gradient boosting, Gaussian process, and k-nearest neighbors. Lasso, elastic net, SVR, and XGBoost leave the menu but old saved runs still load; the CLI warns when one is used.
- GUI and CLI share one cross-validation policy (5 folds on training rows, stratified for classification) and default seed 42, so the same data gives the same numbers in both.
- Correlation scores come from one core implementation shared by the GUI and CLI; mutual information is now repeatable.
- Task names (r/c, regression/classification and aliases) are read the same way everywhere.
- examples/iris.csv no longer contains the 12 rows of examples/iris_test.csv, so the prediction example uses unseen data (138 training rows).

### Fixed

- macOS bundle zips were stored uncompressed (753 MB); they are compressed now (232 MB).
- Models trained from the CLI showed "—" for score and date in the saved-models list.
- Training no longer blocks the server, so other pages respond while a model trains.
- Browsers kept running old JavaScript and CSS after an update; static files now carry a version in their URL.
- Saving a model removed the training result from the page.
- `frame-ancestors` is now sent as an HTTP header (browsers ignore it in a `<meta>` tag).
- Running SHAP dropped parts of the training result from the page; a retrained model could show the previous model's SHAP plot.
- The "reset selections?" confirmation on Explore never appeared (blocked by the Content-Security-Policy).
- Report insights were dropped when metric names were upper-case, and good results such as "no significant overfitting" were flagged as warnings.
- Iris got no cross-validation in the GUI.
- Confusion matrices for single-class test splits warned and could mislabel axes.
- Skipped steps (ROC-AUC, previews, SHAP tables, run listing) are logged instead of failing silently.

## [0.9.0] - 2026-07-15

### Added

- Added tracked reliability tests for GUI/CLI artifact interoperability, correlation edge cases, small or imbalanced datasets, prediction path containment, SHAP preprocessing, and model consistency.
- Added GitHub Actions checks for the locked environment, Ruff, and the public test suite.

### Changed

- Saved-run schema version 2 records both raw input columns and encoded model features. Existing manifests remain supported.
- GUI and CLI model names now use one shared model factory. New CLI random-forest and scaled linear-model runs therefore use the established GUI defaults; existing saved models are unaffected.
- GUI SHAP now applies the same numeric coercion and invalid-row filtering used during training.

### Fixed

- Fixed CLI prediction for models trained with categorical input columns and enabled GUI prediction from CLI-created runs.
- Fixed classification correlation with string targets and missing values.
- Fixed uncaught split and cross-validation failures for small datasets, singleton classes, and test partitions that cannot contain every class.
- Prevented prediction and download paths from escaping the saved-runs directory.

## [0.8.3] - 2026-06-15

### Fixed

- GUI Correlation and Training now skip likely ID/index input columns and fully non-numeric input columns at run time instead of failing or dropping all affected rows.
- Classification targets may remain text labels while unsafe input columns are excluded with visible notices.

## [0.8.2] - 2026-05-29

### Fixed

- Bundle launchers now isolate from the host shell's Python environment (`PYTHONPATH`, `PYTHONHOME`, `VIRTUAL_ENV`, conda env vars). Previously, macOS users with existing Python setups could see import or initialization failures when double-clicking `launch_gui.command`. Applies to generated `.sh`, `.command`, `.bat`, and `.ps1` launchers.
- Correlation page now respects the task saved in the workspace manifest. Starting from sample classification data no longer shows Regression preselected.

### Added

- Added a Home tab to the workflow navigation for quick return to the start page.
- Added `examples/iris_test.csv` as a companion prediction input for the iris classification example.

## [0.8.1] - 2026-05-24

### Added

- Added GUI workflow step indicators for Correlation, Train, and Predict with completion state.
- Added Home page starters for bundled regression and classification sample data.
- Added a saved-model delete confirmation step so the first click no longer deletes a run.
- Added sample-specific Train defaults so the classification example opens with Classification selected.

### Changed

- Simplified core GUI page titles and workflow labels to Correlation, Train, and Predict.
- Bumped the project version to 0.8.1 for the Phase 4 workflow visibility release.

## [0.8.0] - 2026-05-22

### Added

- Added dataset summary cards on the Correlation page with row, column, type, and missing-value counts.
- Added conservative metric interpretation labels for regression and classification training results.
- Added 3-fold cross-validation summaries for GUI training when data size and class balance allow it.
- Added explicit CV-unavailable warning messages for small datasets and class imbalance.
- Added plot reading guidance for parity plots, confusion matrices, and reports.
- Added ML metric help text for Train and Report views.

### Changed

- Updated Train loading copy to mention cross-validation.
- Bumped the project version to 0.8.0 for the Phase 3 result interpretation release.

## [0.7.0] - 2026-05-22

### Added

- Added a Train page guidance banner when no workspace is active.
- Added "from Correlation step" indicators for Train page inputs and target.
- Added a confirmation prompt before replacing an existing Correlation workspace CSV.
- Added estimated-time hints to Training, SHAP, Correlation, and Predict loading overlays.
- Added recovery links to GUI error notices.
- Introduced design tokens (`:root` CSS variables) for colors, spacing, radius, shadows, and typography.
- Added button hierarchy (`.btn-primary`, `.btn-danger`, `.btn-ghost`) and applied it to core GUI actions.
- Added semantic notice classes (`.notice-success`, `.notice-warning`, `.notice-error`, `.notice-info`).

### Changed

- Centralized GUI error message formatting through `gui_messages.friendly_error()`.
- Surfaced previously silent data cleanup actions: dropped rows, constant-column exclusion, stratify fallback, and non-ASCII column warnings.
- Bumped the project version to 0.7.0 for the Phase 2 user guidance release.

### Changed (internal)

- Migrated frequently repeated inline styles in Train, Correlation, and Predict templates to utility classes.
- Applied a shared typography scale to body text, headings, and card titles.

### Removed

- The `/ui-lab` page and the TypeScript/Tailwind proof of concept, plus empty stub templates and stylesheets.
- Removed the duplicate "Switch View" SHAP control from the Train page.

## [0.6.0] - 2026-05-22

### Removed (BREAKING)

- Removed `--tune` and `--tune-trials` CLI options because tuning was never wired.
- Removed the no-op Tuning select control from the GUI Train page.
- Removed the unused `core/tune.py` stub.

### Changed (BREAKING)

- Changed `model=ridge` classification to use `sklearn.linear_model.RidgeClassifier` instead of `LogisticRegression`. Existing saved models still load and predict, but re-training `model=ridge` produces different estimator behavior.
- Ridge classification may omit ROC-AUC from `metrics.csv` because `RidgeClassifier` does not provide `predict_proba`.

### Changed

- Bumped the project version to 0.6.0 for the Phase 1 reliability recovery release.

### Changed (internal)

- Updated `train_eval()` to return CV metrics, fitted model, and features only. Final train/test metrics are computed once in `train_model()`.

### Fixed

- Fixed `split_train_test` so random splitting applies `stratify_col` when class counts allow it.
- Added clear missing-column messages for correlation and train pages when selected columns are absent from the CSV.
- Added prediction-path warnings when encoded prediction columns are ignored because they were not present during training.
- Removed duplicate `.input`/`.select` CSS rules that forced all inputs toward stale styling and fixed width.
- Added visual styling for the active GUI tab.

### Added

- Added `split` metadata to new `manifest.json` files, including method, test size, and stratify column. Older manifests still work through fallback behavior.

## 0.5.0 - 2026-05-06

### Added

- Added self-contained Windows/macOS bundle launchers that run from bundled Python without requiring target users to install Python or `uv`.
- Added macOS `launch_gui.command` for Finder double-click startup.
- Added browser auto-open support for the GUI via `ascends gui --open-browser`.

### Changed

- Bumped the project version to 0.5.0 after the GUI route modularization work.
- Made SHAP beeswarm the default GUI view when Tree SHAP is available.
- Split the CLI command implementations into focused `ascends/cli_*` modules.
- Disabled reload mode in end-user launcher scripts.
- Updated portable bundle filenames to include OS and architecture.
- Updated bundle documentation to make `uv` a build-time tool only for release bundles.
- Made the Unix bundle script fail fast on Linux instead of trying to copy `/usr` as a Python runtime.

## 0.4.3 - 2026-05-05

### Fixed

- Removed a redundant CLI prediction preflight that could fail before the shared prediction core handled saved-model compatibility.
- Fixed prediction feature alignment so prediction CSVs are aligned to the saved training feature order.
- Added regression coverage for prediction alignment and positive MAE reporting.

### Security

- Updated locked vulnerable dependencies reported by `pip-audit`.
- Kept dependency churn limited to the vulnerable packages and the required FastAPI/Starlette compatibility path.

### Changed

- Split the monolithic FastAPI server into focused GUI router modules:
  - correlation routes
  - prediction routes
  - SHAP routes
  - saved run, report, and delete routes
  - train selection route
  - train execution route
- Moved plotting helpers and saved-run registry helpers out of `ascends_server.py`.
- Reduced `ascends_server.py` to app setup, shared manifest wiring, page routes, and router registration.
- Added a Starlette 1.0-compatible template wrapper while preserving existing template call sites.
- Excluded `archive/lunch_and_learn` from version control and removed the local archive copy.

## 0.4.2 - 2026-04-11

### Added

- Added loading spinner overlay for slow GUI operations such as Train, SHAP, and Correlation.

### Fixed

- Reworked Windows portable bundle startup around a bundled `uv.exe`.
- Bundled a Python distribution for Windows to reduce target-machine setup friction.
- Patched Windows bundle issues related to numba/MAX_PATH and startup reliability.

### Changed

- Updated README bundle instructions and current developer workflow.
- Removed obsolete Windows handoff documentation after the bundle rewrite.

## 0.4.1 - 2026-04-11

### Added

- Added saved-run `report.html` generation with rule-based interpretation.
- Added live report preview without requiring Save Model first.
- Included metrics, parity/confusion plots, SHAP importance, and interpretation text in reports.

## 0.4.0 - 2026-04-11

### Added

- Added classification GUI backend support with confusion matrix output.
- Added SHAP dual-view support for ASCENDS bar plots and default SHAP plots.
- Added a 50 MB CSV upload size limit.

### Fixed

- Fixed `/predict/download` path traversal risk.
- Fixed duplicate correlation `top_k` parsing that could overwrite settings.
- Removed unreachable response code and duplicate helper definitions.
- Fixed saved-run naming race condition.
- Capped the in-memory `LAST_TRAIN` cache at 20 entries.

## 0.3.0

### Changed

- Stabilized the standard GUI startup profile.
- Updated bundle naming to include version and build date.
- Simplified dependency and script workflows around the default `uv sync` path.
- Moved install and run scripts into `scripts/`.

## Initial Scaffold

### Added

- Created the initial FastAPI GUI and CLI structure.
