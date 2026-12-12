# ASCENDS Roadmap

> Last updated: 2026-12-12 (v0.9.0)

## Design Philosophy

> **"Bring your experiment data. Learn machine learning by doing. Let the data tell you what to try next."**

ASCENDS is built for experimentalists — engineers, materials scientists, and students in lab courses — not for data scientists. Simplicity is a feature, not a limitation. The product is the experiment loop:

> **Run experiments → Explore → Train → Understand → Plan the next experiment → repeat.**

Every feature must pass at least one of these tests, and must not work against any of them:

1. **Own data** — Does it help a user get from *their* CSV to a first honest result quickly?
2. **Learn by doing** — Does it show the result next to a comparison (baseline, train vs. test, CV, another model) and explain in plain language what it means and when not to trust it?
3. **Next experiment** — Does it help the user decide what to measure, vary, or test next?

---

## Next — Experiment Loop Overhaul

> Direction set 2026-12-12. Detailed scope is still to be agreed; items below are the candidate list from the learner-perspective review.

- [ ] **Curated model lineup** — Replace near-duplicate options with a short, explainable set; each model gets a one-line "when to use" note; hide models that do not apply to the selected task
- [ ] **Baseline everywhere** — Show a mean / majority-class baseline next to every metric
- [ ] **Uncertainty-aware models** — Add a model that reports prediction uncertainty (e.g. Gaussian process) so the user can see where the model is unsure
- [ ] **Next-experiment suggestions** — Rank candidate conditions by predicted value and by uncertainty (exploit vs. explore), starting from the existing Predict step
- [ ] **One interpretation source** — Merge the GUI and report interpretation rules so the same run gets the same verdict everywhere
- [ ] **Learning datasets with data cards** — Promote the steel fatigue example, document every sample's columns, units, source, and "what you can learn from it"
- [ ] **Guided exercises** — Short in-app missions and `tutorials/` walkthroughs (first model, overfitting on purpose, questioning SHAP)

---

## v0.4.x — Stability & UX

- [x] **Run Report** — Auto-generate `runs/<name>/report.html` on Save Model; add Report button in ML Models panel `v0.4.1 · 2026-04-11`
  - Includes: metrics, parity/confusion plots, SHAP importance, rule-based interpretation text
  - Interpretation module: `ascends/core/interpret.py` — scenario-based rules for R², MAE, overfitting, F1, class imbalance, etc.
- [x] **Loading spinner** — Show progress indicator during Train / SHAP / Correlation runs `v0.4.2 · 2026-04-11`
- [x] **Prediction feature alignment fix** — Align prediction CSVs to saved training feature order and add regression coverage `v0.4.3 · 2026-05-05`
- [x] **Dependency security refresh** — Update vulnerable locked dependencies with minimal churn and preserve Starlette template compatibility `v0.4.3 · 2026-05-05`
- [ ] **Data quality diagnostics** — Auto-detect missing values, outliers, class imbalance; surface warnings before training
- [ ] **Feature alignment warning** — Warn user when prediction data has different features than training (`data.py:align_to_features`)
- [ ] **SHAP multi-class fix** — Average absolute SHAP values across classes for multi-class classification (`explain.py:save_default_shap_plot`)
- [ ] **Broad exception handling cleanup** — Replace `except Exception: pass` with `logger.warning()` throughout

---

## v0.5.0 — Architecture Cleanup & Portable Release

> GUI route splitting and first-pass self-contained Windows/macOS bundle work were completed in v0.5.0. Remaining work should focus on shared domain logic, typing, and real-machine release validation.

- [x] **Split `ascends_server.py`** — Move correlation / train / predict flows into separate router files `v0.5.0 · 2026-05-06`
- [x] **Move plotting/run-registry helpers** — Move GUI plotting and saved-run registry helpers out of `ascends_server.py` `v0.5.0 · 2026-05-06`
- [x] **Self-contained Windows/macOS bundles** — Build release launchers around bundled Python, not target-machine Python/uv `v0.5.0 · 2026-05-06`
- [x] **macOS double-click launcher** — Generate `launch_gui.command` for Finder startup `v0.5.0 · 2026-05-06`
- [x] **SHAP beeswarm default** — Make the SHAP beeswarm the default GUI explanation view when Tree SHAP is available `v0.5.0 · 2026-05-06`
- [ ] **Promote correlation domain logic** — Move correlation computation from GUI router into `ascends/core/correlation.py` and share with CLI
- [ ] **Unify `task` representation** — Consistently apply `canonicalize_task()` at all entry points (server + CLI)
- [ ] **App factory cleanup** — Convert `ascends_server.py` wiring into a cleaner app-factory pattern if needed for tests/packaging

---

## v0.6.0 — Model Insight

- [ ] **Baseline comparison** — Show performance vs. dummy model (mean prediction) to give context
- [ ] **Model comparison view** — Side-by-side view of multiple runs in `runs/`
- [ ] **Hyperparameter tuning** — Currently a placeholder; Optuna integration (keep UI simple — one "Tune" button)
- [ ] **Packaging follow-up** — Validate Windows/macOS bundles on clean machines and document Gatekeeper/SmartScreen expectations

---

## v0.7.0 — Workflow Expansion

> Features here must clear the design philosophy bar before implementation.

- [ ] **Time-series support** — Time-based split already exists in core; expose in GUI
- [ ] **Classification CLI `--with-proba`** — Output probability columns when model supports `predict_proba`
- [ ] **LLM interpretation (optional)** — Claude API integration for richer interpretation; offline rule-based fallback must remain the default
- [ ] **Frontend modernization** — Incremental TypeScript + Tailwind adoption (no Next.js)

---

## Completed

- [x] Remove duplicate matplotlib import `v0.4.0 · 2026-04-11`
- [x] Add 50 MB upload size limit `v0.4.0 · 2026-04-11`
- [x] Fix path traversal vulnerability (`/predict/download`) `v0.4.0 · 2026-04-11`
- [x] Remove duplicate top_k parsing block (was overwriting corr settings) `v0.4.0 · 2026-04-11`
- [x] Remove unreachable code after FileResponse return `v0.4.0 · 2026-04-11`
- [x] Remove duplicate `_unique_preserve()` definition `v0.4.0 · 2026-04-11`
- [x] Fix TOCTOU race condition in `_unique_run_name` `v0.4.0 · 2026-04-11`
- [x] Cap `LAST_TRAIN` cache at 20 entries `v0.4.0 · 2026-04-11`
- [x] SHAP dual-view (ASCENDS bar / default beeswarm) `v0.4.0 · 2026-04-11`
- [x] Classification GUI support `v0.4.0 · 2026-04-11`
