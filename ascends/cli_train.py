"""Training command for the ASCENDS CLI."""

from pathlib import Path
from typing import Optional

import typer

from ascends.cli_app import app
from ascends.core.interpret import overall_verdict
from ascends.core.models import is_legacy_model


try:
    from ascends.core.train import train_model as _asc_train_model
except Exception:
    _asc_train_model = None

@app.command(help="Train a model and save run artifacts.")
def train(
    csv: Path = typer.Option(..., "--csv", help="Input CSV file"),
    target: str = typer.Option(..., "--target", help="Target column"),
    task: str = typer.Option(
        "r",
        "--task",
        help="Task type. Accepts aliases: r|reg|regression, c|clf|class|classification",
    ),
    model: str = typer.Option(
        "rf",
        "--model",
        help="rf|linear|ridge|hgb|gp|knn|nn (ridge and gp: regression only; "
        "nn: neural-network ensemble, Advanced). "
        "Legacy: lasso|elastic|svr|xgb",
    ),
    test_size: float = typer.Option(0.2, "--test-size", min=0.05, max=0.5, help="Test split fraction"),
    out: Path = typer.Option(..., "--out", help="Output run directory"),
    metrics_out: Optional[Path] = typer.Option(None, "--metrics-out", help="Write metrics CSV here"),
    parity_out: Optional[Path] = typer.Option(None, "--parity-out", help="Write parity plots here"),
    random_state: Optional[str] = typer.Option(
        "42",
        "--random-state",
        help="Random seed. Default 42 matches the GUI; 'auto' picks a time-based seed.",
    ),
):
    """
    Example:
      uv run ascends train --csv examples/BostonHousing.csv --target medv --task r --model rf --out runs/boston_rf_v2
    """
    if _asc_train_model is None:
        typer.secho("ascends.core.train not available.", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if is_legacy_model(task, model):
        typer.secho(
            f"Note: '{model}' is a legacy model kept for compatibility. "
            "Current lineup: rf, linear, ridge, hgb, gp, knn.",
            err=True,
            fg=typer.colors.YELLOW,
        )

    result = _asc_train_model(
        csv_path=str(csv),
        target=target,
        task=task,
        model=model,
        test_size=test_size,
        out_dir=str(out),
        metrics_out=str(metrics_out) if metrics_out else None,
        parity_out=str(parity_out) if parity_out else None,
        random_state=random_state,
    )

    if result is not None:
        typer.echo("Training complete.")

        # --- Minimal, file-free summary output (train & test) ---
        # Use values returned by core without touching metrics.csv
        try:
            tr = result.get("train_metrics", {})
            te = result.get("metrics", {}) or result.get("test_metrics", {})

            def _fmt(d):
                def fmt_val(v):
                    try:
                        f = float(v)
                        return f"{f:.4g}"
                    except Exception:
                        return v
                preferred = [
                    ("r2", "R2"),
                    ("rmse", "RMSE"),
                    ("mae", "MAE"),
                    ("accuracy", "Accuracy"),
                    ("precision", "Precision"),
                    ("recall", "Recall"),
                    ("f1", "F1"),
                    ("roc_auc", "ROC_AUC"),
                ]
                parts = []
                for key, label in preferred:
                    if key in d:
                        parts.append(f"{label}={fmt_val(d.get(key))}")
                if not parts:
                    for k, v in d.items():
                        parts.append(f"{k}={fmt_val(v)}")
                return " ".join(parts)

            if tr:
                print("Train:", _fmt(tr))
            if te:
                print("Test: ", _fmt(te))
            base = result.get("baseline_metrics") or {}
            if base:
                what = "most common class" if "accuracy" in base else "training mean"
                print(f"Baseline (always predict the {what}): {_fmt(base)}")
            cv = result.get("cv_scores") or {}
            folds = result.get("cv_n_splits") or 0
            if cv:
                if "r2_mean" in cv:
                    print(
                        f"CV ({folds}-fold, training rows): "
                        f"R2={cv['r2_mean']:.4g} +/- {cv['r2_std']:.2g}  "
                        f"MAE={cv['mae_mean']:.4g} +/- {cv['mae_std']:.2g}"
                    )
                else:
                    print(
                        f"CV ({folds}-fold, training rows): "
                        f"Accuracy={cv['accuracy_mean']:.4g} +/- {cv['accuracy_std']:.2g}  "
                        f"F1={cv['f1_mean']:.4g} +/- {cv['f1_std']:.2g}"
                    )
            elif result.get("cv_reason"):
                print(result["cv_reason"])
            verdict = overall_verdict(result.get("task") or task, te)
            if verdict:
                print(f"Verdict: {verdict['label']}. {verdict['note']}")
            print(f"Seed: {result.get('random_state')}")
        except Exception:
            # Keep CLI resilient; don't fail printing
            pass
