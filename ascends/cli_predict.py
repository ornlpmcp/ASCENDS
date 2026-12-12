"""Prediction command for the ASCENDS CLI."""

import json
from pathlib import Path
from typing import List

import click
import typer

from ascends.utils.csv_io import read_user_csv
from ascends.cli_app import app
from ascends.core.data import compare_prediction_columns, prediction_column_notices
from ascends.core.predict import batch_predict as core_predict


@app.command(help="Run batch predictions using a saved model.")
def predict(
    run_dir: Path = typer.Argument(
        ..., help="Run directory containing model.joblib & manifest.json"
    ),
    csv: Path = typer.Option(
        ..., "--csv", help="Feature CSV to score (headers case-insensitive)"
    ),
    out: Path = typer.Option(..., "--out", help="Directory to write predictions.csv"),
    with_proba: bool = typer.Option(
        False, "--with-proba", help="Classification: add a P(<class>) column per class and a confidence column."
    ),
    uncertainty: bool = typer.Option(
        False,
        "--uncertainty",
        help="Regression: add prediction spread (GP, random forest, NN ensemble), "
        "exploit/explore/balance ranks, and an outside_training_range column.",
    ),
    goal: str = typer.Option("max", "--goal", help="For ranking: max (higher is better) or min."),
):
    """
    Example:
      uv run ascends predict runs/boston_rf_v2 --csv examples/BostonHousing_test.csv --out runs/predict
    """
    model_path = run_dir / "model.joblib"
    manifest_path = run_dir / "manifest.json"
    if not model_path.exists():
        typer.secho(f"Missing model file: {model_path}", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)
    if not manifest_path.exists():
        typer.secho(f"Missing manifest: {manifest_path}", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Schema v2 records raw input columns separately from encoded model features.
    # Older manifests may only have encoded features, which cannot be validated
    # against the raw CSV before one-hot encoding.
    raw_inputs = manifest.get("inputs")
    feature_schema = (
        manifest.get("features")
        or raw_inputs
        or manifest.get("input_features")
        or manifest.get("X_features")
        or manifest.get("X_cols")
    )
    if not feature_schema:
        typer.secho(
            "Manifest does not include input feature columns "
            "('features' or 'inputs'). Retrain and save the model again.",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    df = read_user_csv(csv)
    # Exact-case match first; otherwise a unique case-insensitive match.
    comparison = compare_prediction_columns(
        list(df.columns), list(raw_inputs or []), manifest.get("target")
    )
    missing: List[str] = comparison["missing"]
    if not missing:
        for message in prediction_column_notices(comparison):
            typer.echo(f"Note: {message}")
    if missing:
        typer.secho(
            "Input CSV is missing required features (case-insensitive): "
            + ", ".join(missing),
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    Path(out).mkdir(parents=True, exist_ok=True)
    try:
        result = core_predict(
            model_path=model_path,
            data=df,
            out_dir=out,
            run_dir=run_dir,
            with_proba=with_proba,
            uncertainty=uncertainty,
            goal="min" if goal.lower() == "min" else "max",
        )
    except Exception as e:
        typer.secho(f"Prediction failed: {e}", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)

    pred_col = result.get("pred_col", "prediction")
    click.echo(f"Predictions saved to {out}/predictions.csv ({pred_col})")
    if result.get("n_outside"):
        typer.secho(
            f"Warning: {result['n_outside']} row(s) have an input outside the training range; "
            "the model is guessing there.",
            fg=typer.colors.YELLOW,
        )
    if with_proba and result.get("task") == "c" and not result.get("has_proba"):
        click.echo("Note: this classifier does not report probabilities.")
    if uncertainty and result.get("task") == "r":
        method = result.get("spread_method")
        click.echo(
            f"Uncertainty: {method}." if method
            else "Note: this model cannot report uncertainty; only the exploit rank was added."
        )
