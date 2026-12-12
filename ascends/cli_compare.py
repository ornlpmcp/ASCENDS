"""`ascends compare`: every lineup model on the same split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import typer
from sklearn.model_selection import train_test_split

from ascends.utils.csv_io import read_user_csv
from ascends.cli_app import app
from ascends.core.compare import compare_models, comparison_advice
from ascends.core.data import align_to_features
from ascends.core.evaluation import resolve_seed
from ascends.utils.validation import canonicalize_task


@app.command("compare")
def compare(
    csv: Path = typer.Option(..., "--csv", help="Input CSV file"),
    target: str = typer.Option(..., "--target", help="Target column"),
    task: str = typer.Option("r", "--task", help="r|regression or c|classification"),
    test_size: float = typer.Option(0.2, "--test-size", min=0.05, max=0.5, help="Test split fraction"),
    random_state: str = typer.Option("42", "--random-state", help="Seed (default 42, same as train)"),
    models: str = typer.Option("", "--models", help="Comma-separated subset, e.g. rf,ridge,gp"),
):
    """
    Train every model in the lineup on the same split and print one table.

    Example:
      uv run ascends compare --csv examples/BostonHousing.csv --target medv --task r
    """
    try:
        task_name = canonicalize_task(task)
    except ValueError as e:
        typer.secho(str(e), err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)
    seed = resolve_seed(random_state)
    df = read_user_csv(csv)
    if target not in df.columns:
        typer.secho(f"Target '{target}' not in columns.", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)
    df = df.dropna(subset=[target])

    stratify = None
    if task_name == "classification":
        counts = df[target].value_counts()
        if len(counts) > 1 and int(counts.min()) >= 2 and int(np.ceil(len(df) * test_size)) >= len(counts):
            stratify = df[target]
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, stratify=stratify)

    X_train = pd.get_dummies(train_df.drop(columns=[target]), drop_first=False)
    X_test = align_to_features(test_df.drop(columns=[target]), list(X_train.columns))
    keep_train = X_train.notna().all(axis=1)
    keep_test = X_test.notna().all(axis=1)
    X_train, y_train = X_train[keep_train], train_df[target][keep_train]
    X_test, y_test = X_test[keep_test], test_df[target][keep_test]

    chosen = [m.strip() for m in models.split(",") if m.strip()] or None
    result = compare_models(X_train, y_train, X_test, y_test, task_name, chosen, seed)
    primary = result["primary"]
    name = "R2" if primary == "r2" else "F1"
    second = "mae" if primary == "r2" else "accuracy"

    typer.echo(f"{'Model':<24}{'Test ' + name:>10}{second.upper():>10}{'CV ' + name:>18}{'Time':>8}  Verdict")
    for r in result["rows"]:
        if "error" in r:
            typer.echo(f"{r['label']:<24}  could not train: {r['error']}")
            continue
        cv = f"{r['cv_mean']:.3f} +/- {r['cv_std']:.3f}" if "cv_mean" in r else "-"
        verdict = r["verdict"]["label"] if r.get("verdict") else ""
        typer.echo(
            f"{r['label']:<24}{r[primary]:>10.3f}{r[second]:>10.3g}{cv:>18}{r['seconds']:>7.1f}s  {verdict}"
        )
    base = result["baseline"]
    typer.echo(f"{'Baseline':<24}{base[primary]:>10.3f}{base[second]:>10.3g}")
    typer.echo(comparison_advice(result))
    typer.echo(f"Seed: {seed}  Train rows: {len(X_train)}  Test rows: {len(X_test)}")
