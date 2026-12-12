"""Plotting helpers used by the ASCENDS FastAPI GUI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def plot_metric_bars(
    scores: pd.DataFrame,
    metric: str,
    target: str,
    n_used: int,
    out_png: Path,
    top_k: Optional[int] = None,
) -> None:
    """Save a bar plot for a single correlation metric."""
    dfp = scores.copy()
    if metric in {"pearson", "spearman"}:
        dfp = dfp.sort_values(by="score", key=lambda s: np.abs(s), ascending=False)
    else:
        dfp = dfp.sort_values(by="score", ascending=False)
    if top_k and top_k > 0:
        dfp = dfp.head(top_k)

    fig_w = 8.0
    fig_h = fig_w / 1.618
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)

    x = np.arange(len(dfp))
    ax.bar(x, dfp["score"])
    ax.set_xticks(x)
    ax.set_xticklabels(list(dfp["feature"]), rotation=55, ha="right")

    ax.set_xlabel("Feature")
    ax.set_ylabel("Score")
    ax.set_title(f"{metric.title()} vs. {target}  (N={n_used})")

    ax.grid(axis="y", linestyle=":", alpha=0.4)
    if metric in {"pearson", "spearman"}:
        ax.axhline(0.0, linewidth=0.8, alpha=0.6, color="black")

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def train_img_dir(static_dir: Path, ws_id: str) -> Path:
    """Return the static image directory for train-tab artifacts."""
    directory = static_dir / "workspace" / ws_id / "train"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_parity_plot(
    static_dir: Path,
    ws_id: str,
    y_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    metrics_train: dict[str, float],
    metrics_test: dict[str, float],
) -> str:
    """Save a parity plot PNG and return its static URL."""
    img_dir = train_img_dir(static_dir, ws_id)
    out_png = img_dir / "parity.png"

    phi = (1 + 5**0.5) / 2
    width = 8.0
    height = width / phi

    all_actual = np.concatenate([y_train, y_test])
    all_pred = np.concatenate([y_pred_train, y_pred_test])
    vmin = float(np.nanmin([all_actual.min(), all_pred.min()]))
    vmax = float(np.nanmax([all_actual.max(), all_pred.max()]))
    pad = 0.02 * (vmax - vmin) if vmax > vmin else 1.0
    lo, hi = vmin - pad, vmax + pad

    fig, ax = plt.subplots(figsize=(width, height), dpi=300)
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0, alpha=0.8)
    ax.scatter(y_train, y_pred_train, s=14, alpha=0.7, label="Train")
    ax.scatter(y_test, y_pred_test, s=18, alpha=0.8, marker="x", label="Test")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.legend(loc="upper left", frameon=True)

    box_text = (
        f"Train - R$^2$={metrics_train['R2']:.3f}, MAE={metrics_train['MAE']:.3f}, RMSE={metrics_train['RMSE']:.3f}\n"
        f"Test  - R$^2$={metrics_test['R2']:.3f}, MAE={metrics_test['MAE']:.3f}, RMSE={metrics_test['RMSE']:.3f}"
    )
    ax.text(
        0.98,
        0.02,
        box_text,
        transform=ax.transAxes,
        fontsize=16,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, linewidth=0.5),
        zorder=5,
    )

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return f"/static/workspace/{ws_id}/train/parity.png?ts={int(time.time())}"


def save_confusion_plot(
    static_dir: Path,
    ws_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[Any],
) -> str:
    """Save a confusion matrix PNG and return its static URL."""
    img_dir = train_img_dir(static_dir, ws_id)
    out_png = img_dir / "confusion.png"

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=labels,
        display_labels=labels,
        cmap="Blues",
        colorbar=True,
        xticks_rotation=30,
        ax=ax,
    )
    disp.ax_.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return f"/static/workspace/{ws_id}/train/confusion.png?ts={int(time.time())}"


def save_residual_plot(
    static_dir: Path,
    ws_id: str,
    y_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
) -> str:
    """Save residual (actual - predicted) vs. predicted and return its static URL."""
    out_png = train_img_dir(static_dir, ws_id) / "residuals.png"
    res_train = np.asarray(y_train, dtype=float) - np.asarray(y_pred_train, dtype=float)
    res_test = np.asarray(y_test, dtype=float) - np.asarray(y_pred_test, dtype=float)

    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=200)
    ax.axhline(0, linestyle="--", linewidth=1.0, color="#6b7280")
    ax.scatter(y_pred_train, res_train, s=12, alpha=0.45, label="Train")
    ax.scatter(y_pred_test, res_test, s=18, alpha=0.85, marker="x", label="Test")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual − predicted")
    ax.set_title("Residuals: no pattern is good; a curve or funnel means something is missed")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return f"/static/workspace/{ws_id}/train/residuals.png?ts={int(time.time())}"


def save_learning_curve_plot(static_dir: Path, ws_id: str, curve: dict[str, Any]) -> str:
    """Save a learning curve PNG (score vs. training rows) and return its static URL."""
    out_png = train_img_dir(static_dir, ws_id) / "learning_curve.png"
    sizes = np.asarray(curve["sizes"])
    val = np.asarray(curve["val_mean"])
    std = np.asarray(curve["val_std"])

    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=200)
    ax.plot(sizes, curve["train_mean"], marker="o", label="Train rows")
    ax.plot(sizes, val, marker="o", label="Validation (cross-validated)")
    ax.fill_between(sizes, val - std, val + std, alpha=0.18)
    ax.set_xlabel("Number of training rows")
    ax.set_ylabel(curve["metric"])
    ax.set_title("Would more experiments help?")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return f"/static/workspace/{ws_id}/train/learning_curve.png?ts={int(time.time())}"


def feature_target_png(df: pd.DataFrame, feature: str, target: str, task: str = "r") -> bytes:
    """Scatter (regression) or per-class strip plot (classification) of one input vs. the target."""
    import io

    data = df[[feature, target]].copy()
    data[feature] = pd.to_numeric(data[feature], errors="coerce")
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    if task == "c" or not pd.api.types.is_numeric_dtype(data[target]):
        data = data.dropna()
        classes = sorted(data[target].astype(str).unique())
        rng = np.random.default_rng(0)
        for i, cls in enumerate(classes):
            vals = data.loc[data[target].astype(str) == cls, feature].to_numpy()
            ax.scatter(vals, i + rng.uniform(-0.15, 0.15, len(vals)), s=14, alpha=0.6)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes)
        ax.set_ylabel(target)
    else:
        data[target] = pd.to_numeric(data[target], errors="coerce")
        data = data.dropna()
        ax.scatter(data[feature], data[target], s=14, alpha=0.6)
        ax.set_ylabel(target)
    ax.set_xlabel(feature)
    ax.set_title(f"{feature} vs. {target}  ({len(data)} rows)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def save_comparison_plot(static_dir: Path, ws_id: str, result: dict[str, Any]) -> str:
    """Bar chart of each model's test score, CV error bars, and the baseline."""
    out_png = train_img_dir(static_dir, ws_id) / "model_comparison.png"
    primary = result["primary"]
    rows = [r for r in result["rows"] if "error" not in r][::-1]
    labels = [r["label"] for r in rows]
    values = [r[primary] for r in rows]
    errs = [r.get("cv_std", 0.0) for r in rows]
    name = "R²" if primary == "r2" else "F1"

    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(rows) + 1.6), dpi=200)
    ax.barh(labels, values, xerr=errs, color="#0f766e", alpha=0.85, capsize=3)
    base = result["baseline"].get(primary)
    if base is not None:
        ax.axvline(base, linestyle="--", color="#b45309", linewidth=1.2, label=f"Baseline ({base:.2f})")
        ax.legend(loc="lower right", frameon=True)
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
    ax.set_xlabel(f"Test {name} (bars: ± CV std on training rows)")
    ax.set_title("Same rows, same split: which model fits best?")
    ax.set_xlim(min(0.0, min(values + [base or 0.0])) - 0.05, 1.05)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return f"/static/workspace/{ws_id}/train/model_comparison.png?ts={int(time.time())}"


# ---------------------------------------------------------------------------
# Data for interactive (Plotly) charts. PNGs above stay for reports/export.
# ---------------------------------------------------------------------------

MAX_CHART_POINTS = 4000


def _thin(n: int) -> np.ndarray:
    """Evenly spaced positions so very large datasets stay responsive."""
    if n <= MAX_CHART_POINTS:
        return np.arange(n)
    return np.linspace(0, n - 1, MAX_CHART_POINTS).astype(int)


def _points(actual: Any, predicted: Any, rows: Any) -> dict[str, list]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    rows = np.asarray(rows)
    keep = _thin(len(actual))
    return {
        "actual": [float(v) for v in actual[keep]],
        "pred": [float(v) for v in predicted[keep]],
        "row": [int(r) + 1 if np.issubdtype(type(r), np.integer) else str(r) for r in rows[keep]],
    }


def parity_chart_data(
    y_train: Any,
    y_pred_train: Any,
    y_test: Any,
    y_pred_test: Any,
    target: str,
) -> dict[str, Any]:
    """Actual vs. predicted points (with data-row numbers) for parity and residual charts."""
    def _rows(y: Any) -> Any:
        return y.index.to_numpy() if hasattr(y, "index") else np.arange(len(y))

    return {
        "target": str(target),
        "train": _points(y_train, y_pred_train, _rows(y_train)),
        "test": _points(y_test, y_pred_test, _rows(y_test)),
    }


def feature_target_data(df: pd.DataFrame, feature: str, target: str, task: str = "r") -> dict[str, Any]:
    """Points for the Explore scatter (numeric target) or strip plot (classes)."""
    data = df[[feature, target]].copy()
    data[feature] = pd.to_numeric(data[feature], errors="coerce")
    categorical = task == "c" or not pd.api.types.is_numeric_dtype(data[target])
    if not categorical:
        data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna()
    keep = _thin(len(data))
    data = data.iloc[keep]
    return {
        "feature": str(feature),
        "target": str(target),
        "categorical": bool(categorical),
        "x": [float(v) for v in data[feature]],
        "y": [str(v) for v in data[target]] if categorical else [float(v) for v in data[target]],
        "row": [int(i) + 1 for i in data.index],
    }
