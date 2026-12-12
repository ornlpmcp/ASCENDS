"""Model registry: the curated learner lineup plus legacy models kept for compatibility.

The lineup is deliberately short. Every model in it teaches something different:

- linear: straight-line reference (logistic regression for classification)
- ridge:  linear model with regularization strength chosen by cross-validation
- rf:     random forest, the default first choice
- hgb:    gradient boosting, usually the most accurate on larger tables
- gp:     Gaussian process, small data with its own uncertainty (regression only)
- knn:    k-nearest neighbors, "similar experiments give similar results"

Legacy kinds (lasso, elasticnet, svr, xgb, ridge classification) are still
accepted by ``make_model`` so older scripts and saved runs keep working, but
they are no longer offered in the GUI or listed by ``list_supported_models``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    RidgeClassifier,
    RidgeCV,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from ascends.utils.validation import TASK_ALIASES, canonicalize_task

try:
    from xgboost import XGBClassifier, XGBRegressor  # type: ignore

    HAS_XGBOOST = True
except Exception:
    XGBRegressor = None  # type: ignore[assignment]
    XGBClassifier = None  # type: ignore[assignment]
    HAS_XGBOOST = False


SUPPORTED_TASKS = {"regression", "classification"}

KIND_ALIASES = {
    "linear": "linear",
    "logistic": "linear",
    "ridge": "ridge",
    "rf": "rf",
    "random_forest": "rf",
    "hgb": "hgb",
    "gb": "hgb",
    "gradient_boosting": "hgb",
    "hist_gradient_boosting": "hgb",
    "gp": "gp",
    "gaussian_process": "gp",
    "knn": "knn",
    "nn": "nn",
    "neural_network": "nn",
    "mlp": "nn",
    # legacy kinds
    "lasso": "lasso",
    "elastic": "elasticnet",
    "elasticnet": "elasticnet",
    "svr": "svr",
    "xgb": "xgb",
    "xgboost": "xgb",
}

RIDGE_ALPHAS = np.logspace(-3, 3, 13)


@dataclass(frozen=True)
class ModelInfo:
    """User-facing description of a lineup model."""

    key: str
    label: str
    tasks: tuple[str, ...]
    when_to_use: str
    classification_label: Optional[str] = None
    # Shown only when the user turns on Advanced mode.
    advanced: bool = False

    def label_for(self, task: str) -> str:
        if canonicalize_task(task) == "classification" and self.classification_label:
            return self.classification_label
        return self.label


MODEL_LINEUP: tuple[ModelInfo, ...] = (
    ModelInfo(
        key="rf",
        label="Random forest",
        tasks=("regression", "classification"),
        when_to_use="Good first choice. Captures non-linear effects and interactions with little tuning.",
    ),
    ModelInfo(
        key="linear",
        label="Linear regression",
        classification_label="Logistic regression",
        tasks=("regression", "classification"),
        when_to_use="Straight-line reference. If it already scores well, the relationship is simple and easy to explain.",
    ),
    ModelInfo(
        key="ridge",
        label="Ridge (auto-tuned)",
        tasks=("regression",),
        when_to_use="Linear model that shrinks coefficients. Helps with many correlated inputs and small data; strength is chosen by cross-validation.",
    ),
    ModelInfo(
        key="hgb",
        label="Gradient boosting",
        tasks=("regression", "classification"),
        when_to_use="Often the most accurate on larger tables. Can overfit small datasets, so compare its CV score with random forest.",
    ),
    ModelInfo(
        key="gp",
        label="Gaussian process",
        tasks=("regression",),
        when_to_use="Smooth model for small datasets that also estimates its own uncertainty. Slow above a few thousand rows.",
    ),
    ModelInfo(
        key="knn",
        label="k-nearest neighbors",
        tasks=("regression", "classification"),
        when_to_use="Predicts from the most similar experiments. No equation, just similarity: a useful contrast to the others.",
    ),
    ModelInfo(
        key="nn",
        label="Neural network ensemble",
        tasks=("regression", "classification"),
        when_to_use="Several small networks trained from different starts; their disagreement is the uncertainty. Needs more data and tuning than the others. Uses the Apple GPU when available.",
        advanced=True,
    ),
)

_LINEUP_BY_KEY = {info.key: info for info in MODEL_LINEUP}

LEGACY_KINDS = {
    "regression": {"lasso", "elasticnet", "svr", "xgb"},
    "classification": {"ridge", "xgb"},
}


def _normalize(task: str, kind: str):
    t = TASK_ALIASES.get((task or "").lower().strip())
    k = KIND_ALIASES.get((kind or "").lower().strip())
    return t, k


def model_info(kind: str) -> Optional[ModelInfo]:
    """Return lineup metadata for a model kind or alias, or None for legacy/unknown kinds."""
    k = KIND_ALIASES.get((kind or "").lower().strip())
    return _LINEUP_BY_KEY.get(k) if k else None


def is_legacy_model(task: str, kind: str) -> bool:
    t, k = _normalize(task, kind)
    return bool(t and k and k in LEGACY_KINDS.get(t, set()))


def is_model_available(task: str, kind: str) -> bool:
    """True when ``kind`` is in the curated lineup for ``task``."""
    t, k = _normalize(task, kind)
    info = _LINEUP_BY_KEY.get(k) if k else None
    return bool(t and info and t in info.tasks)


def list_supported_models(task: str, include_advanced: bool = False) -> list[str]:
    """Return the curated lineup keys for the given task, in display order.

    Advanced models are left out unless asked for, so comparisons and
    defaults stay quick.
    """
    task = canonicalize_task(task)
    return [
        info.key
        for info in MODEL_LINEUP
        if task in info.tasks and (include_advanced or not info.advanced)
    ]


def lineup_for_display() -> list[dict[str, object]]:
    """Lineup rows for templates: key, labels, applicable tasks, and guidance."""
    rows: list[dict[str, object]] = []
    for info in MODEL_LINEUP:
        rows.append(
            {
                "key": info.key,
                "label": info.label,
                "classification_label": info.classification_label or info.label,
                "tasks": ["r" if t == "regression" else "c" for t in info.tasks],
                "when_to_use": info.when_to_use,
                "advanced": info.advanced,
            }
        )
    return rows


def _gp_regressor(random_state: Optional[int]):
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e3)) + WhiteKernel(
        1e-2, (1e-6, 1e1)
    )
    return make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=random_state,
        ),
    )


def _xgb_kwargs(random_state: Optional[int]) -> dict:
    return dict(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=random_state,
        tree_method="hist",
        n_jobs=0,
        verbosity=0,
    )


def _require_xgboost():
    try:
        import xgboost  # noqa: F401
    except Exception as e:
        raise ImportError(
            "xgboost is required for --model xgb. Install with: "
            "`uv sync` (or `uv pip install xgboost`)."
        ) from e


def make_model(task: str, kind: str, random_state: Optional[int] = None):
    task, kind = _normalize(task, kind)
    if task not in SUPPORTED_TASKS:
        raise ValueError(
            f"Unsupported task: {task!r}. Supported: {sorted(SUPPORTED_TASKS)} "
            f"(aliases: {sorted(set(TASK_ALIASES) - SUPPORTED_TASKS)})"
        )
    if kind is None:
        raise ValueError(
            f"Unsupported model kind for task={task!r}. "
            f"Available: {', '.join(list_supported_models(task))}"
        )

    if task == "regression":
        if kind == "linear":
            return LinearRegression()
        if kind == "ridge":
            return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
        if kind == "rf":
            return RandomForestRegressor(
                n_estimators=300, random_state=random_state, n_jobs=-1
            )
        if kind == "hgb":
            return HistGradientBoostingRegressor(random_state=random_state)
        if kind == "gp":
            return _gp_regressor(random_state)
        if kind == "knn":
            return make_pipeline(StandardScaler(), KNeighborsRegressor())
        if kind == "nn":
            from ascends.core.nn_ensemble import NeuralEnsembleRegressor

            return NeuralEnsembleRegressor(random_state=random_state)
        # legacy
        if kind == "lasso":
            return make_pipeline(StandardScaler(), Lasso(alpha=0.001, max_iter=10000))
        if kind == "elasticnet":
            return make_pipeline(
                StandardScaler(),
                ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000),
            )
        if kind == "svr":
            # Scale the target too: a fixed epsilon/C only make sense on a unit scale.
            return TransformedTargetRegressor(
                regressor=make_pipeline(
                    StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.1)
                ),
                transformer=StandardScaler(),
            )
        if kind == "xgb":
            _require_xgboost()
            from xgboost import XGBRegressor

            return XGBRegressor(**_xgb_kwargs(random_state))
        raise ValueError(
            f"Unsupported regression model kind: {kind!r}. "
            f"Available: {', '.join(list_supported_models(task))}"
        )

    # classification
    if kind == "linear":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=random_state),
        )
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=300, random_state=random_state, n_jobs=-1
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(random_state=random_state)
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier())
    if kind == "nn":
        from ascends.core.nn_ensemble import NeuralEnsembleClassifier

        return NeuralEnsembleClassifier(random_state=random_state)
    # legacy
    if kind == "ridge":
        return RidgeClassifier(random_state=random_state)
    if kind == "xgb":
        _require_xgboost()
        from xgboost import XGBClassifier

        return XGBClassifier(**_xgb_kwargs(random_state))
    raise ValueError(
        f"Model {kind!r} is not available for classification. "
        f"Available: {', '.join(list_supported_models(task))}"
    )


def is_tree_model(est) -> bool:
    """
    Return True if estimator is a tree ensemble suitable for SHAP TreeExplainer
    (RF/HGB/XGB, reg+clf), else False.
    """
    tree_types = [
        RandomForestRegressor,
        RandomForestClassifier,
        HistGradientBoostingRegressor,
        HistGradientBoostingClassifier,
    ]
    if HAS_XGBOOST:
        tree_types.extend([XGBRegressor, XGBClassifier])  # type: ignore[arg-type]
    tree_types_t = tuple(tree_types)

    if isinstance(est, tree_types_t):
        return True
    if isinstance(est, Pipeline):
        return any(isinstance(step, tree_types_t) for step in est.named_steps.values())
    return False
