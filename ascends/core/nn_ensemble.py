"""Purpose: portable neural-network ensemble for Advanced mode (P3-07).
Created: pre-existing; original date unknown. Validation update: 2026-12-21.
Authoring agent/model: Codex; exact runtime identifier unavailable.
Rationale: reject invalid fit/predict data before training or label selection.
Inputs: finite feature arrays, single-output targets, and estimator parameters.
Outputs: fitted NumPy weights, predictions, uncertainty, and class probabilities.

Several small fully connected networks are trained from different random
starts. Their average is the prediction; their disagreement is the
uncertainty that Plan next uses to rank candidates.

Engines:
- "mlx": Apple MLX on the GPU (Apple Silicon, macOS 14+, ``mlx`` installed).
- "cpu": scikit-learn MLP everywhere else.
"auto" picks MLX only when the job is big enough for the GPU to win:
measured on an M-series Mac (2026-12-12), scikit-learn's CPU MLP was faster
for every dataset under ~10,000 rows or networks narrower than 128, because
each small batch costs a GPU round trip. See ``GPU_WORK_THRESHOLD``.

Whatever engine trains the networks, the weights are stored as NumPy arrays
and prediction runs in NumPy, so a model trained on a Mac GPU predicts on any
machine without MLX.
"""

from __future__ import annotations

import platform
from functools import partial
import time
import warnings
from typing import Any, Callable, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

ENGINE_LABELS = {
    "mlx": "Apple MLX on the GPU",
    "cpu": "scikit-learn MLP on the CPU",
}

# Called as progress(member, n_members, epoch, epochs, train_loss, val_loss).
ProgressFn = Callable[[int, int, int, int, float, float], None]


def mlx_available() -> bool:
    """True on Apple Silicon macOS 14+ with the mlx package importable."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        major = int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return False
    if major < 14:
        return False
    try:
        import mlx.core  # noqa: F401
    except Exception:
        return False
    return True


# rows × width² above which the GPU beat the CPU in our measurements
# (10,000 rows × width 256 and 50,000 × 128 won; 20,000 × 64 tied).
GPU_WORK_THRESHOLD = 2e8


def resolve_engine(
    engine: str, n_rows: Optional[int] = None, width: Optional[int] = None
) -> str:
    """The engine that will run: "mlx" or "cpu"."""
    return engine_choice(engine, n_rows, width)[0]


def engine_choice(
    engine: str, n_rows: Optional[int] = None, width: Optional[int] = None
) -> tuple[str, str]:
    """(engine, one-line reason) for the GUI."""
    if engine == "mlx":
        if not mlx_available():
            raise RuntimeError(
                "The MLX engine needs an Apple Silicon Mac with macOS 14+ and the mlx package. "
                "Use engine='auto' or 'cpu'."
            )
        return "mlx", "gPU chosen in the settings"
    if engine == "cpu":
        return "cpu", "cPU chosen in the settings"
    if not mlx_available():
        return "cpu", "no Apple GPU engine on this machine"
    if n_rows is None or width is None:
        return "mlx", "apple GPU available"
    if n_rows * width * width >= GPU_WORK_THRESHOLD:
        return "mlx", "large enough for the GPU to be faster"
    return "cpu", "small job: the CPU is faster than the GPU here"


def auto_batch_size(n_rows: int) -> int:
    """32 for small tables, growing to 256 so large ones take fewer, fuller steps."""
    return int(max(32, min(256, n_rows // 50)))


# ---------------------------------------------------------------- NumPy forward


def _forward(layers: list[tuple[np.ndarray, np.ndarray]], X: np.ndarray) -> np.ndarray:
    h = X
    for i, (W, b) in enumerate(layers):
        h = h @ W + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- CPU engine


def _train_cpu(
    X: np.ndarray,
    Y: np.ndarray,
    X_val: Optional[np.ndarray],
    Y_val: Optional[np.ndarray],
    *,
    classify: bool,
    hidden: tuple[int, ...],
    lr: float,
    epochs: int,
    batch_size: int,
    alpha: float,
    seed: int,
    n_classes: int,
    on_epoch: Callable[[int, float, float], None],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[float], list[float]]:
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    cls = MLPClassifier if classify else MLPRegressor
    net = cls(
        hidden_layer_sizes=hidden,
        learning_rate_init=lr,
        batch_size=min(batch_size, len(X)),
        alpha=alpha,
        random_state=seed,
        solver="adam",
        max_iter=1,
        shuffle=True,
    )
    classes = np.arange(n_classes) if classify else None
    train_curve: list[float] = []
    val_curve: list[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(epochs):
            if classify:
                net.partial_fit(X, Y, classes=classes)
            else:
                net.partial_fit(X, Y.ravel())
            layers = list(zip(net.coefs_, net.intercepts_))
            tr = _loss(layers, X, Y, classify)
            va = _loss(layers, X_val, Y_val, classify) if X_val is not None else float("nan")
            train_curve.append(tr)
            val_curve.append(va)
            on_epoch(epoch, tr, va)
    layers = [(W.copy(), b.copy()) for W, b in zip(net.coefs_, net.intercepts_)]
    if classify and len(classes) == 2:
        # sklearn uses one logistic output for two classes; store two logits.
        W, b = layers[-1]
        layers[-1] = (np.hstack([np.zeros_like(W), W]), np.concatenate([[0.0], b]))
    return layers, train_curve, val_curve


def _loss(layers, X, Y, classify: bool) -> float:
    out = _forward(layers, X)
    if classify:
        if out.shape[1] == 1:  # sklearn binary head
            out = np.hstack([np.zeros_like(out), out])
        p = _softmax(out)
        return float(-np.mean(np.log(p[np.arange(len(Y)), Y] + 1e-12)))
    return float(np.mean((out.ravel() - Y.ravel()) ** 2))


# ---------------------------------------------------------------- MLX engine


def _train_mlx(
    X: np.ndarray,
    Y: np.ndarray,
    X_val: Optional[np.ndarray],
    Y_val: Optional[np.ndarray],
    *,
    classify: bool,
    hidden: tuple[int, ...],
    lr: float,
    epochs: int,
    batch_size: int,
    alpha: float,
    seed: int,
    n_classes: int,
    on_epoch: Callable[[int, float, float], None],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[float], list[float]]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    mx.random.seed(seed)
    n_out = n_classes if classify else 1
    sizes = [X.shape[1], *hidden, n_out]

    class MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]

        def __call__(self, x):
            for layer in self.layers[:-1]:
                x = nn.relu(layer(x))
            return self.layers[-1](x)

    model = MLP()
    mx.eval(model.parameters())
    # AdamW's decoupled weight decay plays the role of sklearn's L2 alpha.
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=alpha)

    def loss_fn(m, xb, yb):
        out = m(xb)
        if classify:
            return nn.losses.cross_entropy(out, yb, reduction="mean")
        return nn.losses.mse_loss(out.squeeze(-1), yb, reduction="mean")

    grad_fn = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    # Compiled step: one fused GPU program per batch instead of many small kernels.
    @partial(mx.compile, inputs=state, outputs=state)
    def step(xb, yb):
        loss, grads = grad_fn(model, xb, yb)
        optimizer.update(model, grads)
        return loss

    @partial(mx.compile, inputs=state)
    def evaluate(xb, yb):
        return loss_fn(model, xb, yb)

    Xm = mx.array(X.astype(np.float32))
    Ym = mx.array(Y.astype(np.int32) if classify else Y.astype(np.float32).ravel())
    if X_val is not None:
        Xv = mx.array(X_val.astype(np.float32))
        Yv = mx.array(Y_val.astype(np.int32) if classify else Y_val.astype(np.float32).ravel())
    rng = np.random.default_rng(seed)
    bs = min(batch_size, len(X))
    starts = range(0, len(X) - bs + 1, bs)  # equal-sized batches keep the compiled shapes fixed
    train_curve: list[float] = []
    val_curve: list[float] = []
    for epoch in range(epochs):
        order = mx.array(rng.permutation(len(X)))
        for start in starts:
            idx = order[start : start + bs]
            step(Xm[idx], Ym[idx])
        # One sync per epoch: the batches above are queued lazily.
        tr_arr = evaluate(Xm, Ym)
        va_arr = evaluate(Xv, Yv) if X_val is not None else None
        mx.eval(state, tr_arr, *([] if va_arr is None else [va_arr]))
        tr = float(tr_arr.item())
        va = float(va_arr.item()) if va_arr is not None else float("nan")
        train_curve.append(tr)
        val_curve.append(va)
        on_epoch(epoch, tr, va)
    layers = [
        (np.array(layer.weight).T.astype(np.float64), np.array(layer.bias).astype(np.float64))
        for layer in model.layers
    ]
    return layers, train_curve, val_curve


# ---------------------------------------------------------------- estimators


class _NeuralEnsembleBase(BaseEstimator):
    _classify = False

    def __init__(
        self,
        n_members: int = 10,
        hidden_layers: int = 2,
        width: int = 64,
        learning_rate: float = 1e-3,
        epochs: int = 200,
        batch_size: Optional[int] = None,
        alpha: float = 1e-4,
        validation_fraction: float = 0.15,
        engine: str = "auto",
        random_state: Optional[int] = None,
        progress: Optional[ProgressFn] = None,
    ) -> None:
        self.n_members = n_members
        self.hidden_layers = hidden_layers
        self.width = width
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.alpha = alpha
        self.validation_fraction = validation_fraction
        self.engine = engine
        self.random_state = random_state
        self.progress = progress

    def _fit_members(self, X: np.ndarray, Y: np.ndarray) -> None:
        engine, reason = engine_choice(self.engine, len(X), int(self.width))
        train = _train_mlx if engine == "mlx" else _train_cpu
        batch_size = int(self.batch_size) if self.batch_size else auto_batch_size(len(X))
        hidden = tuple([int(self.width)] * int(self.hidden_layers))
        base_seed = 0 if self.random_state is None else int(self.random_state)

        # One shared validation split, so the loss curve compares like with like.
        rng = np.random.default_rng(base_seed)
        n_val = int(round(len(X) * self.validation_fraction)) if len(X) >= 20 else 0
        order = rng.permutation(len(X))
        val_idx, fit_idx = order[:n_val], order[n_val:]
        X_fit, Y_fit = X[fit_idx], Y[fit_idx]
        X_val = X[val_idx] if n_val else None
        Y_val = Y[val_idx] if n_val else None

        members, train_curves, val_curves = [], [], []
        started = time.perf_counter()
        for m in range(int(self.n_members)):

            def on_epoch(epoch: int, tr: float, va: float, m: int = m) -> None:
                if self.progress is not None:
                    self.progress(m, int(self.n_members), epoch, int(self.epochs), tr, va)

            layers, tc, vc = train(
                X_fit, Y_fit, X_val, Y_val,
                classify=self._classify,
                hidden=hidden,
                lr=float(self.learning_rate),
                epochs=int(self.epochs),
                batch_size=batch_size,
                alpha=float(self.alpha),
                seed=base_seed + 1000 * m,
                n_classes=int(Y.max()) + 1 if self._classify else 1,
                on_epoch=on_epoch,
            )
            members.append(layers)
            train_curves.append(tc)
            val_curves.append(vc)

        self.members_ = members
        self.engine_ = engine
        self.engine_label_ = ENGINE_LABELS[engine]
        self.engine_reason_ = reason
        self.train_seconds_ = time.perf_counter() - started
        self.loss_curve_ = np.mean(train_curves, axis=0).tolist()
        self.val_loss_curve_ = np.mean(val_curves, axis=0).tolist() if n_val else []
        self.n_features_in_ = X.shape[1]

    def _member_outputs(self, X) -> np.ndarray:
        check_is_fitted(self, "members_")
        X = check_array(X, dtype=float)
        Xs = self.x_scaler_.transform(X)
        outputs = np.stack([_forward(layers, Xs) for layers in self.members_])
        if not np.isfinite(outputs).all():
            raise ValueError("Neural ensemble outputs must be finite.")
        return outputs

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = True
        return tags


class NeuralEnsembleRegressor(RegressorMixin, _NeuralEnsembleBase):
    """Mean of several small networks; ``predict_std`` is their spread."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        y = y.reshape(-1, 1)
        self.x_scaler_ = StandardScaler().fit(X)
        self.y_scaler_ = StandardScaler().fit(y)
        self._fit_members(self.x_scaler_.transform(X), self.y_scaler_.transform(y))
        return self

    def _members_in_units(self, X) -> np.ndarray:
        out = self._member_outputs(X)[:, :, 0]
        return out * self.y_scaler_.scale_[0] + self.y_scaler_.mean_[0]

    def predict(self, X) -> np.ndarray:
        return self._members_in_units(X).mean(axis=0)

    def predict_std(self, X) -> np.ndarray:
        return self._members_in_units(X).std(axis=0)


class NeuralEnsembleClassifier(ClassifierMixin, _NeuralEnsembleBase):
    """Averaged class probabilities of several small networks."""

    _classify = True

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        # sklearn's object-array finite check catches NaN but not infinity.
        if y.dtype.kind == "O" and any(
            isinstance(label, (float, complex, np.number)) and not np.isfinite(label)
            for label in y
        ):
            raise ValueError("Classification targets must be finite.")
        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        codes = self.label_encoder_.transform(y)
        self.x_scaler_ = StandardScaler().fit(X)
        self._fit_members(self.x_scaler_.transform(X), codes)
        return self

    def predict_proba(self, X) -> np.ndarray:
        logits = self._member_outputs(X)
        probs = np.stack([_softmax(z) for z in logits])
        if not np.isfinite(probs).all():
            raise ValueError("Neural ensemble probabilities must be finite.")
        return probs.mean(axis=0)

    def predict(self, X) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


def describe(est: Any) -> Optional[dict[str, Any]]:
    """Engine, timing, and loss curves for the GUI, or None for other models."""
    final = est.steps[-1][1] if hasattr(est, "steps") else est
    if not isinstance(final, _NeuralEnsembleBase) or not hasattr(final, "members_"):
        return None
    return {
        "engine": final.engine_label_,
        "engine_reason": getattr(final, "engine_reason_", ""),
        "seconds": round(final.train_seconds_, 1),
        "members": len(final.members_),
        "epochs": len(final.loss_curve_),
        "train": [float(v) for v in final.loss_curve_],
        "val": [float(v) for v in final.val_loss_curve_],
    }
