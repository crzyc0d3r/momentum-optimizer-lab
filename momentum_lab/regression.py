"""The same optimisers on a real (if tiny) model: badly-scaled linear and logistic regression.

Features whose scales differ by 5x give the loss a Hessian whose eigenvalues differ
by ~25x -- the 2-D quadratic bowl from ``surfaces.py``, only now in feature space.
Full-batch gradient descent crawls; momentum with the same learning rate does not.
Everything is NumPy; there is no framework to hide what the optimiser is doing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from .optimizers import GradientDescent, Momentum, Nesterov


@dataclass
class Problem:
    name: str
    X: np.ndarray
    y: np.ndarray
    loss: Callable[[np.ndarray], float]
    grad: Callable[[np.ndarray], np.ndarray]
    w_star: Optional[np.ndarray]  # reference minimiser (closed form / converged), if known
    hessian_eigs: np.ndarray  # eigenvalues of the loss Hessian at w_star

    @property
    def dim(self) -> int:
        return self.X.shape[1]


def make_linear_problem(n: int = 400, scales=(1.0, 5.0), noise: float = 0.3, seed: int = 0) -> Problem:
    """Least squares with un-normalised features (mean-squared-error loss)."""
    rng = np.random.default_rng(seed)
    scales = np.asarray(scales, dtype=float)
    X = rng.standard_normal((n, len(scales))) * scales
    w_true = rng.uniform(-2.0, 2.0, size=len(scales))
    y = X @ w_true + noise * rng.standard_normal(n)

    def loss(w):
        r = X @ w - y
        return float(0.5 * np.mean(r * r))

    def grad(w):
        return X.T @ (X @ w - y) / n

    H = X.T @ X / n
    w_star = np.linalg.solve(H, X.T @ y / n)
    return Problem("linear regression (MSE)", X, y, loss, grad, w_star, np.linalg.eigvalsh(H))


def make_logistic_problem(n: int = 400, scales=(1.0, 8.0), seed: int = 0, l2: float = 1e-2) -> Problem:
    """L2-regularised logistic regression on two overlapping Gaussian blobs."""
    rng = np.random.default_rng(seed)
    scales = np.asarray(scales, dtype=float)
    d = len(scales)
    y = rng.integers(0, 2, size=n).astype(float)
    centres = np.where(y[:, None] > 0.5, 0.8, -0.8) * np.ones((n, d))
    X = (centres + rng.standard_normal((n, d))) * scales

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def loss(w):
        z = X @ w
        # numerically stable log(1 + exp(z)) - y z
        ll = np.logaddexp(0.0, z) - y * z
        return float(np.mean(ll) + 0.5 * l2 * w @ w)

    def grad(w):
        p = sigmoid(X @ w)
        return X.T @ (p - y) / n + l2 * w

    # reference minimiser by Newton's method (a handful of steps suffices)
    w = np.zeros(d)
    for _ in range(50):
        p = sigmoid(X @ w)
        H = (X * (p * (1 - p))[:, None]).T @ X / n + l2 * np.eye(d)
        step = np.linalg.solve(H, grad(w))
        w = w - step
        if np.linalg.norm(step) < 1e-12:
            break
    p = sigmoid(X @ w)
    H = (X * (p * (1 - p))[:, None]).T @ X / n + l2 * np.eye(d)
    return Problem("logistic regression", X, y, loss, grad, w, np.linalg.eigvalsh(H))


def train(problem: Problem, optimizer, epochs: int, w0: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Full-batch training loop; returns per-epoch losses and distances to ``w_star``."""
    optimizer.reset()
    w = np.zeros(problem.dim) if w0 is None else np.asarray(w0, dtype=float).copy()
    losses = [problem.loss(w)]
    dists = [np.linalg.norm(w - problem.w_star) if problem.w_star is not None else np.nan]
    for _ in range(epochs):
        w = optimizer.step(w, problem.grad(w))
        losses.append(problem.loss(w))
        dists.append(np.linalg.norm(w - problem.w_star) if problem.w_star is not None else np.nan)
    return {"losses": np.asarray(losses), "distances": np.asarray(dists), "w": w}


def compare(problem: Problem, lr: float, beta: float, epochs: int,
            include_nesterov: bool = False) -> List[Dict]:
    """Train the same problem with GD and momentum (optionally Nesterov) at one learning rate."""
    opts = [GradientDescent(lr), Momentum(lr, beta)]
    if include_nesterov:
        opts.append(Nesterov(lr, beta))
    results = []
    for opt in opts:
        out = train(problem, opt, epochs)
        results.append({"name": opt.name, **out})
    return results


def default_lr(problem: Problem, fraction: float = 0.9) -> float:
    """A learning rate at ``fraction`` of gradient descent's stability limit 2 / lam_max."""
    return fraction * 2.0 / float(problem.hessian_eigs.max())
