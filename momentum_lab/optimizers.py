"""Plain gradient descent, heavy-ball momentum and Nesterov momentum, from scratch.

All three optimisers share one interface::

    opt = Momentum(lr=0.072, beta=0.5)
    w = opt.step(w, grad)        # returns the new parameter vector

and are driven by :func:`run`, which records the whole trajectory.

Update rules (``g_k`` is the gradient at ``w_k``):

* **Gradient descent**        ``w_{k+1} = w_k - lr * g_k``
* **Momentum** (heavy ball)   ``v_{k+1} = beta * v_k + g_k``
                               ``w_{k+1} = w_k - lr * v_{k+1}``
* **Nesterov**                 ``v_{k+1} = beta * v_k + g_k``
                               ``w_{k+1} = w_k - lr * (g_k + beta * v_{k+1})``

``v`` is an exponentially-weighted running sum of past gradients: each old gradient
is shrunk by ``beta`` every step, so directions that keep pointing the same way
(the valley floor) pile up while directions that flip sign every step (the valley
walls) cancel out. This is exactly the formulation used by ``torch.optim.SGD``
(``momentum=beta``, ``dampening=0``, ``nesterov=True/False``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


class GradientDescent:
    """Vanilla gradient descent -- every update depends only on the current gradient."""

    def __init__(self, lr: float):
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = float(lr)
        self.name = "gradient descent"

    def reset(self) -> None:  # no state
        pass

    def step(self, w: np.ndarray, grad: np.ndarray) -> np.ndarray:
        return w - self.lr * grad


class Momentum:
    """Heavy-ball momentum: keep a running (exponentially weighted) sum of gradients."""

    def __init__(self, lr: float, beta: float):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must satisfy 0 <= beta < 1")
        self.lr = float(lr)
        self.beta = float(beta)
        self.v: Optional[np.ndarray] = None
        self.name = f"momentum (beta={self.beta:g})"

    def reset(self) -> None:
        self.v = None

    def step(self, w: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(grad, dtype=float)
        self.v = self.beta * self.v + grad
        return w - self.lr * self.v


class Nesterov:
    """Nesterov accelerated gradient in the 'PyTorch' form (gradient evaluated at w_k)."""

    def __init__(self, lr: float, beta: float):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must satisfy 0 <= beta < 1")
        self.lr = float(lr)
        self.beta = float(beta)
        self.v: Optional[np.ndarray] = None
        self.name = f"nesterov (beta={self.beta:g})"

    def reset(self) -> None:
        self.v = None

    def step(self, w: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if self.v is None:
            self.v = np.zeros_like(grad, dtype=float)
        self.v = self.beta * self.v + grad
        return w - self.lr * (grad + self.beta * self.v)


@dataclass
class Trajectory:
    """Everything recorded while running an optimiser on a surface."""

    name: str
    positions: np.ndarray  # shape (steps + 1, dim); row 0 is the start point
    losses: np.ndarray  # shape (steps + 1,)
    distances: np.ndarray  # distance to the known optimum, shape (steps + 1,)
    diverged: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def steps(self) -> int:
        return len(self.positions) - 1

    @property
    def final(self) -> np.ndarray:
        return self.positions[-1]


def run(surface, optimizer, w0, steps: int, name: Optional[str] = None,
        blowup: float = 1e12) -> Trajectory:
    """Run ``optimizer`` on ``surface`` from ``w0`` for ``steps`` updates.

    Stops early (and flags ``diverged``) if the iterate leaves a ball of radius
    ``blowup`` -- unstable step sizes otherwise overflow to inf/nan.
    """
    optimizer.reset()
    w = np.asarray(w0, dtype=float).copy()
    positions = [w.copy()]
    losses = [surface.value(w)]
    diverged = False
    for _ in range(steps):
        w = optimizer.step(w, surface.grad(w))
        positions.append(w.copy())
        losses.append(surface.value(w))
        if not np.all(np.isfinite(w)) or np.linalg.norm(w) > blowup:
            diverged = True
            break
    positions = np.asarray(positions)
    distances = np.linalg.norm(positions - surface.optimum, axis=1)
    return Trajectory(
        name=name or optimizer.name,
        positions=positions,
        losses=np.asarray(losses),
        distances=distances,
        diverged=diverged,
        meta={"lr": getattr(optimizer, "lr", None), "beta": getattr(optimizer, "beta", None)},
    )


def steps_to_reach(traj: Trajectory, tol: float) -> Optional[int]:
    """First step index at which the iterate is within ``tol`` of the optimum, or None."""
    hits = np.flatnonzero(traj.distances <= tol)
    return int(hits[0]) if hits.size else None
