"""Closed-form convergence analysis of gradient descent and momentum on a quadratic.

On ``f(w) = 1/2 w^T A w`` the dynamics decouple along the eigenvectors of ``A``.
Along an eigen-direction with curvature ``lam``:

* Gradient descent multiplies the error by ``1 - lr * lam`` every step, so the
  overall rate is ``max_i |1 - lr * lam_i|`` and the optimal step size balances the
  flattest and steepest directions: ``lr* = 2 / (lam_min + lam_max)`` giving
  ``rate = (kappa - 1) / (kappa + 1)`` where ``kappa = lam_max / lam_min``.

* Momentum keeps a velocity, so the per-direction state is 2-dimensional and
  evolves by the matrix::

        R = [[beta,       lam      ],
             [-lr*beta,   1 - lr*lam]]

  The error shrinks like ``max(|sigma_1|, |sigma_2|)`` where ``sigma`` are the
  eigenvalues of ``R``. When they are complex the rate is exactly ``sqrt(beta)``
  regardless of ``lam`` -- the "critically damped" regime. Choosing::

        lr*   = (2 / (sqrt(lam_min) + sqrt(lam_max)))**2
        beta* = ((sqrt(lam_max) - sqrt(lam_min)) / (sqrt(lam_max) + sqrt(lam_min)))**2

  puts *every* direction in that regime and yields
  ``rate = (sqrt(kappa) - 1) / (sqrt(kappa) + 1)`` -- a square-root improvement
  in the condition number over gradient descent.

* Momentum stays stable for ``0 < lr * lam < 2 + 2 * beta``: it tolerates step
  sizes up to twice as large as gradient descent (``beta = 0`` recovers ``lr*lam < 2``).
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np


def gd_rate(lr: float, eigenvalues: Iterable[float]) -> float:
    """Per-step error contraction factor of gradient descent (>= 1 means it diverges)."""
    lam = np.asarray(list(eigenvalues), dtype=float)
    return float(np.max(np.abs(1.0 - lr * lam)))


def _momentum_direction_rate(lr: float, beta: float, lam: float) -> float:
    trace = 1.0 + beta - lr * lam
    det = beta
    disc = trace * trace - 4.0 * det
    if disc < 0.0:  # complex conjugate pair, |sigma| = sqrt(det)
        return float(np.sqrt(det))
    root = np.sqrt(disc)
    return float(max(abs(trace + root), abs(trace - root)) / 2.0)


def momentum_rate(lr: float, beta: float, eigenvalues: Iterable[float]) -> float:
    """Per-step error contraction factor of heavy-ball momentum (max over directions)."""
    return max(_momentum_direction_rate(lr, beta, float(lam)) for lam in eigenvalues)


def stability_limit(beta: float, lam_max: float) -> float:
    """Largest step size for which heavy-ball momentum still converges on curvature ``lam_max``."""
    return (2.0 + 2.0 * beta) / lam_max


def _nesterov_direction_rate(lr: float, beta: float, lam: float) -> float:
    # state (v, x): v' = beta v + lam x ; x' = x - lr (lam x + beta v')
    trace = 1.0 + beta - lr * lam * (1.0 + beta)
    det = beta * (1.0 - lr * lam)
    disc = trace * trace - 4.0 * det
    if disc < 0.0:
        return float(np.sqrt(abs(det)))
    root = np.sqrt(disc)
    return float(max(abs(trace + root), abs(trace - root)) / 2.0)


def nesterov_rate(lr: float, beta: float, eigenvalues: Iterable[float]) -> float:
    """Per-step contraction factor of Nesterov momentum (``w -= lr * (g + beta * v)`` form)."""
    return max(_nesterov_direction_rate(lr, beta, float(lam)) for lam in eigenvalues)


def nesterov_stability_limit(beta: float, lam_max: float) -> float:
    """Largest stable step size for Nesterov momentum: ``lr * lam_max < 2 (1 + beta) / (1 + 2 beta)``.

    Unlike heavy-ball momentum, which tolerates steps up to ``(2 + 2 beta) / lam_max``,
    Nesterov's look-ahead makes the *effective* step ``lr (1 + beta)`` on the first
    move, so its stable range shrinks below plain gradient descent's ``2 / lam_max``.
    """
    return 2.0 * (1.0 + beta) / ((1.0 + 2.0 * beta) * lam_max)


def gd_optimal(eigenvalues: Iterable[float]) -> Dict[str, float]:
    lam = np.asarray(list(eigenvalues), dtype=float)
    lo, hi = float(lam.min()), float(lam.max())
    kappa = hi / lo
    return {"lr": 2.0 / (lo + hi), "rate": (kappa - 1.0) / (kappa + 1.0), "kappa": kappa}


def momentum_optimal(eigenvalues: Iterable[float]) -> Dict[str, float]:
    lam = np.asarray(list(eigenvalues), dtype=float)
    lo, hi = float(lam.min()), float(lam.max())
    kappa = hi / lo
    slo, shi = np.sqrt(lo), np.sqrt(hi)
    return {
        "lr": (2.0 / (slo + shi)) ** 2,
        "beta": ((shi - slo) / (shi + slo)) ** 2,
        "rate": (np.sqrt(kappa) - 1.0) / (np.sqrt(kappa) + 1.0),
        "kappa": kappa,
    }


def steps_for_reduction(rate: float, factor: float = 1e-6) -> float:
    """Steps needed to shrink the error by ``factor`` at a geometric ``rate`` (inf if rate >= 1)."""
    if rate >= 1.0:
        return float("inf")
    if rate <= 0.0:
        return 1.0
    return float(np.log(factor) / np.log(rate))


def rate_grid(lrs: np.ndarray, betas: np.ndarray, eigenvalues: Iterable[float]) -> np.ndarray:
    """Theoretical momentum rate on a (beta, lr) grid; entries >= 1 mean divergence."""
    lam = [float(x) for x in eigenvalues]
    grid = np.empty((len(betas), len(lrs)))
    for i, b in enumerate(betas):
        for j, a in enumerate(lrs):
            grid[i, j] = momentum_rate(float(a), float(b), lam)
    return grid
