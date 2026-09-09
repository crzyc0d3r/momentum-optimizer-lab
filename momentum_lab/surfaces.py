"""Two-dimensional loss surfaces used to visualise optimiser trajectories.

Each surface exposes ``value(w)``, ``grad(w)``, ``optimum`` and a
``contour_grid()`` helper for plotting. ``w`` is a length-2 NumPy array.
"""

from __future__ import annotations

import numpy as np


class Quadratic:
    """An ill-conditioned bowl  f(w) = 1/2 * w^T A w  with its minimum at the origin.

    ``A`` is built from its eigenvalues (curvatures along the principal axes) and an
    optional rotation. With ``eigenvalues=(1, 25)`` and ``angle_deg=0`` the surface is
    a long, narrow valley: shallow along ``x`` (curvature 1) and steep along ``y``
    (curvature 25). Gradient descent zig-zags across the steep wall while crawling
    along the shallow floor -- the classic picture momentum was invented to fix.

    Because the surface is quadratic, the closed-form convergence analysis in
    ``theory.py`` applies exactly.
    """

    def __init__(self, eigenvalues=(1.0, 25.0), angle_deg: float = 0.0):
        lam = np.asarray(eigenvalues, dtype=float)
        if lam.shape != (2,) or np.any(lam <= 0):
            raise ValueError("eigenvalues must be two positive numbers")
        theta = np.deg2rad(angle_deg)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]])
        self.A = rot @ np.diag(lam) @ rot.T
        self.eigenvalues = np.sort(lam)
        self.optimum = np.zeros(2)
        self.name = f"quadratic bowl (condition number {self.condition_number:g})"
        self.axis_labels = (("$w_1$ (shallow direction)", "$w_2$ (steep direction)")
                            if angle_deg % 180 == 0 else ("$w_1$", "$w_2$"))

    @property
    def condition_number(self) -> float:
        return float(self.eigenvalues[-1] / self.eigenvalues[0])

    def value(self, w) -> float:
        w = np.asarray(w, dtype=float)
        return float(0.5 * w @ self.A @ w)

    def grad(self, w) -> np.ndarray:
        return self.A @ np.asarray(w, dtype=float)

    def hessian(self, w=None) -> np.ndarray:
        return self.A.copy()

    def contour_grid(self, xlim=(-11, 3), ylim=(-6, 6), n: int = 300):
        xs = np.linspace(*xlim, n)
        ys = np.linspace(*ylim, n)
        X, Y = np.meshgrid(xs, ys)
        pts = np.stack([X.ravel(), Y.ravel()], axis=1)
        Z = 0.5 * np.einsum("ni,ij,nj->n", pts, self.A, pts).reshape(X.shape)
        return X, Y, Z


class Rosenbrock:
    """The non-convex 'banana' function  f(x, y) = (a - x)^2 + b (y - x^2)^2.

    Its minimum sits at ``(a, a^2)`` at the end of a curved, very flat valley.
    Unlike the quadratic bowl there is no closed-form rate here; it is included so
    you can watch the same optimisers on a landscape where curvature changes
    along the path.
    """

    def __init__(self, a: float = 1.0, b: float = 100.0):
        self.a, self.b = float(a), float(b)
        self.optimum = np.array([self.a, self.a**2])
        self.name = f"Rosenbrock (a={self.a:g}, b={self.b:g})"
        self.axis_labels = ("$x$", "$y$")

    def value(self, w) -> float:
        x, y = np.asarray(w, dtype=float)
        return float((self.a - x) ** 2 + self.b * (y - x**2) ** 2)

    def grad(self, w) -> np.ndarray:
        x, y = np.asarray(w, dtype=float)
        dx = -2.0 * (self.a - x) - 4.0 * self.b * x * (y - x**2)
        dy = 2.0 * self.b * (y - x**2)
        return np.array([dx, dy])

    def hessian(self, w) -> np.ndarray:
        x, y = np.asarray(w, dtype=float)
        return np.array(
            [
                [2.0 - 4.0 * self.b * (y - 3.0 * x**2), -4.0 * self.b * x],
                [-4.0 * self.b * x, 2.0 * self.b],
            ]
        )

    def contour_grid(self, xlim=(-2.0, 2.0), ylim=(-1.0, 3.0), n: int = 300):
        xs = np.linspace(*xlim, n)
        ys = np.linspace(*ylim, n)
        X, Y = np.meshgrid(xs, ys)
        Z = (self.a - X) ** 2 + self.b * (Y - X**2) ** 2
        return X, Y, Z
