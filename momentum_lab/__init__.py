"""momentum_lab -- see, measure and predict what momentum does to gradient descent.

Public API (everything is NumPy-only):

    surfaces   : Quadratic, Rosenbrock            -- loss landscapes with value/grad
    optimizers : GradientDescent, Momentum, Nesterov, run, steps_to_reach
    theory     : gd_rate, momentum_rate, nesterov_rate, gd_optimal, momentum_optimal, rate_grid
    plots      : contour/trajectory figures, beta sweep, rate heatmap, GIF animation
    regression : GD vs momentum on badly-scaled linear/logistic regression
"""

from .optimizers import GradientDescent, Momentum, Nesterov, Trajectory, run, steps_to_reach
from .surfaces import Quadratic, Rosenbrock
from .theory import (
    gd_optimal,
    gd_rate,
    momentum_optimal,
    momentum_rate,
    nesterov_rate,
    nesterov_stability_limit,
    rate_grid,
    stability_limit,
)

__all__ = [
    "GradientDescent",
    "Momentum",
    "Nesterov",
    "Trajectory",
    "run",
    "steps_to_reach",
    "Quadratic",
    "Rosenbrock",
    "gd_rate",
    "momentum_rate",
    "gd_optimal",
    "momentum_optimal",
    "nesterov_rate",
    "nesterov_stability_limit",
    "rate_grid",
    "stability_limit",
]
