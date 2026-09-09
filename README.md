# momentum-optimizer-lab

A small, dependency-light (NumPy + Matplotlib) lab that makes **momentum** in
gradient-based optimisation *visible*, *measurable* and *predictable*:

* **See it** -- gradient descent and momentum race across an ill-conditioned loss
  surface (contour plots + an animated GIF), plus a sweep that shows what
  happens when the momentum rate is too small, about right, or too large.
* **Measure it** -- the same optimisers train badly-scaled linear and logistic
  regression models; distance-to-optimum curves are plotted against the
  closed-form convergence rate.
* **Predict it** -- a `theory` module with the exact per-step contraction rate,
  the optimal learning-rate / momentum pair, the stability limits, and a heatmap
  of the whole (learning rate, momentum) plane. Tests check that the theory
  matches what the optimisers actually do.

## What and why

In plain gradient descent every update depends only on the *current* gradient:

```
w_{k+1} = w_k - lr * g_k
```

On a loss surface shaped like a long narrow valley (steep walls, shallow floor)
that is a bad deal. Along the steep direction the step overshoots and the iterate
zig-zags from wall to wall; along the shallow direction the gradient is tiny and
progress crawls. Turn the learning rate up and the zig-zag diverges; turn it down
and the crawl gets slower. After a fixed budget of steps the optimiser is still
some way from the minimum.

Momentum changes one thing: instead of the raw gradient, the parameters move
along an **exponentially-weighted running sum of past gradients**:

```
v_{k+1} = beta * v_k + g_k          # beta in [0, 1) is the momentum rate
w_{k+1} = w_k - lr * v_{k+1}
```

Because each old gradient is shrunk by `beta` every step, gradients that keep
pointing the same way (along the valley floor) accumulate and the effective step
grows towards `lr / (1 - beta)`, while gradients that flip sign every step
(across the valley walls) cancel out. The trajectory is smoother *and* faster.

Momentum adds a hyper-parameter, and it has to be tuned like any other:

| momentum rate `beta` | what you see |
| --- | --- |
| too small (e.g. 0.1) | almost indistinguishable from gradient descent -- the speed-up is gone |
| about right (0.55 at the default learning rate) | oscillations damp out, the iterate reaches the minimum in a fraction of the steps |
| too large (e.g. 0.95) | the iterate carries so much velocity that it overshoots the minimum and loops around it |

The lab reproduces exactly this picture and then goes one step further: on a
quadratic surface the behaviour can be computed in closed form, so every
qualitative claim above is checked against a number.

![gradient descent vs momentum on an ill-conditioned bowl](docs/trajectories.png)

![momentum rate sweep: too small, about right, too large](docs/momentum_rate_sweep.png)

(`docs/*.png` are checked-in copies of two of the figures `python -m momentum_lab all`
writes to `figures/`.)

### The closed-form story (quadratic bowl, condition number kappa = 25)

| optimiser | per-step contraction rate | steps to shrink the error 10^6 x |
| --- | --- | --- |
| gradient descent, `lr = 0.072` (90 % of its stability limit) | 0.928 | 185 |
| momentum, same `lr`, `beta = 0.55` | 0.742 | 46 |
| best possible gradient descent (`lr = 2 / (lam_min + lam_max)`) | `(kappa - 1) / (kappa + 1)` = 0.923 | 173 |
| best possible momentum (`lr = 0.111`, `beta = 0.444`) | `(sqrt(kappa) - 1) / (sqrt(kappa) + 1)` = 0.667 | 34 |

Momentum turns a dependence on the condition number `kappa` into a dependence
on `sqrt(kappa)`; the tests verify that the measured decay matches these rates
to within 3 %. `python -m momentum_lab table` prints this analysis for any
`--kappa`, `--lr` and `--beta`.

### Figures produced by `python -m momentum_lab all`

| file | what it shows |
| --- | --- |
| `figures/trajectories.png` | gradient descent (red) zig-zagging and stopping short vs. momentum (blue) reaching the minimum, 40 steps, same learning rate |
| `figures/trajectories.gif` | the same race, one optimiser step per frame |
| `figures/momentum_rate_sweep.png` | four panels: gradient descent, then momentum with `beta` too small / about right / too large (overshooting) |
| `figures/convergence.png` | distance to the optimum on a log axis with the theoretical rates drawn as dashed lines |
| `figures/rate_heatmap.png` | closed-form contraction rate over the whole (learning rate, momentum rate) plane, with both optima and the divergence boundary marked |
| `figures/regression.png` | loss above the optimum per epoch for badly-scaled linear and logistic regression trained with the same optimisers |
| `figures/rosenbrock.png` | the optimisers on the non-convex Rosenbrock valley (no closed form, same qualitative story) |

## Code map

| Path | Responsibility |
| --- | --- |
| `momentum_lab/__init__.py` | Package exports. |
| `momentum_lab/surfaces.py` | Loss landscapes: `Quadratic` (ill-conditioned bowl built from two curvatures and a rotation) and `Rosenbrock`; each has `value`, `grad`, `hessian`, `optimum`, `contour_grid`. |
| `momentum_lab/optimizers.py` | `GradientDescent`, heavy-ball `Momentum` and `Nesterov` (same update rules as `torch.optim.SGD`), the `run` loop that records a `Trajectory`, and `steps_to_reach`. |
| `momentum_lab/theory.py` | Closed-form analysis on quadratics: `gd_rate`, `momentum_rate`, `nesterov_rate`, optimal `lr`/`beta` pairs, stability limits, `rate_grid` for the heatmap. |
| `momentum_lab/regression.py` | Badly-scaled linear (MSE) and L2-logistic regression problems with exact reference minimisers, a full-batch `train` loop and `compare`. |
| `momentum_lab/plots.py` | All figures: contour trajectories, momentum-rate sweep, convergence curves, rate heatmap, regression curves, GIF animation. |
| `momentum_lab/cli.py` / `__main__.py` | `python -m momentum_lab <command>`; wires surfaces, optimisers, theory and plots together. |
| `tests/test_momentum.py` | Gradient checks, `beta = 0` equals gradient descent, momentum converges >3x faster, GD zig-zag/crawl pattern, measured decay matches closed-form rates, optimal parameters hit the `sqrt(kappa)` rate, stability boundaries (heavy ball and Nesterov), over-/under-shooting with large/small `beta`, regression speed-up. |
| `conftest.py` | Puts the repo root on `sys.path` for `pytest`. |
| `requirements.txt` / `.gitignore` | Dependencies; `figures/` is generated and ignored. |
| `docs/trajectories.png`, `docs/momentum_rate_sweep.png` | Checked-in copies of the two headline figures so they render in this README. |

## How the pieces fit together

```mermaid
flowchart LR
    S["surfaces.py<br/>Quadratic / Rosenbrock<br/>value, grad, optimum"] --> R["optimizers.run()<br/>records a Trajectory"]
    O["optimizers.py<br/>GradientDescent<br/>Momentum (heavy ball)<br/>Nesterov"] --> R
    R --> P["plots.py<br/>contours, sweep, GIF,<br/>convergence curves"]
    T["theory.py<br/>closed-form rates,<br/>optimal lr / beta,<br/>stability limits"] --> P
    T --> H["rate_heatmap.png"]
    G["regression.py<br/>badly-scaled linear +<br/>logistic regression"] --> O
    G --> P
    C["cli.py<br/>python -m momentum_lab"] --> R
    C --> T
    C --> G
    P --> F["figures/*.png, *.gif"]
    R --> X["tests/<br/>measured decay == theory"]
    T --> X
```

## Run it

```bash
pip install -r requirements.txt        # numpy, matplotlib, pytest

pytest -q                              # 11 tests, < 1 s

python -m momentum_lab all             # every figure into ./figures + the analysis table
python -m momentum_lab table           # just the closed-form numbers
python -m momentum_lab sweep --betas 0.2 0.6 0.9 0.99
python -m momentum_lab trajectories --kappa 100 --steps 80
python -m momentum_lab trajectories --nesterov --lr 0.04 --steps 80
python -m momentum_lab animate --fps 12
python -m momentum_lab --help
```

Defaults: a bowl with curvatures 1 and 25 (`--kappa 25`), start at `(-10, 4)`,
learning rate at 90 % of gradient descent's stability limit (`0.072`), momentum
rate `0.55`, 40 steps, "converged" when within `1e-3` of the minimum.

Minimal API:

```python
from momentum_lab import Quadratic, GradientDescent, Momentum, run, steps_to_reach, momentum_optimal

bowl = Quadratic(eigenvalues=(1.0, 25.0))
gd = run(bowl, GradientDescent(lr=0.072), w0=[-10, 4], steps=40)
mo = run(bowl, Momentum(lr=0.072, beta=0.55), w0=[-10, 4], steps=40)
print(steps_to_reach(gd, 1e-3), steps_to_reach(mo, 1e-3))   # None, 31
print(momentum_optimal(bowl.eigenvalues))                    # lr 0.111, beta 0.444, rate 0.667
```

## Notes

* **Why `beta = 0.55` and not the folklore 0.9?** The best momentum rate depends
  on the learning rate. At `lr = 0.072` the shallow direction (curvature 1) is
  critically damped when `(1 - sqrt(beta))^2 = lr * lam_min`, i.e.
  `beta ~ 0.54`; anything larger is under-damped and overshoots, which is exactly
  what the `beta = 0.95` panel shows. With a *smaller* learning rate the sweet
  spot moves up towards 0.9-0.99 -- `python -m momentum_lab heatmap` draws the
  whole trade-off.
* **Stability.** Heavy-ball momentum converges for `lr * lam_max < 2 + 2 beta`,
  so it tolerates learning rates up to twice as large as gradient descent
  (`lr * lam_max < 2`). The Nesterov variant in the `w -= lr * (g + beta * v)`
  form is *less* tolerant (`lr * lam_max < 2 (1 + beta) / (1 + 2 beta)`), which
  is why `--nesterov` diverges at the default learning rate and is happy at
  `--lr 0.04`; the `table` command prints all three limits.
* **Beyond quadratics.** The closed-form rates are exact only for quadratic
  losses, but the qualitative picture carries over: the logistic-regression and
  Rosenbrock demos show the same crawl-vs-glide contrast without any formula.
* Everything is full-batch and deterministic; there is no stochastic noise here
  on purpose, so that what you see is the optimiser and nothing else.

## References

* B. T. Polyak, *Some methods of speeding up the convergence of iteration
  methods*, 1964 -- the heavy-ball method.
* G. Goh, *Why Momentum Really Works*, Distill 2017 --
  <https://distill.pub/2017/momentum/> (the eigen-decomposition analysis and the
  `sqrt(kappa)` result reproduced in `theory.py`; the interactive figures there
  are the inspiration for the sweep and heatmap).
* I. Sutskever, J. Martens, G. Dahl, G. Hinton, *On the importance of
  initialization and momentum in deep learning*, ICML 2013 -- Nesterov momentum
  for neural networks.
* `torch.optim.SGD` documentation --
  <https://pytorch.org/docs/stable/generated/torch.optim.SGD.html> (the exact
  update rules implemented in `optimizers.py`).
