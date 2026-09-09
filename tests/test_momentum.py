"""Correctness checks: the closed-form theory must match what the optimisers actually do."""

import numpy as np
import pytest

from momentum_lab import (
    GradientDescent,
    Momentum,
    Nesterov,
    Quadratic,
    Rosenbrock,
    gd_optimal,
    gd_rate,
    momentum_optimal,
    momentum_rate,
    run,
    stability_limit,
    steps_to_reach,
)
from momentum_lab import regression
from momentum_lab.theory import steps_for_reduction


@pytest.fixture
def bowl():
    return Quadratic(eigenvalues=(1.0, 25.0))


def test_quadratic_gradient_matches_finite_differences(bowl):
    rng = np.random.default_rng(0)
    for _ in range(5):
        w = rng.normal(size=2) * 3
        g = bowl.grad(w)
        eps = 1e-6
        num = np.array([(bowl.value(w + eps * e) - bowl.value(w - eps * e)) / (2 * eps)
                        for e in np.eye(2)])
        assert np.allclose(g, num, atol=1e-5)


def test_rosenbrock_gradient_and_optimum():
    r = Rosenbrock()
    assert r.value(r.optimum) == 0.0
    assert np.allclose(r.grad(r.optimum), 0.0)
    rng = np.random.default_rng(1)
    w = rng.normal(size=2)
    eps = 1e-6
    num = np.array([(r.value(w + eps * e) - r.value(w - eps * e)) / (2 * eps) for e in np.eye(2)])
    assert np.allclose(r.grad(w), num, rtol=1e-4, atol=1e-4)


def test_momentum_with_zero_beta_is_gradient_descent(bowl):
    a = run(bowl, GradientDescent(0.05), [-10, 4], 30)
    b = run(bowl, Momentum(0.05, 0.0), [-10, 4], 30)
    c = run(bowl, Nesterov(0.05, 0.0), [-10, 4], 30)
    assert np.allclose(a.positions, b.positions)
    assert np.allclose(a.positions, c.positions)


def test_momentum_reaches_tolerance_much_faster_than_gd(bowl):
    lr = 0.9 * 2 / 25  # 90% of gradient descent's stability limit
    gd = run(bowl, GradientDescent(lr), [-10, 4], 200)
    mo = run(bowl, Momentum(lr, 0.55), [-10, 4], 200)
    k_gd, k_mo = steps_to_reach(gd, 1e-3), steps_to_reach(mo, 1e-3)
    assert k_gd is not None and k_mo is not None
    assert k_mo < k_gd / 3
    # after 40 steps plain GD is still visibly away from the optimum, momentum is not
    assert gd.distances[40] > 1e-1
    assert mo.distances[40] < 1e-3


def test_gd_oscillates_on_steep_axis_and_crawls_on_shallow_axis(bowl):
    lr = 0.9 * 2 / 25
    gd = run(bowl, GradientDescent(lr), [-10, 4], 10)
    y = gd.positions[:, 1]
    assert np.all(np.sign(y[1:]) == -np.sign(y[:-1]))  # sign flips every step
    x = gd.positions[:, 0]
    assert np.all(np.diff(x) > 0) and x[-1] < -4  # monotone but slow


def test_theoretical_rate_matches_measured_decay(bowl):
    lam = bowl.eigenvalues
    lr = 0.05
    for opt, rate in [(GradientDescent(lr), gd_rate(lr, lam)),
                      (Momentum(lr, 0.6), momentum_rate(lr, 0.6, lam))]:
        traj = run(bowl, opt, [-10, 4], 400)
        d = traj.distances
        # average per-step contraction over the tail must match the closed form
        measured = (d[300] / d[200]) ** (1 / 100)
        assert measured == pytest.approx(rate, rel=0.03)


def test_optimal_momentum_parameters_hit_sqrt_kappa_rate(bowl):
    lam = bowl.eigenvalues
    gd, mo = gd_optimal(lam), momentum_optimal(lam)
    kappa = 25.0
    assert gd["rate"] == pytest.approx((kappa - 1) / (kappa + 1))
    assert mo["rate"] == pytest.approx((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1))
    assert momentum_rate(mo["lr"], mo["beta"], lam) == pytest.approx(mo["rate"], abs=1e-9)
    # the optimum really is a minimum of the closed-form rate over a local grid
    for a in np.linspace(0.5, 1.5, 7) * mo["lr"]:
        for b in np.clip(np.linspace(0.5, 1.5, 7) * mo["beta"], 0, 0.999):
            assert momentum_rate(a, b, lam) >= mo["rate"] - 1e-9
    assert steps_for_reduction(mo["rate"]) < steps_for_reduction(gd["rate"]) / 4


def test_momentum_stability_boundary(bowl):
    beta = 0.5
    lam_max = float(bowl.eigenvalues.max())
    limit = stability_limit(beta, lam_max)
    assert limit == pytest.approx((2 + 2 * beta) / lam_max)
    stable = run(bowl, Momentum(0.98 * limit, beta), [-10, 4], 500)
    unstable = run(bowl, Momentum(1.02 * limit, beta), [-10, 4], 500)
    assert not stable.diverged and stable.distances[-1] < stable.distances[0]
    assert unstable.diverged or unstable.distances[-1] > stable.distances[0]
    assert momentum_rate(0.98 * limit, beta, bowl.eigenvalues) < 1.0
    assert momentum_rate(1.02 * limit, beta, bowl.eigenvalues) > 1.0


def test_large_beta_overshoots_and_small_beta_barely_helps(bowl):
    lr = 0.9 * 2 / 25
    gd = run(bowl, GradientDescent(lr), [-10, 4], 60)
    small = run(bowl, Momentum(lr, 0.1), [-10, 4], 60)
    good = run(bowl, Momentum(lr, 0.55), [-10, 4], 60)
    big = run(bowl, Momentum(lr, 0.95), [-10, 4], 60)
    # beta = 0.95 shoots past the optimum along the shallow axis and comes back
    assert big.positions[:, 0].max() > 2.0
    assert good.distances[-1] < small.distances[-1] < gd.distances[-1]
    assert good.distances[-1] < big.distances[-1]


def test_regression_momentum_beats_gd_at_the_same_learning_rate():
    for prob in (regression.make_linear_problem(), regression.make_logistic_problem()):
        lr = regression.default_lr(prob)
        runs = regression.compare(prob, lr, beta=0.5, epochs=150)
        by_name = {r["name"].split(" (")[0]: r for r in runs}
        gd, mo = by_name["gradient descent"], by_name["momentum"]
        assert np.all(np.isfinite(mo["losses"]))
        assert mo["distances"][-1] < 0.1 * gd["distances"][-1]
        assert mo["losses"][-1] <= gd["losses"][-1] + 1e-12
        assert prob.hessian_eigs.max() / prob.hessian_eigs.min() > 10


def test_nesterov_rate_and_stability_limit(bowl):
    from momentum_lab import nesterov_rate, nesterov_stability_limit

    lam = bowl.eigenvalues
    beta = 0.55
    limit = nesterov_stability_limit(beta, float(lam.max()))
    # the look-ahead form is *less* tolerant of big steps than plain gradient descent
    assert limit < 2.0 / lam.max() < stability_limit(beta, float(lam.max()))
    assert nesterov_rate(0.98 * limit, beta, lam) < 1.0 < nesterov_rate(1.02 * limit, beta, lam)
    ok = run(bowl, Nesterov(0.98 * limit, beta), [-10, 4], 600)
    bad = run(bowl, Nesterov(1.02 * limit, beta), [-10, 4], 600)
    assert not ok.diverged and ok.distances[-1] < 1e-6
    assert bad.diverged or bad.distances[-1] > 1.0
    # closed-form rate matches the measured tail decay at a safe step size
    lr = 0.04
    traj = run(bowl, Nesterov(lr, beta), [-10, 4], 400)
    measured = (traj.distances[300] / traj.distances[200]) ** (1 / 100)
    assert measured == pytest.approx(nesterov_rate(lr, beta, lam), rel=0.03)
