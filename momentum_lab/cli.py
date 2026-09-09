"""Command-line entry point: ``python -m momentum_lab <command> [options]``.

Commands
--------
trajectories  gradient descent vs momentum (vs Nesterov) paths on the contour plot
sweep         one panel per momentum rate: too small / about right / too large
convergence   distance-to-optimum curves with the closed-form rates overlaid
heatmap       theoretical contraction rate over (learning rate, momentum rate)
animate       the trajectories figure as a GIF, one optimiser step per frame
regression    GD vs momentum vs Nesterov on badly scaled linear + logistic regression
rosenbrock    the same optimisers on the non-convex Rosenbrock valley
table         print the closed-form analysis and measured steps-to-tolerance
all           everything above, written to --outdir (default ./figures)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import plots, regression
from .optimizers import GradientDescent, Momentum, Nesterov, run, steps_to_reach
from .surfaces import Quadratic, Rosenbrock
from .theory import (
    gd_optimal,
    gd_rate,
    momentum_optimal,
    momentum_rate,
    nesterov_rate,
    nesterov_stability_limit,
    stability_limit,
    steps_for_reduction,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m momentum_lab", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="all",
                   choices=["all", "trajectories", "sweep", "convergence", "heatmap", "animate",
                            "regression", "rosenbrock", "table"])
    p.add_argument("--outdir", default="figures", help="where figures are written")
    p.add_argument("--kappa", type=float, default=25.0,
                   help="condition number of the quadratic bowl (steep / shallow curvature)")
    p.add_argument("--angle", type=float, default=0.0, help="rotate the bowl by this many degrees")
    p.add_argument("--lr", type=float, default=None,
                   help="learning rate shared by every optimiser (default: 90%% of GD's stability limit)")
    p.add_argument("--beta", type=float, default=0.55, help="momentum rate for the main comparison")
    p.add_argument("--betas", type=float, nargs="+", default=[0.1, 0.55, 0.95],
                   help="momentum rates for the sweep panel")
    p.add_argument("--steps", type=int, default=40, help="optimiser steps to run")
    p.add_argument("--tol", type=float, default=1e-3, help="'converged' when this close to the optimum")
    p.add_argument("--start", type=float, nargs=2, default=[-10.0, 4.0], help="starting point w0")
    p.add_argument("--nesterov", action="store_true", help="add Nesterov momentum to the comparison")
    p.add_argument("--epochs", type=int, default=150, help="epochs for the regression demo")
    p.add_argument("--fps", type=int, default=10, help="frames per second for the GIF")
    return p


def _surface(args) -> Quadratic:
    return Quadratic(eigenvalues=(1.0, args.kappa), angle_deg=args.angle)


def _lr(args, surface) -> float:
    if args.lr is not None:
        return args.lr
    return 0.9 * 2.0 / float(surface.eigenvalues.max())


def _optimizers(args, lr):
    opts = [GradientDescent(lr), Momentum(lr, args.beta)]
    if args.nesterov:
        opts.append(Nesterov(lr, args.beta))
    return opts


def _trajectories(args, surface, lr):
    return [run(surface, opt, args.start, args.steps) for opt in _optimizers(args, lr)]


def cmd_table(args, out: Path) -> None:
    surface = _surface(args)
    lr = _lr(args, surface)
    lam = surface.eigenvalues
    gd, mo = gd_optimal(lam), momentum_optimal(lam)
    print(f"Surface: {surface.name}; curvatures {lam[0]:g} and {lam[1]:g}; start {tuple(args.start)}")
    print(f"Shared learning rate: {lr:.4g}")
    print(f"  stability limits at beta={args.beta:g}: gradient descent {2 / lam[1]:.4g}, "
          f"momentum {stability_limit(args.beta, lam[1]):.4g}, "
          f"nesterov {nesterov_stability_limit(args.beta, lam[1]):.4g}")
    print()
    print("Closed-form per-step contraction rates (fraction of the error that survives each step):")
    print(f"  gradient descent @ lr={lr:.4g}:            {gd_rate(lr, lam):.4f}")
    for b in sorted(set([args.beta] + list(args.betas))):
        print(f"  momentum beta={b:<5g} @ lr={lr:.4g}:     {momentum_rate(lr, b, lam):.4f}")
    if args.nesterov:
        print(f"  nesterov beta={args.beta:<5g} @ lr={lr:.4g}:     {nesterov_rate(lr, args.beta, lam):.4f}")
    print(f"  best possible GD  (lr={gd['lr']:.4g}):            {gd['rate']:.4f}   "
          f"= (kappa-1)/(kappa+1)")
    print(f"  best possible momentum (lr={mo['lr']:.4g}, beta={mo['beta']:.3f}): {mo['rate']:.4f}   "
          f"= (sqrt(kappa)-1)/(sqrt(kappa)+1)")
    print(f"  steps to shrink the error 1e6x: GD {steps_for_reduction(gd['rate']):.0f} "
          f"vs momentum {steps_for_reduction(mo['rate']):.0f}")
    print()
    print(f"Measured on the bowl, {args.steps} steps, tolerance {args.tol:g}:")
    for traj in _trajectories(args, surface, lr):
        k = steps_to_reach(traj, args.tol)
        status = "diverged" if traj.diverged else (f"within tol at step {k}" if k is not None
                                                   else "NOT within tol")
        print(f"  {traj.name:<24} final distance {traj.distances[-1]:.3g}   {status}")


def cmd_trajectories(args, out: Path) -> None:
    surface = _surface(args)
    lr = _lr(args, surface)
    path = plots.plot_trajectories(surface, _trajectories(args, surface, lr),
                                   out / "trajectories.png", tol=args.tol)
    print(f"wrote {path}")


def cmd_sweep(args, out: Path) -> None:
    surface = _surface(args)
    lr = _lr(args, surface)
    path = plots.plot_beta_sweep(surface, lr, args.betas, args.steps, args.start,
                                 out / "momentum_rate_sweep.png", tol=args.tol)
    print(f"wrote {path}")


def cmd_convergence(args, out: Path) -> None:
    surface = _surface(args)
    lr = _lr(args, surface)
    trajs = _trajectories(args, surface, lr)
    theory = {"gradient descent": gd_rate(lr, surface.eigenvalues),
              f"momentum (beta={args.beta:g})": momentum_rate(lr, args.beta, surface.eigenvalues)}
    path = plots.plot_convergence(trajs, out / "convergence.png", tol=args.tol, theory=theory)
    print(f"wrote {path}")


def cmd_heatmap(args, out: Path) -> None:
    surface = _surface(args)
    path = plots.plot_rate_heatmap(surface.eigenvalues, out / "rate_heatmap.png")
    print(f"wrote {path}")


def cmd_animate(args, out: Path) -> None:
    surface = _surface(args)
    lr = _lr(args, surface)
    path = plots.animate_trajectories(surface, _trajectories(args, surface, lr),
                                      out / "trajectories.gif", fps=args.fps)
    print(f"wrote {path}")


def cmd_regression(args, out: Path) -> None:
    problems = [regression.make_linear_problem(), regression.make_logistic_problem()]
    results, optimum = {}, {}
    for prob in problems:
        lr = regression.default_lr(prob)
        runs = regression.compare(prob, lr, args.beta, args.epochs, include_nesterov=args.nesterov)
        results[prob.name] = runs
        optimum[prob.name] = prob.loss(prob.w_star)
        kappa = prob.hessian_eigs.max() / prob.hessian_eigs.min()
        print(f"{prob.name}: Hessian condition number {kappa:.1f}, lr {lr:.4g}, {args.epochs} epochs")
        for r in runs:
            print(f"  {r['name']:<24} final loss {r['losses'][-1]:.6f}  "
                  f"(excess {r['losses'][-1] - optimum[prob.name]:.2e}, "
                  f"distance to w* {r['distances'][-1]:.2e})")
    path = plots.plot_regression(results, optimum, out / "regression.png")
    print(f"wrote {path}")


def cmd_rosenbrock(args, out: Path) -> None:
    surface = Rosenbrock()
    lr, beta, steps = 1.5e-3, 0.9, 3000
    opts = [GradientDescent(lr), Momentum(lr, beta)]
    if args.nesterov:
        opts.append(Nesterov(lr, beta))
    trajs = [run(surface, opt, [-1.5, 2.0], steps) for opt in opts]
    for t in trajs:
        print(f"  {t.name:<24} after {steps} steps: distance to optimum {t.distances[-1]:.3g}")
    path = plots.plot_trajectories(surface, trajs, out / "rosenbrock.png", tol=1e-2,
                                   title=f"Rosenbrock valley: lr={lr:g}, beta={beta:g}, {steps} steps",
                                   grid_kwargs={"xlim": (-2, 2), "ylim": (-0.5, 3)})
    print(f"wrote {path}")


COMMANDS = {
    "table": cmd_table,
    "trajectories": cmd_trajectories,
    "sweep": cmd_sweep,
    "convergence": cmd_convergence,
    "heatmap": cmd_heatmap,
    "animate": cmd_animate,
    "regression": cmd_regression,
    "rosenbrock": cmd_rosenbrock,
}


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=4, suppress=True)
    if args.command == "all":
        for name in ["table", "trajectories", "sweep", "convergence", "heatmap", "regression",
                     "rosenbrock", "animate"]:
            print(f"== {name} ==")
            COMMANDS[name](args, out)
            print()
    else:
        COMMANDS[args.command](args, out)
