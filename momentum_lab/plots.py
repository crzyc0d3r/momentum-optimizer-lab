"""Figures: contour trajectories, momentum-rate sweep, convergence curves, rate heatmap, GIF."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

from .optimizers import GradientDescent, Momentum, Trajectory, run, steps_to_reach  # noqa: E402
from .theory import gd_optimal, momentum_optimal, rate_grid  # noqa: E402

COLORS = {
    "gradient descent": "#d62728",
    "momentum": "#1f77b4",
    "nesterov": "#2ca02c",
}


def _color(name: str) -> str:
    for key, col in COLORS.items():
        if name.startswith(key):
            return col
    return "#7f7f7f"


def _levels(Z: np.ndarray, n: int = 14) -> np.ndarray:
    lo = max(float(Z.min()), 1e-3)
    hi = float(Z.max())
    return np.geomspace(lo, hi, n)


def _extent(surface, trajectories: Sequence[Trajectory], margin: float = 0.12,
            clip: float = 40.0) -> dict:
    """Axis limits that contain the optimum, every (non-exploding) iterate and a margin."""
    pts = [surface.optimum[None, :]]
    for t in trajectories:
        p = t.positions
        keep = np.linalg.norm(p - surface.optimum, axis=1) <= clip
        pts.append(p[keep] if keep.any() else p[:1])
    pts = np.concatenate(pts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(hi - lo, 1.0)
    lo, hi = lo - margin * span, hi + margin * span
    return {"xlim": (float(lo[0]), float(hi[0])), "ylim": (float(lo[1]), float(hi[1]))}


def _draw_surface(ax, surface, grid_kwargs: Optional[dict] = None):
    X, Y, Z = surface.contour_grid(**(grid_kwargs or {}))
    ax.contour(X, Y, Z, levels=_levels(Z), colors="#9aa0a6", linewidths=0.7)
    ax.contourf(X, Y, Z, levels=_levels(Z), cmap="Blues_r", alpha=0.25)
    ax.plot(*surface.optimum, marker="*", color="black", markersize=14, zorder=5, label="optimum")
    ax.set_xlim(X.min(), X.max())
    ax.set_ylim(Y.min(), Y.max())
    xlabel, ylabel = getattr(surface, "axis_labels", ("$w_1$", "$w_2$"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")


def _label(traj: Trajectory, tol: Optional[float]) -> str:
    if tol is None:
        return traj.name
    k = steps_to_reach(traj, tol)
    if traj.diverged:
        return f"{traj.name} -- diverged"
    if k is None:
        return f"{traj.name} -- not within {tol:g} after {traj.steps} steps"
    return f"{traj.name} -- within {tol:g} at step {k}"


def plot_trajectories(surface, trajectories: Sequence[Trajectory], path, tol: Optional[float] = None,
                      title: Optional[str] = None, grid_kwargs: Optional[dict] = None) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    _draw_surface(ax, surface, grid_kwargs or _extent(surface, trajectories))
    for traj in trajectories:
        p = traj.positions
        ax.plot(p[:, 0], p[:, 1], "-o", color=_color(traj.name), markersize=3.5, linewidth=1.4,
                label=_label(traj, tol), alpha=0.95)
    start = trajectories[0].positions[0]
    ax.annotate("start", start, textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_title(title or f"{surface.name}: {trajectories[0].steps} steps at the same learning rate")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_beta_sweep(surface, lr: float, betas: Sequence[float], steps: int, w0, path,
                    tol: Optional[float] = None, grid_kwargs: Optional[dict] = None) -> Path:
    """One panel per momentum rate; plain gradient descent is drawn first for reference."""
    panels = [("gradient descent", GradientDescent(lr))] + [
        (f"momentum, beta = {b:g}", Momentum(lr, b)) for b in betas
    ]
    trajs = [run(surface, opt, w0, steps) for _, opt in panels]
    extent = grid_kwargs or _extent(surface, trajs)
    ncols = 2 if len(panels) >= 4 else len(panels)
    nrows = int(np.ceil(len(panels) / ncols))
    xspan = extent["xlim"][1] - extent["xlim"][0]
    yspan = extent["ylim"][1] - extent["ylim"][0]
    panel_h = 5.2 * yspan / xspan + 1.3
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, panel_h * nrows), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    for ax, (title, _), traj in zip(axes.ravel(), panels, trajs):
        _draw_surface(ax, surface, extent)
        p = traj.positions
        ax.plot(p[:, 0], p[:, 1], "-o", color=_color(traj.name), markersize=3, linewidth=1.3)
        k = steps_to_reach(traj, tol) if tol is not None else None
        sub = "diverged" if traj.diverged else (
            f"within {tol:g} at step {k}" if k is not None else
            f"final distance {traj.distances[-1]:.2g}")
        ax.set_title(f"{title}\n{sub}", fontsize=10)
    fig.suptitle(f"Momentum rate sweep -- learning rate {lr:g}, {steps} steps", fontsize=12)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_convergence(trajectories: Sequence[Trajectory], path, tol: Optional[float] = None,
                     theory: Optional[Dict[str, float]] = None) -> Path:
    """Distance to the optimum on a log axis, with optional dashed theoretical rates."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for traj in trajectories:
        d = np.maximum(traj.distances, 1e-16)
        ax.semilogy(d, color=_color(traj.name), linewidth=1.8, label=traj.name)
        if theory and traj.name in theory and theory[traj.name] < 1.0:
            k = np.arange(len(d))
            ax.semilogy(d[0] * theory[traj.name] ** k, "--", color=_color(traj.name), linewidth=1,
                        alpha=0.7, label=f"theory: rate {theory[traj.name]:.3f}")
    if tol is not None:
        ax.axhline(tol, color="black", linestyle=":", linewidth=1, label=f"tolerance {tol:g}")
    ax.set_xlabel("step")
    ax.set_ylabel("distance to optimum")
    ax.set_title("How fast does each optimiser close in on the minimum?")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_rate_heatmap(eigenvalues: Sequence[float], path, n: int = 220) -> Path:
    """Theoretical per-step contraction rate over (learning rate, momentum rate)."""
    lam = np.asarray(eigenvalues, dtype=float)
    lr_max = 4.2 / lam.max()  # momentum diverges beyond (2 + 2 beta) / lam_max <= 4 / lam_max
    lrs = np.linspace(lr_max / n, lr_max, n)
    betas = np.linspace(0.0, 0.995, n)
    grid = rate_grid(lrs, betas, lam)
    shown = np.where(grid < 1.0, grid, np.nan)

    gd, mo = gd_optimal(lam), momentum_optimal(lam)
    vmin = float(np.floor(mo["rate"] * 20) / 20)  # stretch the colour scale over the useful range
    fig, ax = plt.subplots(figsize=(8, 5.2))
    im = ax.imshow(shown, origin="lower", aspect="auto", cmap="viridis_r", vmin=vmin, vmax=1.0,
                   extent=[lrs[0], lrs[-1], betas[0], betas[-1]])
    ax.contour(lrs, betas, grid, levels=[1.0], colors="red", linewidths=1.2)
    ax.plot(gd["lr"], 0.0, marker="v", color="white", markersize=10, markeredgecolor="black",
            label=f"best gradient descent: lr={gd['lr']:.3g}, rate={gd['rate']:.3f}")
    ax.plot(mo["lr"], mo["beta"], marker="*", color="gold", markersize=16, markeredgecolor="black",
            label=f"best momentum: lr={mo['lr']:.3g}, beta={mo['beta']:.3f}, rate={mo['rate']:.3f}")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("momentum rate (beta)")
    ax.set_title(f"Per-step error contraction on a quadratic with condition number {gd['kappa']:g}\n"
                 "(grey = diverges; red line = stability boundary lr * lam_max = 2 + 2 beta)")
    ax.set_facecolor("#bfbfbf")
    fig.colorbar(im, ax=ax, label="contraction rate per step (lower is faster)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def animate_trajectories(surface, trajectories: Sequence[Trajectory], path, fps: int = 10,
                         grid_kwargs: Optional[dict] = None) -> Path:
    """Write a GIF in which every optimiser advances one step per frame."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    _draw_surface(ax, surface, grid_kwargs or _extent(surface, trajectories))
    lines, heads = [], []
    for traj in trajectories:
        (line,) = ax.plot([], [], "-", color=_color(traj.name), linewidth=1.5, label=traj.name)
        (head,) = ax.plot([], [], "o", color=_color(traj.name), markersize=6)
        lines.append(line)
        heads.append(head)
    ax.legend(loc="lower right", fontsize=8)
    title = ax.set_title("")
    n_frames = max(t.steps for t in trajectories) + 1

    def update(frame):
        for traj, line, head in zip(trajectories, lines, heads):
            k = min(frame, traj.steps)
            p = traj.positions[: k + 1]
            line.set_data(p[:, 0], p[:, 1])
            head.set_data([p[-1, 0]], [p[-1, 1]])
        title.set_text(f"step {frame}")
        return lines + heads + [title]

    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return path


def plot_regression(results: Dict[str, List[dict]], optimum_losses: Dict[str, float], path) -> Path:
    """Loss above the optimum (log scale) per epoch for each problem / optimiser."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.2))
    for ax, (pname, runs) in zip(np.atleast_1d(axes), results.items()):
        for r in runs:
            excess = np.maximum(r["losses"] - optimum_losses[pname], 1e-16)
            ax.semilogy(excess, color=_color(r["name"]), linewidth=1.8, label=r["name"])
        ax.set_title(pname)
        ax.set_xlabel("epoch (full-batch step)")
        ax.set_ylabel("loss - optimal loss")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Same learning rate, badly scaled features: momentum vs. gradient descent")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
