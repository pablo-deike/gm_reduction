"""Generic plots for GM reductions — algorithm-agnostic.

Nothing here knows which algorithm produced a mixture. Every function takes plain
data — a target, a mapping of *label* to reduced mixture, a mapping of label to
number, a mapping of label to curve — so adding a reduction method never requires
touching this module.

Running and plotting are deliberately separate steps: the algorithms
(:mod:`src.reduction` for the classical ones, :mod:`src.training` for the gradient
ones) are called directly by the caller, and whatever they return is passed here as
plain dicts. ``notebooks/reduction_method_comparison.ipynb`` is the worked example.

Contrast with ``utils.py``, which plots *averaged grids* over (dim x loss) for the
batch experiments, and with ``toy.py``, which plots a single reduction's training
evolution. This module plots several *finished* reductions against each other.
"""

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from gmtorch import GaussianMixture
from src import plot_style  # noqa: F401  (registers the thesis font on import)

DEFAULT_MAX_COLS = 3


def density_1d(gm: GaussianMixture, xs: torch.Tensor) -> np.ndarray:
    """Mixture pdf on a 1-D grid."""
    with torch.no_grad():
        return gm.prob(xs.unsqueeze(-1)).detach().cpu().numpy()


def plot_bounds(gm: GaussianMixture, pad: float = 3.0) -> list[tuple[float, float]]:
    """Per-dimension ``(min, max)`` covering the mixture's components with padding."""
    means = gm.means.detach()
    stds = gm.covariances.detach().diagonal(dim1=-2, dim2=-1).clamp(min=0).sqrt()
    lo = (means - pad * stds).min(dim=0).values
    hi = (means + pad * stds).max(dim=0).values
    return [(float(lo[d]), float(hi[d])) for d in range(gm.dim)]


def plot_densities(
    target: GaussianMixture,
    reduced: Mapping[str, GaussianMixture],
    *,
    subtitles: Mapping[str, str] | None = None,
    max_cols: int = DEFAULT_MAX_COLS,
    n_grid: int = 400,
):
    """One panel per reduced mixture, each drawn against the same target.

    Parameters
    ----------
    target : GaussianMixture
        Drawn in every panel, so the panels are directly comparable.
    reduced : Mapping[str, GaussianMixture]
        Label to reduced mixture. Panel order follows the mapping's order.
    subtitles : Mapping[str, str], optional
        Extra text appended to a panel's title — a metric, a runtime, anything.
    max_cols : int
        Panels wrap onto further rows beyond this width.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if target.dim not in (1, 2):
        msg = f"plot_densities supports dim 1 or 2, got {target.dim}"
        raise ValueError(msg)

    n_cols = min(len(reduced), max_cols)
    n_rows = math.ceil(len(reduced) / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False
    )
    flat_axes = [ax for row in axes for ax in row]
    for unused in flat_axes[len(reduced) :]:
        unused.axis("off")

    bounds = plot_bounds(target)
    for ax, (label, gm) in zip(flat_axes, reduced.items(), strict=False):
        if target.dim == 1:
            xs = torch.linspace(bounds[0][0], bounds[0][1], n_grid)
            ax.plot(
                xs, density_1d(target, xs), label=f"target (K={target.n_components})"
            )
            ax.plot(
                xs, density_1d(gm, xs), "--", label=f"reduced (K={gm.n_components})"
            )
            ax.set_xlabel("x")
            ax.set_ylabel("density")
            ax.legend()
        else:
            xs = torch.linspace(bounds[0][0], bounds[0][1], n_grid // 2)
            ys = torch.linspace(bounds[1][0], bounds[1][1], n_grid // 2)
            grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
            points = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
            with torch.no_grad():
                target_density = target.prob(points).reshape(grid_x.shape).cpu().numpy()
                reduced_density = gm.prob(points).reshape(grid_x.shape).cpu().numpy()
            ax.contour(grid_x, grid_y, target_density, levels=8, cmap="Blues")
            ax.contour(
                grid_x, grid_y, reduced_density, levels=8, cmap="Reds", linestyles="--"
            )
            ax.set_xlabel("$x_1$")
            ax.set_ylabel("$x_2$")
            ax.set_aspect("equal")

        title = label if subtitles is None else f"{label}\n{subtitles.get(label, '')}"
        ax.set_title(title)

    fig.tight_layout()
    return fig


def plot_metric_bars(
    values: Mapping[str, float],
    *,
    ylabel: str,
    title: str = "",
    log: bool = True,
    errors: Mapping[str, float] | None = None,
    ax=None,
):
    """Bar chart of one number per method, sorted best (lowest) first.

    ``log=True`` by default because reduction errors routinely span decades, and a
    linear axis then shows a single bar and a row of slivers.

    ``errors``, if given, draws a symmetric error bar per method (e.g. the
    standard deviation across random targets/initialisations) — missing entries
    default to 0.
    """
    ordered = dict(sorted(values.items(), key=lambda item: item[1]))
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 * len(ordered) + 2, 4))

    yerr = [errors.get(k, 0.0) for k in ordered] if errors is not None else None
    bars = ax.bar(list(ordered), list(ordered.values()), yerr=yerr, capsize=4)
    if log:
        ax.set_yscale("log")
    ax.bar_label(bars, fmt="%.2e", padding=2, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.figure.tight_layout()
    return ax.figure


def plot_convergence(
    histories: Mapping[str, Sequence[float]],
    *,
    references: Mapping[str, float] | None = None,
    xlabel: str = "iteration",
    ylabel: str = "$J_S$ (ISE)",
    title: str = "",
    log: bool = True,
    ax=None,
):
    """Iteration traces, optionally over horizontal reference lines.

    ``references`` draws one dashed horizontal line per entry — the natural way to
    show where a non-iterative method landed, so an iterative one can be read against
    it: the step at which a curve crosses a line is the step at which it overtakes
    that method.

    Only pass curves whose x-axes mean the same thing; this function does not check.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    for label, history in histories.items():
        ax.plot(range(len(history)), history, label=label)

    for index, (label, value) in enumerate(sorted((references or {}).items())):
        ax.axhline(
            value,
            ls="--",
            lw=1.2,
            color=f"C{index + len(histories)}",
            label=f"{label} (final)",
        )

    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.figure.tight_layout()
    return ax.figure
