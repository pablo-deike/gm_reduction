r"""Plots of single, illustrative GM reductions: the densities themselves, and how they move.

The batch tooling plots curves averaged over a grid; this module draws the *mixtures*
-- target against reduced, as a 1-D curve or 2-D contours -- for the toy problems of
``notebooks/toy_reduction.ipynb``. Nothing here solves anything: the notebook reads what
``src.run_slsqp`` wrote for the ``toy_*`` entries of ``experiments.yaml``, the reported
start's every iterate included (``slsqp_record_path``).

Every mixture is a parameter dict with ``weights``, ``means`` and ``covariances`` -- a
stored ``target`` or ``final_params`` struct, or one step of a path. Its density is
evaluated from the dict rather than through ``GaussianMixture``, whose constructor
rejects the intermediate iterates: SLSQP holds the simplex only to its tolerance, and
the plot should show the iterate as it is.

Example
-------
>>> from src.toy import plot_divergence_history, plot_reduction, plot_reduction_evolution
>>> plot_reduction(row["target"], row["final_params"])  # doctest: +SKIP
>>> plot_divergence_history(curve, marked_steps=evolution_steps(len(curve)))  # doctest: +SKIP
>>> plot_reduction_evolution(row["target"], snapshots, curve)  # doctest: +SKIP
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator

from gmtorch._gaussian_mixture import GaussianMixture

from src.plot_style import fill, readable_log_axis  # also registers the thesis font
from src.generators import load_generators

TARGET_COLOR = "0.8"
REDUCED_COLOR = "#1f77b4"
OVERLAP_COLOR = "#ff7f0e"
COMPONENT_COLOR = "#d62728"
# A 2-D component is drawn by its ``COMPONENT_SIGMAS``-sigma ellipse, unless its weight is
# below ``MIN_DRAWN_WEIGHT``: a weightless component is not part of the mixture.
COMPONENT_SIGMAS = 2.0
MIN_DRAWN_WEIGHT = 1e-6
# The legend entries of a density panel (:func:`draw_density`): ``{k}`` is the mixture's
# component count, ``{sigmas}`` ``COMPONENT_SIGMAS``.
TARGET_LABEL = "target (K={k})"
REDUCED_LABEL = "reduced (K={k})"
COMPONENTS_LABEL = r"reduced components (${sigmas}\sigma$)"

def make_demo_target(
    *, k_target: int = 5, dim: int = 1, spread: float = 4.0, seed: int = 0
) -> GaussianMixture:
    """Build a clearly **multimodal** target GM for the demos.

    ``GaussianMixture.random`` draws all component means from a standard normal,
    so they cluster near the origin and the mixture collapses to a single hump —
    which makes a reduction demo look like nothing is happening. Here the means
    are placed far apart (evenly on a line in 1-D, on a circle in 2-D) at radius
    ``spread`` with small jitter, and the components are given narrow diagonal
    covariances, so the target has ``k_target`` visibly separated peaks and the
    reduction to ``k_reduced`` components is actually visible.

    A thin wrapper over the ``demo_line`` / ``demo_circle`` generators of
    ``generators.yaml``; see :mod:`src.generators` to declare other shapes.
    """
    spec = load_generators()["demo_line" if dim == 1 else "demo_circle"]
    spec = replace(spec, region=replace(spec.region, radius=spread))
    return spec.build(k=k_target, dim=dim, seed=seed)


# ---------------------------------------------------------------------------
# Densities from parameter dicts
# ---------------------------------------------------------------------------


def component_densities(params: dict, points: np.ndarray) -> np.ndarray:
    r"""``w_i \mathcal{N}(x; \mu_i, \Sigma_i)`` per component, shape ``(M, n)``.

    ``points`` has shape ``(n, D)``. The weights are used as stored, unnormalised.
    """
    weights = np.asarray(params["weights"], dtype=np.float64)
    means = np.asarray(params["means"], dtype=np.float64)
    covariances = np.asarray(params["covariances"], dtype=np.float64)
    diff = points[None, :, :] - means[:, None, :]
    mahalanobis = np.einsum("mnd,mde,mne->mn", diff, np.linalg.inv(covariances), diff)
    norm = np.sqrt(np.linalg.det(2 * np.pi * covariances))
    return weights[:, None] * np.exp(-0.5 * mahalanobis) / norm[:, None]


def mixture_density(params: dict, points: np.ndarray) -> np.ndarray:
    r"""``\sum_i w_i \mathcal{N}(x; \mu_i, \Sigma_i)`` at ``points`` of shape ``(n, D)``."""
    return component_densities(params, points).sum(0)


def plot_bounds(params: dict, pad: float = 3.0) -> list[tuple[float, float]]:
    r"""Per-dimension ``(min, max)`` covering ``\mu_i \pm`` ``pad`` standard deviations."""
    means = np.asarray(params["means"], dtype=np.float64)
    stds = np.sqrt(
        np.clip(
            np.diagonal(np.asarray(params["covariances"]), axis1=-2, axis2=-1), 0, None
        )
    )
    lo = (means - pad * stds).min(0)
    hi = (means + pad * stds).max(0)
    return list(zip(lo.tolist(), hi.tolist(), strict=True))


def _grid_2d(bounds, n_grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(grid_x, grid_y, points)`` over the 2-D ``bounds``."""
    xs = np.linspace(*bounds[0], n_grid)
    ys = np.linspace(*bounds[1], n_grid)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return grid_x, grid_y, np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)


def _contour_legend(
    ax,
    target: dict,
    reduced: dict,
    *,
    target_label: str = TARGET_LABEL,
    reduced_label: str = REDUCED_LABEL,
    components_label: str = COMPONENTS_LABEL,
) -> None:
    """A legend below ``ax`` from proxy handles (``contour`` produces none itself)."""
    handles = [
        Line2D(
            [0],
            [0],
            color=plt.get_cmap("Blues")(0.7),
            label=fill(target_label, k=len(target["weights"])),
        ),
        Line2D(
            [0],
            [0],
            color=plt.get_cmap("Reds")(0.7),
            ls="--",
            label=fill(reduced_label, k=len(reduced["weights"])),
        ),
        Line2D(
            [0],
            [0],
            color=COMPONENT_COLOR,
            lw=1.0,
            marker="x",
            label=fill(components_label, sigmas=f"{COMPONENT_SIGMAS:g}"),
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=8,
    )


def _draw_components(ax, params: dict) -> None:
    r"""Each component's ``COMPONENT_SIGMAS``-sigma ellipse, its mean marked.

    Drawn whatever the component's density: a broad component can peak below every
    contour level of its mixture, and the ellipse is then its only trace.
    """
    for weight, mean, covariance in zip(
        params["weights"], params["means"], params["covariances"], strict=True
    ):
        if weight < MIN_DRAWN_WEIGHT:
            continue
        values, vectors = np.linalg.eigh(np.asarray(covariance))
        width, height = 2 * COMPONENT_SIGMAS * np.sqrt(values[::-1])
        ax.add_patch(
            Ellipse(
                mean,
                width,
                height,
                angle=np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1])),
                fill=False,
                color=COMPONENT_COLOR,
                lw=1.0,
                zorder=3,
            )
        )
        ax.scatter(*mean, marker="x", color=COMPONENT_COLOR, zorder=3)


def _draw_contours(ax, target: dict, reduced: dict, bounds, n_grid: int) -> None:
    """Target and reduced contours on one 2-D axis, over the target's ``bounds``.

    Each reduced component is also drawn by its ellipse (:func:`_draw_components`).
    """
    grid_x, grid_y, points = _grid_2d(bounds, n_grid)
    for params, cmap, style in ((target, "Blues", "-"), (reduced, "Reds", "--")):
        ax.contour(
            grid_x,
            grid_y,
            mixture_density(params, points).reshape(grid_x.shape),
            levels=8,
            cmap=cmap,
            linestyles=style,
        )
    _draw_components(ax, reduced)
    ax.set(xlim=bounds[0], ylim=bounds[1], xlabel="$x_1$", ylabel="$x_2$")
    ax.set_aspect("equal")


def draw_density(  # noqa: PLR0913
    ax,
    target: dict,
    reduced: dict,
    bounds,
    n_grid: int = 400,
    *,
    target_label: str = TARGET_LABEL,
    reduced_label: str = REDUCED_LABEL,
    components_label: str = COMPONENTS_LABEL,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    """Target against one reduced mixture on ``ax``, with its legend.

    1-D: the target filled grey, the reduced density in blue with its components
    dotted. 2-D: target (blue) and reduced (red dashed) contours, each reduced
    component's ellipse and mean marked. The one look of every target-against-reduced
    panel, including :func:`src.reduction_plots.plot_densities`.

    The legend entries take :data:`TARGET_LABEL`'s placeholders; ``components_label``
    is 2-D only. ``xlabel`` / ``ylabel`` default to ``$x$`` / ``Density`` in 1-D and
    ``$x_1$`` / ``$x_2$`` in 2-D.
    """
    if len(bounds) == 2:
        _draw_contours(ax, target, reduced, bounds, n_grid // 2)
        _contour_legend(
            ax,
            target,
            reduced,
            target_label=target_label,
            reduced_label=reduced_label,
            components_label=components_label,
        )
        ax.set(
            xlabel="$x_1$" if xlabel is None else xlabel,
            ylabel="$x_2$" if ylabel is None else ylabel,
        )
        return
    xs = np.linspace(*bounds[0], n_grid)
    ax.fill_between(
        xs,
        mixture_density(target, xs[:, None]),
        color=TARGET_COLOR,
        label=fill(target_label, k=len(target["weights"])),
    )
    ax.plot(
        xs,
        mixture_density(reduced, xs[:, None]),
        color=REDUCED_COLOR,
        lw=2.0,
        label=fill(reduced_label, k=len(reduced["weights"])),
    )
    for component in component_densities(reduced, xs[:, None]):
        ax.plot(xs, component, color=REDUCED_COLOR, lw=0.8, ls=":")
    ax.set(
        xlabel="$x$" if xlabel is None else xlabel,
        ylabel="Density" if ylabel is None else ylabel,
        xlim=bounds[0],
    )
    ax.set_ylim(bottom=0)
    ax.legend()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_reduction(
    target: dict,
    reduced: dict,
    *,
    title: str = "",
    n_grid: int = 400,
    xlabel: str | None = None,
    ylabel: str | None = None,
):
    """Target against reduced density (1-D curve / 2-D contours), as :func:`draw_density`.

    The divergence curve is its own figure, :func:`plot_divergence_history`. Returns the
    ``Figure``.
    """
    dim = len(target["means"][0])
    if dim not in (1, 2):
        raise ValueError(f"plot_reduction supports dim 1 or 2, got {dim}")
    fig, ax = plt.subplots(figsize=(6, 4.4 if dim == 2 else 4))
    draw_density(
        ax, target, reduced, plot_bounds(target), n_grid, xlabel=xlabel, ylabel=ylabel
    )
    fig.suptitle(title, wrap=True)
    fig.tight_layout()
    return fig


def plot_divergence_history(
    divergence: Sequence[float],
    *,
    marked_steps: Sequence[int] = (),
    loss_label: str | None = None,
    title: str = "",
    xlabel: str = "Step",
    ylabel: str = "Divergence",
):
    """One start's divergence over its steps, on a log axis.

    Titled ``"<loss_label> divergence"`` and labelled as the SLSQP comparison's
    histories. ``marked_steps`` draws a dotted line at each of those steps: pass the
    steps :func:`plot_reduction_evolution` shows (:func:`evolution_steps`) to tie the two
    figures together. Returns the ``Figure``.
    """
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(divergence)
    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        yscale="log",
        title="Divergence" if loss_label is None else f"{loss_label} divergence",
    )
    readable_log_axis(ax.yaxis)
    # A solve of a few steps would otherwise be ticked at half steps.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    for step in marked_steps:
        ax.axvline(step, color="0.6", lw=0.8, ls=":")
    fig.suptitle(title, wrap=True)
    fig.tight_layout()
    return fig


def evolution_steps(steps_run: int, n: int = 5) -> list[int]:
    """Up to ``n`` log-spaced iterations in ``[0, steps_run)``, the first and last always.

    A solve moves fastest early, so the snapshots are denser near the start.
    """
    last = steps_run - 1
    raw = np.geomspace(1, last + 1, n) - 1
    return sorted({0, last} | {int(round(v)) for v in raw})


def plot_reduction_evolution(  # noqa: PLR0913
    target: dict,
    snapshots: Mapping[int, dict],
    divergence: Sequence[float],
    *,
    n_panels: int = 5,
    steps: Sequence[int] | None = None,
    ymax: float | None = None,
    loss_label: str | None = None,
    title: str = "",
    n_grid: int = 400,
    xlabel: str | None = None,
    ylabel: str | None = None,
    show_overlap: bool = False,
    overlap_scale: float = 0.9,
) -> plt.Figure:
    r"""How the reduced density moves over one start's iterations (1-D or 2-D).

    ``snapshots`` maps each step of one start to its mixture, ``divergence`` is that
    start's curve, one value per step -- a ``.path.parquet`` of ``src.run_slsqp``
    holds both. ``steps`` picks the panels, :func:`evolution_steps` by default, and the
    last panel is titled the solution; each is titled with its step and divergence. The
    curve itself is its own figure, :func:`plot_divergence_history`. Each panel shows:

    * 1-D: the target ``p`` (grey fill) and the reduced ``q`` (blue line) with its
      components dotted, every panel on one density axis tall enough for the target and
      every shown iterate, or up to ``ymax`` to put two figures on one scale.
      ``show_overlap`` adds the integrand ``p(x) q(x)`` (orange fill) of the cross term
      ``\int p q`` both divergences reward. It is rescaled to ``overlap_scale`` of each
      panel's height, so only its shape is meaningful: its size cannot be compared
      between panels;
    * 2-D: target (blue) and reduced (red dashed) contours, each reduced component's
      ellipse and mean marked, all panels over the target's window.

    ``xlabel`` / ``ylabel`` label every panel and default to ``$x$`` / ``Density`` in 1-D
    and ``$x_1$`` / ``$x_2$`` in 2-D.
    """
    dim = len(target["means"][0])
    if dim not in (1, 2):
        raise ValueError(f"plot_reduction_evolution supports dim 1 or 2, got {dim}")
    if steps is None:
        steps = evolution_steps(len(divergence), n_panels)
    steps = [step for step in steps if step in snapshots]
    if not steps:
        raise ValueError("no snapshot at any step of `divergence`.")
    if xlabel is None:
        xlabel = "$x$" if dim == 1 else "$x_1$"
    if ylabel is None:
        ylabel = "Density" if dim == 1 else "$x_2$"

    bounds = plot_bounds(target)
    fig, axes = plt.subplots(
        1,
        len(steps),
        figsize=(3.1 * len(steps), 3.6 if dim == 1 else 4.0),
        squeeze=False,
    )
    if dim == 1:
        xs = np.linspace(*bounds[0], n_grid)
        p_curve = mixture_density(target, xs[:, None])
        q_curves = {
            step: mixture_density(snapshots[step], xs[:, None]) for step in steps
        }
        if ymax is None:
            ymax = 1.1 * max(p_curve.max(), *(q.max() for q in q_curves.values()))

    for ax, step in zip(axes[0], steps, strict=True):
        params = snapshots[step]
        name = f"Solution, step {step}" if step == steps[-1] else f"Step {step}"
        ax.set_title(
            f"{name}\n{loss_label or '$D$'} = {divergence[step]:.3g}", fontsize=10
        )
        if dim == 2:
            _draw_contours(ax, target, params, bounds, n_grid // 4)
        else:
            q_curve = q_curves[step]
            ax.fill_between(
                xs, p_curve, color=TARGET_COLOR, label="target $p$", zorder=1
            )
            if show_overlap:
                overlap = p_curve * q_curve
                peak = overlap.max()
                if peak > 0:
                    overlap = overlap / peak * p_curve.max() * overlap_scale
                ax.fill_between(
                    xs,
                    overlap,
                    color=OVERLAP_COLOR,
                    alpha=0.45,
                    label=r"overlap $p\,q$",
                    zorder=2,
                )
            ax.plot(
                xs, q_curve, color=REDUCED_COLOR, lw=2.0, label="reduced $q$", zorder=3
            )
            for component in component_densities(params, xs[:, None]):
                ax.plot(xs, component, color=REDUCED_COLOR, lw=0.8, ls=":", zorder=3)
            ax.set_xlim(*bounds[0])
            ax.set_ylim(0, ymax)
        ax.set(xlabel=xlabel, ylabel=ylabel)
    if dim == 2:
        _contour_legend(axes[0, 0], target, snapshots[steps[0]])
    else:
        axes[0, 0].legend(fontsize=8, loc="best", framealpha=0.9)

    fig.suptitle(title, wrap=True)
    fig.tight_layout()
    return fig


def plot_reduced_shapes(
    target: dict,
    reduced: Mapping[str, dict],
    *,
    title: str = "",
    n_grid: int = 400,
):
    """Several reductions of one target side by side, labelled by the mapping's keys.

    1-D overlays every reduced density on one axis over the target; 2-D draws one
    contour panel per reduction.
    """
    dim = len(target["means"][0])
    bounds = plot_bounds(target)
    if dim == 1:
        xs = np.linspace(*bounds[0], n_grid)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.fill_between(
            xs,
            mixture_density(target, xs[:, None]),
            color=TARGET_COLOR,
            label=f"target (K={len(target['weights'])})",
        )
        for index, (label, params) in enumerate(reduced.items()):
            # Every second curve dashed, so coinciding solutions stay visible.
            ax.plot(
                xs,
                mixture_density(params, xs[:, None]),
                lw=2.0,
                ls="-" if index % 2 == 0 else "--",
                color=f"C{index}",
                label=label,
            )
        ax.set(xlabel="$x$", ylabel="Density", xlim=bounds[0])
        ax.set_ylim(bottom=0)
        ax.legend()
    elif dim == 2:
        fig, axes = plt.subplots(
            1, len(reduced), figsize=(4.5 * len(reduced), 4.2), squeeze=False
        )
        for ax, (label, params) in zip(axes[0], reduced.items(), strict=True):
            _draw_contours(ax, target, params, bounds, n_grid // 2)
            ax.set_title(label)
        _contour_legend(axes[0, 0], target, next(iter(reduced.values())))
    else:
        raise ValueError(f"plot_reduced_shapes supports dim 1 or 2, got {dim}")

    fig.suptitle(title, wrap=True)
    fig.tight_layout()
    return fig
