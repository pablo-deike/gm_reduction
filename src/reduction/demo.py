"""Notebook-facing helpers for comparing the classical reduction algorithms.

The counterpart of :mod:`src.toy` for :mod:`src.reduction`: it keeps
``notebooks/gmrc_cowa_reduction.ipynb`` thin by holding the logic here, where it is
diffable and reviewable. Same demo target builder (:func:`src.toy.make_demo_target`)
and same plotting conventions, so a GMRC/COWA reduction can be eyeballed against a
gradient-based one from ``src/toy.py`` without adjusting for presentation.

Where ``src.toy`` shows *one* reduction evolving over training steps, this module
shows *three finished* reductions side by side — Runnalls alone, COWA, and GMRC — since
the classical algorithms are not iterative in a way that produces a per-step curve.
"""

import matplotlib.pyplot as plt
import torch


from src.reduction._params import mixture_params, to_mixture
from src.reduction.cowa import cowa
from src.reduction.gmrc import gmrc
from src.reduction.greedy import runnalls_reduce
from src.reduction.ise import nise
from src.toy import _density_1d, _plot_bounds, make_demo_target


def compare_reductions(
    *,
    dim: int = 1,
    k_target: int = 6,
    k_reduced: int = 2,
    spread: float = 4.0,
    seed: int = 0,
) -> dict:
    """Reduce one multimodal target with Runnalls, COWA and GMRC.

    Runnalls is included as the floor: it is GMRC's own initialisation, so the gap
    between it and GMRC is exactly what stages 2-3 buy.

    Returns
    -------
    dict
        ``{"target": GaussianMixture, "reduced": {name: GaussianMixture},
        "nise": {name: float}, "cowa_history": list[float]}``.
    """
    target = make_demo_target(k_target=k_target, dim=dim, spread=spread, seed=seed)

    runnalls = to_mixture(*runnalls_reduce(*mixture_params(target), k_reduced))
    cowa_gm, cowa_history = cowa(target, k_reduced)
    gmrc_gm, _ = gmrc(target, k_reduced)

    reduced = {"Runnalls": runnalls, "COWA": cowa_gm, "GMRC": gmrc_gm}
    return {
        "target": target,
        "reduced": reduced,
        "nise": {name: float(nise(target, gm)) for name, gm in reduced.items()},
        "cowa_history": cowa_history,
    }


def plot_comparison(result: dict, *, n_grid: int = 400):
    """Draw target-vs-reduced densities, one panel per algorithm.

    Returns the matplotlib ``Figure``. Supports 1-D and 2-D targets, matching
    :func:`src.toy.plot_reduction`.
    """
    target = result["target"]
    if target.dim not in (1, 2):
        msg = f"plot_comparison supports dim 1 or 2, got {target.dim}"
        raise ValueError(msg)

    reduced = result["reduced"]
    fig, axes = plt.subplots(
        1, len(reduced), figsize=(5 * len(reduced), 4), squeeze=False
    )
    bounds = _plot_bounds(target)

    for ax, (name, gm) in zip(axes[0], reduced.items(), strict=True):
        if target.dim == 1:
            xs = torch.linspace(bounds[0][0], bounds[0][1], n_grid)
            ax.plot(
                xs, _density_1d(target, xs), label=f"target (K={target.n_components})"
            )
            ax.plot(
                xs,
                _density_1d(gm, xs),
                "--",
                label=f"reduced (K={gm.n_components})",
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
                grid_x,
                grid_y,
                reduced_density,
                levels=8,
                cmap="Reds",
                linestyles="--",
            )
            ax.set_xlabel("$x_1$")
            ax.set_ylabel("$x_2$")
            ax.set_aspect("equal")
        ax.set_title(f"{name} — NISE {result['nise'][name]:.2e}")

    fig.tight_layout()
    return fig


def plot_cowa_history(result: dict, ax=None):
    """Plot COWA's ISE after each outer iteration.

    The curve *rises*: every iteration removes one component, and a coarser mixture
    can only approximate the target worse. It shows the price of each merge, which is
    what COWA's error bound ``epsilon`` is meant to be read against.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    history = result["cowa_history"]
    components = range(
        result["target"].n_components - 1,
        result["target"].n_components - 1 - len(history),
        -1,
    )
    ax.plot(list(components), history, marker="o")
    ax.invert_xaxis()
    ax.set_xlabel("components remaining")
    ax.set_ylabel("$J_S$ (ISE)")
    ax.set_title("COWA: cost of each merge")
    return ax.figure
