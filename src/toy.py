"""Notebook-facing helpers for single, illustrative GM reductions.

This is the *interactive demo* layer. It exists so the notebooks under
``notebooks/`` stay thin (cells call these functions instead of embedding logic,
which keeps them diffable and reviewable). It runs the same training pipeline as
the batch experiments but serves a different need:

* **one** reduction at a time (not an averaged grid over dims x losses x inits),
* it visualises the **distributions themselves** — target vs. reduced *density*
  as a 1-D curve or 2-D contours — which the batch tooling never does.

Contrast with ``utils.py``, the batch *engine*: that module runs
``run_grid`` sweeps and plots averaged *loss curves*; it has no notion of a single
example or of density plots. Use the manifest + ``src.run`` for real experiments;
use this module to eyeball what a reduction actually looks like.

Example
-------
>>> from src.toy import toy_reduction, plot_reduction
>>> target, reduced, history = toy_reduction(dim=1, k_target=5, k_pred=2)
>>> plot_reduction(target, reduced)              # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.divergences import l2_divergence
from gmtorch.optimizer import sum_to_one_hard, weights_positive_hard

from src.training import TrainingConfig, TrainingHistory, run_training


def toy_reduction(
    *,
    dim: int = 1,
    k_target: int = 5,
    k_pred: int = 2,
    loss_fn: Callable = l2_divergence,
    n_steps: int = 300,
    config: TrainingConfig | None = None,
    target_seed: int = 0,
    pred_seed: int | None = 0,
) -> tuple[GaussianMixture, GaussianMixture, TrainingHistory]:
    """Build a random target GM and reduce it to ``k_pred`` components.

    Returns ``(target_gm, reduced_gm, history)``. ``reduced_gm`` is the
    optimised prediction (``run_training`` updates it in place). By default the
    only constraints are the always-on hard sum-to-one and weight-positivity;
    pass a custom ``config`` to explore moment constraints.
    """
    target_gm = GaussianMixture.random(n_components=k_target, dim=dim, seed=target_seed)
    prediction_gm = GaussianMixture.random(
        n_components=k_pred, dim=dim, seed=pred_seed
    )
    if config is None:
        config = TrainingConfig(
            hard_constraints={
                "sum_one": sum_to_one_hard(),
                "positive": weights_positive_hard(k_pred),
            },
            n_steps=n_steps,
        )
    history = run_training(prediction_gm, target_gm, loss_fn, config)
    return target_gm, prediction_gm, history


def _density_1d(gm: GaussianMixture, xs: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return gm.prob(xs.unsqueeze(-1)).detach().cpu().numpy()


def plot_reduction(
    target_gm: GaussianMixture,
    reduced_gm: GaussianMixture,
    *,
    history: TrainingHistory | None = None,
    n_grid: int = 400,
    ax=None,
):
    """Plot target vs. reduced density (1-D line / 2-D contours).

    If ``history`` is given, also draws the divergence curve in a second panel.
    Returns the matplotlib ``Figure``.
    """
    dim = target_gm.dim
    if dim not in (1, 2):
        raise ValueError(f"plot_reduction supports dim 1 or 2, got {dim}")

    ncols = 2 if history is not None else 1
    if ax is None:
        fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4), squeeze=False)
        axes = axes[0]
    else:
        fig = ax.figure
        axes = [ax]

    dens_ax = axes[0]
    bounds = _plot_bounds(target_gm)
    if dim == 1:
        xs = torch.linspace(bounds[0][0], bounds[0][1], n_grid)
        dens_ax.plot(xs, _density_1d(target_gm, xs), label="target (K=%d)" % target_gm.n_components)
        dens_ax.plot(
            xs,
            _density_1d(reduced_gm, xs),
            "--",
            label="reduced (K=%d)" % reduced_gm.n_components,
        )
        dens_ax.set_xlabel("x")
        dens_ax.set_ylabel("density")
        dens_ax.legend()
    else:
        xs = torch.linspace(bounds[0][0], bounds[0][1], n_grid // 2)
        ys = torch.linspace(bounds[1][0], bounds[1][1], n_grid // 2)
        gx, gy = torch.meshgrid(xs, ys, indexing="xy")
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        with torch.no_grad():
            zt = target_gm.prob(grid).reshape(gx.shape).cpu().numpy()
            zr = reduced_gm.prob(grid).reshape(gx.shape).cpu().numpy()
        dens_ax.contour(gx, gy, zt, levels=8, cmap="Blues")
        dens_ax.contour(gx, gy, zr, levels=8, cmap="Reds", linestyles="--")
        dens_ax.set_xlabel("$x_1$")
        dens_ax.set_ylabel("$x_2$")
        dens_ax.set_title("target (blue) vs reduced (red dashed)")

    if history is not None:
        loss_ax = axes[1]
        loss_ax.plot(history.divergence)
        loss_ax.set_xlabel("training step")
        loss_ax.set_ylabel("divergence")
        loss_ax.set_title("reduction loss")

    fig.tight_layout()
    return fig


def _plot_bounds(gm: GaussianMixture, pad: float = 3.0) -> list[tuple[float, float]]:
    """Per-dimension (min, max) covering the target's components with padding."""
    means = gm.means.detach()
    stds = gm.covariances.detach().diagonal(dim1=-2, dim2=-1).clamp(min=0).sqrt()
    lo = (means - pad * stds).min(dim=0).values
    hi = (means + pad * stds).max(dim=0).values
    return [(float(lo[d]), float(hi[d])) for d in range(gm.dim)]
