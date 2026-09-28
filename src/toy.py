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
>>> target, reduced, history = toy_reduction(dim=1, k_target=5, k_reduced=2)
>>> plot_reduction(target, reduced)              # doctest: +SKIP
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.divergences import cs_divergence, jr2_divergence, l2_divergence
from gmtorch.optimizer import sum_to_one_hard, weights_positive_hard

from src import plot_style  # noqa: F401  (registers the thesis font on import)
from src.generators import load_generators
from src.training import (
    TrainingConfig,
    TrainingHistory,
    extract_gm_params,
    run_training,
    run_training_without_roll,
)

# Notebook reduction caches live here (plain JSON, regenerable) so re-opening a
# notebook doesn't re-run every training. Created on demand.
CHECKPOINT_DIR = Path("data/notebooks")


def default_snapshot_steps(n_steps: int, n: int = 5) -> list[int]:
    """Log-spaced step indices for evolution snapshots (always includes step 0).

    Reductions move fastest early, so the snapshots are spaced logarithmically
    (denser near the start) rather than uniformly. The final step is not
    included on purpose — the converged shape is drawn from the returned
    ``reduced_gm`` instead (see ``plot_reduction_evolution``).
    """
    if n_steps <= 1:
        return [0]
    raw = np.logspace(0, np.log10(n_steps), num=n)
    steps = sorted({0} | {int(round(v)) - 1 for v in raw})
    return [s for s in steps if 0 <= s < n_steps - 1]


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


def toy_reduction(
    *,
    dim: int = 1,
    k_target: int = 5,
    k_reduced: int = 2,
    loss_fn: Callable = l2_divergence,
    n_steps: int = 50,
    config: TrainingConfig | None = None,
    target_seed: int = 0,
    reduced_seed: int | None = 0,
    spread: float = 4.0,
    snapshot_steps: list[int] | None = None,
    training_with_roll: bool = False,
) -> tuple[GaussianMixture, GaussianMixture, TrainingHistory]:
    """Build a multimodal target GM and reduce it to ``k_reduced`` components.

    Returns ``(target_gm, reduced_gm, history)``. The target is built by
    :func:`make_demo_target` (well-separated peaks, controlled by ``spread``) so
    the reduction is visually meaningful; ``reduced_gm`` is the optimised
    reduced GM (``run_training`` updates it in place). By default the only
    constraints are the always-on hard sum-to-one and weight-positivity; pass a
    custom ``config`` to explore moment constraints.

    ``snapshot_steps`` selects the steps whose reduced-GM parameters are
    recorded into ``history.snapshots`` (for ``plot_reduction_evolution``);
    ``None`` uses :func:`default_snapshot_steps`. A custom ``config`` keeps its
    own ``snapshot_steps`` unless this argument is given explicitly.
    """
    target_gm = make_demo_target(
        k_target=k_target, dim=dim, spread=spread, seed=target_seed
    )
    reduced_gm = GaussianMixture.random(
        n_components=k_reduced, dim=dim, seed=reduced_seed
    )
    if config is None:
        config = TrainingConfig(
            hard_constraints={
                "sum_one": sum_to_one_hard(),
                "positive": weights_positive_hard(k_reduced),
            },
            n_steps=n_steps,
            snapshot_steps=snapshot_steps
            if snapshot_steps is not None
            else default_snapshot_steps(n_steps),
        )
    else:
        config.snapshot_steps = (
            snapshot_steps
            if snapshot_steps is not None
            else default_snapshot_steps(n_steps)
        )
    if training_with_roll is True:
        history = run_training(reduced_gm, target_gm, loss_fn, config)
        return target_gm, reduced_gm, history
    history = run_training_without_roll(reduced_gm, target_gm, loss_fn, config)
    return target_gm, reduced_gm, history


def _gm_from_params(params: dict) -> GaussianMixture:
    """Rebuild a ``GaussianMixture`` from a stored parameter dict.

    Weights are renormalised (and clamped non-negative) first: the *final*
    target/reduced weights are only near-feasible after training, and
    ``GaussianMixture``'s constructor validates sum-to-one within ``isclose``
    tolerance. Only safe for converged params — never for mid-training snapshots
    (use :func:`_mixture_density_1d` for those).
    """
    w = np.clip(np.asarray(params["weights"], dtype=np.float64), 0.0, None)
    w = w / w.sum()
    return GaussianMixture(
        n_components=params["n_components"],
        dim=params["dim"],
        weights=torch.tensor(w, dtype=torch.float32),
        means=torch.tensor(params["means"], dtype=torch.float32),
        covariances=torch.tensor(params["covariances"], dtype=torch.float32),
    )


def _history_from_dict(d: dict) -> TrainingHistory:
    return TrainingHistory(
        divergence=d["divergence"],
        normalized_divergence=d.get("normalized_divergence", []),
        mean_mahalanobis=d.get("mean_mahalanobis", []),
        cov_riemannian=d.get("cov_riemannian", []),
        nise=d.get("nise", []),
        augmented_loss=d["augmented_loss"],
        constraint_violations=d.get("constraint_violations", {}),
        all_final_params=d.get("all_final_params", []),
        target_params=d.get("target_params"),
        # JSON object keys are strings; snapshot steps are ints.
        snapshots={int(k): v for k, v in d.get("snapshots", {}).items()},
    )


def save_reduction(
    name: str,
    target_gm: GaussianMixture,
    reduced_gm: GaussianMixture,
    history: TrainingHistory,
) -> Path:
    """Cache a single reduction as plain JSON under ``data/notebooks/<name>.json``.

    Stores only pure data (GM parameter lists + the history's lists/dicts), so
    it survives refactors — unlike pickling the live objects.
    """
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / f"{name}.json"
    payload = {
        "target": extract_gm_params(target_gm),
        "reduced": extract_gm_params(reduced_gm),
        "history": {
            "divergence": history.divergence,
            "normalized_divergence": history.normalized_divergence,
            "mean_mahalanobis": history.mean_mahalanobis,
            "cov_riemannian": history.cov_riemannian,
            "nise": history.nise,
            "augmented_loss": history.augmented_loss,
            "constraint_violations": history.constraint_violations,
            "all_final_params": history.all_final_params,
            "target_params": history.target_params,
            "snapshots": history.snapshots,
        },
    }
    path.write_text(json.dumps(payload))
    print(f"Saved reduction to {path}")
    return path


def load_reduction(
    name: str,
) -> tuple[GaussianMixture, GaussianMixture, TrainingHistory]:
    """Load a reduction cached by :func:`save_reduction`."""
    payload = json.loads((CHECKPOINT_DIR / f"{name}.json").read_text())
    return (
        _gm_from_params(payload["target"]),
        _gm_from_params(payload["reduced"]),
        _history_from_dict(payload["history"]),
    )


def cached_toy_reduction(
    name: str, *, recompute: bool = False, **kwargs
) -> tuple[GaussianMixture, GaussianMixture, TrainingHistory]:
    """:func:`toy_reduction` with a JSON checkpoint in ``data/notebooks/``.

    Returns the cached ``(target, reduced, history)`` if ``data/notebooks/<name>.json``
    exists (and ``recompute`` is false); otherwise runs the reduction and saves
    it. Deleting the file — or passing ``recompute=True`` — forces a re-run.
    """
    path = CHECKPOINT_DIR / f"{name}.json"
    if path.exists() and recompute is False:
        print(f"Loading cached reduction from {path} (recompute=False)")
        return load_reduction(name)
    result = toy_reduction(**kwargs)
    save_reduction(name, *result)
    return result


def _density_1d(gm: GaussianMixture, xs: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return gm.prob(xs.unsqueeze(-1)).detach().cpu().numpy()


def _mixture_density_1d(params: dict, xs: np.ndarray) -> np.ndarray:
    """1-D mixture pdf evaluated straight from a stored parameter dict.

    Used for mid-training snapshots, whose weights are almost never exactly
    positive / normalised — so we deliberately do *not* rebuild a
    ``GaussianMixture`` (its constructor validates the weights and would
    raise). Computing the pdf directly also shows the true, possibly slightly
    infeasible, intermediate shape rather than a re-normalised one.
    """
    w = np.asarray(params["weights"])
    m = np.asarray(params["means"])[:, 0]
    var = np.asarray(params["covariances"])[:, 0, 0]
    comp = (
        w[:, None]
        * np.exp(-0.5 * (xs[None, :] - m[:, None]) ** 2 / var[:, None])
        / np.sqrt(2 * np.pi * var[:, None])
    )
    return comp.sum(0)


def _contour_legend(
    target_gm: GaussianMixture, reduced_gm: GaussianMixture
) -> list[Line2D]:
    """Proxy handles for a contour legend (``contour`` produces none itself)."""
    blue = plt.get_cmap("Blues")(0.7)
    red = plt.get_cmap("Reds")(0.7)
    return [
        Line2D([0], [0], color=blue, label=f"target (K={target_gm.n_components})"),
        Line2D(
            [0],
            [0],
            color=red,
            ls="--",
            label=f"reduced (K={reduced_gm.n_components})",
        ),
    ]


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
        dens_ax.plot(
            xs,
            _density_1d(target_gm, xs),
            label="target (K=%d)" % target_gm.n_components,
        )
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
        dens_ax.set_aspect("equal")
        dens_ax.legend(
            handles=_contour_legend(target_gm, reduced_gm), loc="upper right"
        )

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


def plot_reduction_evolution(
    target_gm: GaussianMixture,
    history: TrainingHistory,
    *,
    reduced_gm: GaussianMixture | None = None,
    n_grid: int = 400,
    overlap_scale: float = 0.9,
):
    """Pointwise view of how the reduced density evolves during training (1-D).

    Mirrors ``notebooks/information_reduction.ipynb`` but is driven by the real
    ``gmtorch`` reduction pipeline. Each top panel is one recorded snapshot from
    ``history.snapshots`` and shows:

    * target ``p`` (grey fill),
    * reduced ``q`` at that step (coloured line),
    * the **overlap integrand** ``p(x) q(x)`` (orange fill) — its area is the
      shared mass rewarded by the divergence; watch it grow as ``q`` spreads to
      cover ``p``. It is rescaled to ``overlap_scale`` of the panel height for
      visibility (the raw integrand is much smaller than ``p``).

    If ``reduced_gm`` is given, a final "converged" panel is appended. The
    bottom panel is the full divergence curve with the snapshot steps marked.

    Requires ``dim == 1`` and a ``history`` recorded with snapshots (see
    :func:`toy_reduction`). Returns the matplotlib ``Figure``.
    """
    if target_gm.dim != 1:
        raise ValueError(
            f"plot_reduction_evolution supports dim 1 only, got {target_gm.dim}"
        )
    if not history.snapshots:
        raise ValueError(
            "history has no snapshots; call toy_reduction with snapshot_steps "
            "(or its default) so intermediate params are recorded."
        )

    (lo, hi) = _plot_bounds(target_gm)[0]
    xs_t = torch.linspace(lo, hi, n_grid)
    xs = xs_t.numpy()
    p_curve = _density_1d(target_gm, xs_t)

    # (step_label, divergence_value, q_curve) for each panel, in step order.
    panels: list[tuple[str, float, np.ndarray]] = []
    for step in sorted(history.snapshots):
        q_curve = _mixture_density_1d(history.snapshots[step], xs)
        panels.append((f"step {step}", history.divergence[step], q_curve))
    if reduced_gm is not None:
        panels.append(
            ("converged", history.divergence[-1], _density_1d(reduced_gm, xs_t))
        )

    ncols = len(panels)
    fig = plt.figure(figsize=(2.7 * ncols, 6))
    gs = fig.add_gridspec(2, ncols, height_ratios=[3, 2])
    ymax = p_curve.max() * 1.15

    for k, (label, div, q_curve) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        overlap = p_curve * q_curve
        peak = overlap.max()
        overlap_vis = (
            overlap / peak * p_curve.max() * overlap_scale if peak > 0 else overlap
        )
        ax.fill_between(xs, p_curve, color="0.8", label="target $p$", zorder=1)
        ax.fill_between(
            xs,
            overlap_vis,
            color="#ff7f0e",
            alpha=0.45,
            label=r"overlap $p\,q$",
            zorder=2,
        )
        ax.plot(xs, q_curve, color="#1f77b4", lw=2.0, label="reduced $q$", zorder=3)
        ax.set_title(f"{label}\n$D={div:.3g}$", fontsize=10)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, ymax)
        ax.set_yticks([])
        if k == 0:
            ax.legend(fontsize=8, loc="upper left", framealpha=0.9)

    axc = fig.add_subplot(gs[1, :])
    axc.plot(history.divergence, color="#d62728", lw=2)
    axc.set_xlabel("training step")
    axc.set_ylabel("divergence $D$")
    axc.set_title("overlap grows as the divergence falls", fontsize=11)
    for step in sorted(history.snapshots):
        axc.axvline(step, color="0.6", lw=0.8, ls=":")

    fig.tight_layout()
    return fig


# Divergences worth eyeballing side by side; keys double as plot labels.
DIVERGENCES: dict[str, Callable] = {
    "L2": l2_divergence,
    "CS": cs_divergence,
    "JR2": jr2_divergence,
}


def compare_divergences(
    *,
    dim: int = 1,
    k_target: int = 5,
    k_reduced: int = 2,
    loss_fns: dict[str, Callable] | None = None,
    n_steps: int = 50,
    n_grid: int = 400,
    cache: str | None = None,
    recompute: bool = False,
    **toy_kwargs,
) -> tuple[dict[str, tuple[GaussianMixture, GaussianMixture, TrainingHistory]], object]:
    """Reduce the *same* target under several divergences and compare shapes.

    Runs :func:`toy_reduction` once per entry in ``loss_fns`` (default
    :data:`DIVERGENCES`) — same seeds, so the target is identical across runs —
    and overlays the resulting reduced densities so the effect of the divergence
    on the reduced shape is visible. 1-D draws all reductions on one axis over
    the target; 2-D draws one contour panel per divergence.

    If ``cache`` is given, each run is checkpointed to
    ``data/notebooks/<cache>_<name>.json`` (see :func:`cached_toy_reduction`), so
    re-running the cell reloads instead of retraining; ``recompute=True`` forces
    a refresh.

    Returns ``(results, fig)`` where ``results[name] = (target, reduced,
    history)``. Extra keyword arguments are forwarded to ``toy_reduction``.
    """
    loss_fns = loss_fns or DIVERGENCES

    def _run(name: str, fn: Callable):
        kwargs = dict(
            dim=dim,
            k_target=k_target,
            k_reduced=k_reduced,
            loss_fn=fn,
            n_steps=n_steps,
            **toy_kwargs,
        )
        if cache is None:
            return toy_reduction(**kwargs)
        return cached_toy_reduction(f"{cache}_{name}", recompute=recompute, **kwargs)

    results = {name: _run(name, fn) for name, fn in loss_fns.items()}
    target_gm = next(iter(results.values()))[0]
    colors = plt.get_cmap("tab10").colors

    if dim == 1:
        (lo, hi) = _plot_bounds(target_gm)[0]
        xs = torch.linspace(lo, hi, n_grid)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.fill_between(
            xs.numpy(),
            _density_1d(target_gm, xs),
            color="0.8",
            label=f"target (K={target_gm.n_components})",
            zorder=1,
        )
        for i, (name, (_, reduced, _)) in enumerate(results.items()):
            ax.plot(
                xs.numpy(),
                _density_1d(reduced, xs),
                lw=2.0,
                color=colors[i % 10],
                label=f"{name} (K={reduced.n_components})",
            )
        ax.set_xlabel("x")
        ax.set_ylabel("density")
        ax.set_title("reduced shape by divergence")
        ax.legend()
    elif dim == 2:
        fig, axes = plt.subplots(
            1, len(results), figsize=(4.5 * len(results), 4), squeeze=False
        )
        (lox, hix), (loy, hiy) = _plot_bounds(target_gm)
        xs = torch.linspace(lox, hix, n_grid // 2)
        ys = torch.linspace(loy, hiy, n_grid // 2)
        gx, gy = torch.meshgrid(xs, ys, indexing="xy")
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        with torch.no_grad():
            zt = target_gm.prob(grid).reshape(gx.shape).cpu().numpy()
        for ax, (name, (_, reduced, _)) in zip(axes[0], results.items()):
            with torch.no_grad():
                zr = reduced.prob(grid).reshape(gx.shape).cpu().numpy()
            ax.contour(gx, gy, zt, levels=8, cmap="Blues")
            ax.contour(gx, gy, zr, levels=8, cmap="Reds", linestyles="--")
            ax.set_title(name)
            ax.set_xlabel("$x_1$")
            ax.set_ylabel("$x_2$")
            ax.set_aspect("equal")
            ax.legend(handles=_contour_legend(target_gm, reduced), loc="upper right")
    else:
        raise ValueError(f"compare_divergences supports dim 1 or 2, got {dim}")

    fig.tight_layout()
    return results, fig
