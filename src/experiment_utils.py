"""Shared utilities for running and plotting training experiments."""

from collections.abc import Callable

import numpy as np
import matplotlib.pyplot as plt

from gmtorch._gaussian_mixture import GaussianMixture
from gm_analysis import (
    compute_divergence,
    first_moment_violation_hard,
    first_moment_violation_soft,
    second_moment_violation_hard,
    second_moment_violation_soft,
    weight_positivity_violation_hard,
    weight_positivity_violation_soft,
    weight_sum_violation_hard,
    weight_sum_violation_soft,
)
from training import TrainingConfig, TrainingHistory, extract_gm_params, run_training

# ---------------------------------------------------------------------------
# Display-name registries
# ---------------------------------------------------------------------------

_LOSS_FN_DISPLAY_NAMES: dict[str, str] = {
    "l2_divergence": "L2 (ISE)",
    "cs_divergence": "Cauchy-Schwarz",
    "jr2_divergence": "Jeffrey-Renyi 2",
    "tb2_divergence": "Total Bregman 2",
}

# Default y-axis labels for constraint violation plots.
# Hard constraints store the sum of positive (violated) constraint values;
# soft constraints store the raw penalty value.
_CONSTRAINT_YLABEL_DEFAULTS: dict[str, str] = {
    "sum_one": "Weight-sum deviation",
    "positive": "Positivity violation",
    "first_moment": "First-moment mismatch",
    "second_moment": "Second-moment mismatch",
}


def _loss_fn_label(loss_fn: Callable) -> str:
    return _LOSS_FN_DISPLAY_NAMES.get(loss_fn.__name__, loss_fn.__name__)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------


def average_histories(runs: list[TrainingHistory]) -> TrainingHistory:
    """Collect per-run parameter histories without averaging.

    Each run contributes one entry to ``all_param_histories`` so all
    initialisations are preserved for post-hoc analysis.
    """
    return TrainingHistory(
        all_param_histories=[run.all_param_histories[0] for run in runs],
        hard_constraint_names=runs[0].hard_constraint_names,
        soft_constraint_names=runs[0].soft_constraint_names,
    )


def run_grid(
    dims: list[int],
    loss_fns: list[Callable],
    make_config: Callable[[int], TrainingConfig],
    k_target: int = 5,
    k_pred: int = 2,
    n_inits: int = 10,
    seed: int = 0,
) -> dict[tuple[int, str], TrainingHistory]:
    """Run training over every (dim, loss_fn) pair and average across random initialisations.

    Parameters
    ----------
    make_config
        Called with the current ``dim`` and returns the ``TrainingConfig`` for that run.
        Use this to set constraints that depend on dimensionality (e.g. ``first_moment_match_hard(dim)``).
    """
    results: dict[tuple[int, str], TrainingHistory] = {}
    for dim in dims:
        target_gm = GaussianMixture.random(n_components=k_target, dim=dim, seed=seed)
        target_params = extract_gm_params(target_gm)
        for loss_fn in loss_fns:
            print(f"  dim={dim}, loss={loss_fn.__name__}")
            runs = [
                run_training(
                    GaussianMixture.random(n_components=k_pred, dim=dim),
                    target_gm,
                    loss_fn,
                    make_config(dim),
                )
                for _ in range(n_inits)
            ]
            history = average_histories(runs)
            history.target_params = target_params
            results[(dim, loss_fn.__name__)] = history
    return results


# ---------------------------------------------------------------------------
# Violation functions keyed by constraint name
# ---------------------------------------------------------------------------

# Maps constraint name → (hard_fn, soft_fn) where each fn(pred_params, target_params) → float.
_VIOLATION_FNS: dict[str, tuple] = {
    "sum_one":      (weight_sum_violation_hard,        weight_sum_violation_soft),
    "positive":     (weight_positivity_violation_hard, weight_positivity_violation_soft),
    "first_moment": (first_moment_violation_hard,      first_moment_violation_soft),
    "second_moment":(second_moment_violation_hard,     second_moment_violation_soft),
}


def _compute_divergence_history(history: TrainingHistory, loss_fn: Callable) -> list[float]:
    """Average divergence across runs, one value per step."""
    runs = history.all_param_histories
    target = history.target_params
    divs = np.array([
        [compute_divergence(step, target, loss_fn) for step in run]
        for run in runs
    ])
    return divs.mean(axis=0).tolist()


def _compute_violation_history(history: TrainingHistory, constraint_name: str) -> list[float]:
    """Average violation across runs, one value per step.

    Uses the hard violation function for hard constraints and the soft
    violation function for soft constraints, matching the exact scalar
    that ``_record_violations`` used to record.
    """
    is_hard = constraint_name in history.hard_constraint_names
    fns = _VIOLATION_FNS.get(constraint_name)
    if fns is None or history.target_params is None:
        return []
    fn = fns[0] if is_hard else fns[1]
    target = history.target_params
    runs = history.all_param_histories
    violations = np.array([
        [fn(step, target) for step in run]
        for run in runs
    ])
    return violations.mean(axis=0).tolist()


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def plot_loss_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[Callable],
    title: str,
    output_path: str,
) -> None:
    """Plot divergence curves in a (dims x loss_fns) grid."""
    fig, axes = plt.subplots(
        len(dims), len(loss_fns),
        figsize=(5 * len(loss_fns), 4 * len(dims)),
        squeeze=False,
    )
    for row, dim in enumerate(dims):
        for col, loss_fn in enumerate(loss_fns):
            ax = axes[row, col]
            history = results[(dim, loss_fn.__name__)]
            divergences = _compute_divergence_history(history, loss_fn)
            ax.plot(divergences, label="Divergence")
            ax.legend(fontsize=8)
            ax.set_title(f"{_loss_fn_label(loss_fn)}, $d={dim}$")
            ax.set_xlabel("Training step")
            ax.set_ylabel("Loss")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)


def plot_constraint_violation_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[Callable],
    constraint_name: str,
    ylabel: str,
    title: str,
    output_path: str,
) -> None:
    """Plot a single constraint's violation over training steps in a (dims x loss_fns) grid.

    For hard constraints the value is the sum of positive (violated) constraint values.
    For soft constraints it is the raw penalty value.
    """
    fig, axes = plt.subplots(
        len(dims), len(loss_fns),
        figsize=(5 * len(loss_fns), 4 * len(dims)),
        squeeze=False,
    )
    for row, dim in enumerate(dims):
        for col, loss_fn in enumerate(loss_fns):
            ax = axes[row, col]
            history = results[(dim, loss_fn.__name__)]
            violations = _compute_violation_history(history, constraint_name)
            ax.plot(violations)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
            ax.set_title(f"{_loss_fn_label(loss_fn)}, $d={dim}$")
            ax.set_xlabel("Training step")
            ax.set_ylabel(ylabel)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)


def plot_all_constraints_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[Callable],
    title_prefix: str,
    output_prefix: str,
    ylabels: dict[str, str] | None = None,
) -> None:
    """Convenience wrapper: call ``plot_constraint_violation_grid`` for every tracked constraint."""
    sample_history = next(iter(results.values()))
    all_names = sample_history.hard_constraint_names + sample_history.soft_constraint_names
    for name in all_names:
        ylabel = (ylabels or {}).get(name) or _CONSTRAINT_YLABEL_DEFAULTS.get(name, name)
        plot_constraint_violation_grid(
            results=results,
            dims=dims,
            loss_fns=loss_fns,
            constraint_name=name,
            ylabel=ylabel,
            title=f"{title_prefix}: {ylabel.lower()}",
            output_path=f"{output_prefix}_{name}.png",
        )
