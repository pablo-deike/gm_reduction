"""Shared utilities for running and plotting training experiments."""

from collections.abc import Callable

import numpy as np
import matplotlib.pyplot as plt

from gmtorch._gaussian_mixture import GaussianMixture
from src.training import TrainingConfig, TrainingHistory, extract_gm_params, run_training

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
    """Average per-step metrics across multiple training runs.

    Scalar histories (divergence, loss, violations) are averaged element-wise.
    ``all_final_params`` is collected as-is from every run so no information
    is lost — callers get one param dict per initialisation.
    """
    names = list(runs[0].constraint_violations)
    return TrainingHistory(
        divergence=np.mean([r.divergence for r in runs], axis=0).tolist(),
        augmented_loss=np.mean([r.augmented_loss for r in runs], axis=0).tolist(),
        constraint_violations={
            name: np.mean([r.constraint_violations[name] for r in runs], axis=0).tolist()
            for name in names
        },
        all_final_params=[p for r in runs for p in r.all_final_params],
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
# Plotting helpers
# ---------------------------------------------------------------------------


def plot_loss_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[Callable],
    title: str,
    output_path: str,
) -> None:
    """Plot divergence and augmented loss curves in a (dims x loss_fns) grid."""
    fig, axes = plt.subplots(
        len(dims), len(loss_fns),
        figsize=(max(5 * len(loss_fns), 8), 4 * len(dims)),
        squeeze=False,
    )
    for row, dim in enumerate(dims):
        for col, loss_fn in enumerate(loss_fns):
            ax = axes[row, col]
            history = results[(dim, loss_fn.__name__)]
            ax.plot(history.divergence, label="Divergence")
            # ax.plot(history.augmented_loss, label="Augmented objective", linestyle="--")
            ax.legend(fontsize=8)
            ax.set_title(f"{_loss_fn_label(loss_fn)}, $d={dim}$")
            ax.set_xlabel("Training step")
            ax.set_ylabel("Loss")
    fig.suptitle(title, fontsize=13, wrap=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)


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
        figsize=(max(5 * len(loss_fns), 8), 4 * len(dims)),
        squeeze=False,
    )
    for row, dim in enumerate(dims):
        for col, loss_fn in enumerate(loss_fns):
            ax = axes[row, col]
            history = results[(dim, loss_fn.__name__)]
            violations = history.constraint_violations.get(constraint_name, [])
            ax.plot(violations)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
            ax.set_title(f"{_loss_fn_label(loss_fn)}, $d={dim}$")
            ax.set_xlabel("Training step")
            ax.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=13, wrap=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)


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
    for name in sample_history.constraint_violations:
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
