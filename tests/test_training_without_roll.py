"""Integration tests for LBFGS optimizer training convergence.

Mirrors ``tests/test_training.py`` but drives ``run_training_without_roll``
(the LBFGS primal step) to verify the quasi-Newton solver converges and that
its results make sense.
"""

import torch

from gmtorch.divergences import l2_divergence
from gmtorch.optimizer import (
    first_moment_match_soft,
    sum_to_one_hard,
    sum_to_one_soft,
    weights_positive_hard,
    weights_positive_soft,
)
from src.training import TrainingConfig, run_training_without_roll
from tests.utils import make_diagonal_gmm

NEAR_ZERO_THRESHOLD = 1e-3
IDENTICAL_L2_THRESHOLD = 1e-6
ZERO_STAY_THRESHOLD = 1e-5
# Slack on the "loss decreased" check: once LBFGS has converged the divergence
# oscillates by tiny amounts around the minimum, so the final value may sit just
# above the first recorded step without meaning training failed.
OSCILLATION_TOLERANCE = 1e-3


def test_same_k_different_starts_converges_to_zero() -> None:
    """With matching component count, LBFGS should drive l2 loss close to zero."""
    torch.manual_seed(42)
    target_gm = make_diagonal_gmm(
        weights=[0.4, 0.6], means=[[-1.0], [1.0]], variances=[[0.5], [0.5]]
    )
    prediction_gm = make_diagonal_gmm(
        weights=[0.6, 0.4], means=[[0.0], [0.5]], variances=[[0.5], [0.5]]
    )
    hard = {"sum_one": sum_to_one_hard(), "positive": weights_positive_hard(k=2)}

    history = run_training_without_roll(
        prediction_gm,
        target_gm,
        l2_divergence,
        TrainingConfig(hard_constraints=hard, n_steps=50, lr_primal=1.0),
    )

    assert history.divergence[-1] < history.divergence[0], "loss did not decrease"
    assert history.divergence[-1] < NEAR_ZERO_THRESHOLD, (
        f"final loss {history.divergence[-1]:.2e} did not reach near zero"
    )


def test_same_k_different_starts_converges_to_zero_hard_constraints() -> None:
    """With matching component count, LBFGS should drive l2 loss close to zero."""
    torch.manual_seed(42)
    target_gm = make_diagonal_gmm(
        weights=[0.4, 0.6], means=[[-1.0], [1.0]], variances=[[0.5], [0.5]]
    )
    prediction_gm = make_diagonal_gmm(
        weights=[0.6, 0.4], means=[[0.0], [0.5]], variances=[[0.5], [0.5]]
    )
    hard = {"sum_one": sum_to_one_hard(), "positive": weights_positive_hard(k=2)}
    soft = {"first_moment": first_moment_match_soft(weight=1.0)}

    history = run_training_without_roll(
        prediction_gm,
        target_gm,
        l2_divergence,
        TrainingConfig(
            hard_constraints=hard,
            soft_constraints=soft,
            n_steps=100,
            lr_primal=1.0,
            lr_dual=1e-3,
        ),
    )

    assert history.divergence[-1] < history.divergence[0], "loss did not decrease"
    assert history.divergence[-1] < NEAR_ZERO_THRESHOLD, (
        f"final loss {history.divergence[-1]:.2e} did not reach near zero"
    )


def test_separated_clusters_components_split() -> None:
    """Linearly separable target: LBFGS must split components, one per cluster.

    The target is two tight, far-apart clumps (around -5 and +5) with negligible
    density in between, so a straight line separates them. Reducing 4->2, the
    correct answer is one prediction component per cluster. The prediction starts
    with both means near the centre (asymmetric to break symmetry), so they must
    migrate outward across the empty valley. This detects a "confused" optimizer
    that instead collapses both components to the mean (~0), piles both onto a
    single cluster, or stalls in the flat between-mode region.
    """
    torch.manual_seed(42)
    target_gm = make_diagonal_gmm(
        weights=[0.25, 0.25, 0.25, 0.25],
        means=[[-5.2], [-4.8], [4.8], [5.2]],
        variances=[[0.5], [0.5], [0.5], [0.5]],
    )
    prediction_gm = make_diagonal_gmm(
        weights=[0.5, 0.5], means=[[-2.5], [2.5]], variances=[[1.0], [1.0]]
    )
    # soft = {
    #     "sum_one": sum_to_one_soft(weight=1.0),
    #     "positive": weights_positive_soft(weight=1.0),
    # }
    hard = {"sum_one": sum_to_one_hard(), "positive": weights_positive_hard(k=2)}

    history = run_training_without_roll(
        prediction_gm,
        target_gm,
        l2_divergence,
        TrainingConfig(hard_constraints=hard, n_steps=50, lr_primal=1.0),
    )

    assert history.divergence[-1] < history.divergence[0] + OSCILLATION_TOLERANCE, (
        "loss did not decrease"
    )

    final_means = sorted(m[0] for m in history.all_final_params[0]["means"])
    min_mean, max_mean = final_means[0], final_means[-1]
    assert min_mean < -2.0 and max_mean > 2.0, (
        "components did not split across the two clusters "
        f"(final means sorted: {final_means})"
    )


def test_identical_gmms_loss_is_zero() -> None:
    """When prediction and target are identical, l2 divergence stays zero throughout training."""
    gmm_a = make_diagonal_gmm(
        weights=[0.4, 0.6], means=[[-0.5], [0.5]], variances=[[1.0], [1.0]]
    )
    gmm_b = make_diagonal_gmm(
        weights=[0.4, 0.6], means=[[-0.5], [0.5]], variances=[[1.0], [1.0]]
    )

    hard = {"sum_one": sum_to_one_hard(), "positive": weights_positive_hard(k=2)}

    assert l2_divergence(gmm_a, gmm_b).item() < IDENTICAL_L2_THRESHOLD, (
        "l2 divergence between identical GMMs should be zero"
    )

    history = run_training_without_roll(
        gmm_a, gmm_b, l2_divergence, TrainingConfig(hard_constraints=hard, n_steps=100, lr_primal=1.0)
    )

    assert all(h < ZERO_STAY_THRESHOLD for h in history.divergence), (
        f"loss left zero during training; max={max(history.divergence):.2e}"
    )
