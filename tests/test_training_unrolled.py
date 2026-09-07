"""``run_training_unrolled`` must reproduce Cooper's ``run_training`` step for step.

Both runs start from identical (deterministic) mixtures, so any divergence between
the trajectories is a difference in the optimisation itself, not in the init.
"""

import pytest
import torch

from gmtorch.divergences import l2_divergence
from gmtorch.optimizer import (
    first_moment_match_soft,
    sum_to_one_equality_hard,
    sum_to_one_hard,
    weights_positive_hard,
    weights_positive_soft,
)
from src.training import TrainingConfig, run_training, run_training_unrolled
from tests.utils import make_diagonal_gmm

TOLERANCE = 1e-6


def _make_pair():
    """Return a fresh (prediction, target) pair; training mutates the prediction."""
    target_gm = make_diagonal_gmm(
        weights=[0.4, 0.6], means=[[-1.0], [1.0]], variances=[[0.5], [0.5]]
    )
    prediction_gm = make_diagonal_gmm(
        weights=[0.6, 0.4], means=[[0.0], [0.5]], variances=[[0.5], [0.5]]
    )
    return prediction_gm, target_gm


def _assert_histories_match(reference, unrolled) -> None:
    assert reference.divergence == pytest.approx(unrolled.divergence, abs=TOLERANCE)
    assert reference.augmented_loss == pytest.approx(
        unrolled.augmented_loss, abs=TOLERANCE
    )
    assert (
        reference.constraint_violations.keys() == unrolled.constraint_violations.keys()
    )
    for name, values in reference.constraint_violations.items():
        assert values == pytest.approx(
            unrolled.constraint_violations[name], abs=TOLERANCE
        ), f"constraint {name!r} diverged"
    for key in ("weights", "means", "covariances"):
        torch.testing.assert_close(
            torch.tensor(reference.all_final_params[0][key]),
            torch.tensor(unrolled.all_final_params[0][key]),
            atol=TOLERANCE,
            rtol=TOLERANCE,
            msg=f"final {key} differ",
        )


def _run_both(config_kwargs: dict) -> None:
    prediction_gm, target_gm = _make_pair()
    reference = run_training(
        prediction_gm, target_gm, l2_divergence, TrainingConfig(**config_kwargs)
    )
    prediction_gm, target_gm = _make_pair()
    unrolled = run_training_unrolled(
        prediction_gm, target_gm, l2_divergence, TrainingConfig(**config_kwargs)
    )
    _assert_histories_match(reference, unrolled)


def test_matches_cooper_with_hard_and_soft_constraints() -> None:
    _run_both(
        {
            "hard_constraints": {
                "sum_one": sum_to_one_hard(),
                "positive": weights_positive_hard(k=2),
            },
            "soft_constraints": {"first_moment": first_moment_match_soft(weight=1.0)},
            "n_steps": 200,
            "lr_primal": 1e-2,
        }
    )


def test_matches_cooper_with_equality_constraint() -> None:
    r"""The equality multiplier is the one Cooper does *not* project to \lambda \geq 0."""
    _run_both(
        {
            "hard_constraints": {"sum_one": sum_to_one_equality_hard()},
            "n_steps": 200,
            "lr_primal": 1e-2,
        }
    )


def test_matches_cooper_without_hard_constraints() -> None:
    """With no hard constraints Cooper's primal Lagrangian is just ``f(x).clone()``."""
    _run_both(
        {
            "soft_constraints": {
                "sum_one": weights_positive_soft(weight=1.0),
                "first_moment": first_moment_match_soft(weight=1.0),
            },
            "n_steps": 200,
            "lr_primal": 1e-2,
        }
    )


def test_augmented_lagrangian_is_rejected() -> None:
    prediction_gm, target_gm = _make_pair()
    with pytest.raises(NotImplementedError):
        run_training_unrolled(
            prediction_gm,
            target_gm,
            l2_divergence,
            TrainingConfig(n_steps=1, use_augmented_lagrangian=True),
        )


def test_matches_cooper_when_the_multipliers_drift() -> None:
    """Weights-only hard ``sum_to_one``: the plain Lagrangian drifts *away* from the
    simplex here (feasibility needs the augmented formulation). Pinning that
    trajectory exercises the dual dynamics far harder than a converging run.
    """
    _run_both(
        {
            "hard_constraints": {"sum_one": sum_to_one_hard()},
            "n_steps": 300,
            "lr_primal": 1e-2,
        }
    )
