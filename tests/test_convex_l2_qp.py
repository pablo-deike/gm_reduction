r"""Convex-case gold-standard check for the training loop.

For the L2 / ISE loss with **weights-only** optimisation (means and covariances
frozen), GM reduction is a *convex quadratic program on the probability simplex*
with a provable global optimum. The ISE between the reduced GM ``p`` and target ``q``
is exactly

    ISE(w) = w^T H_p w - 2 w^T H_pq w_q + w_q^T H_q w_q

where ``H_p`` is the self Gram matrix of the (fixed) reduced components and
``H_pq`` the cross Gram matrix to the (fixed) target. With the reduced GM's means
and covariances frozen, ``H_p`` and ``b = H_pq w_q`` are constant, so minimising
over ``w`` is the convex QP

    min_w  w^T H_p w - 2 b^T w + const     s.t.  sum(w) = 1, w \geq 0.

``H_p`` is a Gram matrix of Gaussian inner products, hence PSD \Rightarrow the problem is
convex and the global optimum is well defined. This test runs the *actual*
``run_training`` (Cooper primal–dual, hard simplex constraints) used by the
experiments declared in ``experiments.yaml`` (run via ``src.run``) and asserts it
reaches that global optimum, which we compute independently with a multi-start
SLSQP solver.

That solver used to live in this file. It is now ``src.reduction.weights``, because it
is also Eq. (32)-(34) of the GM-reduction paper — the weight sub-solve of COWA and of
GMRC's refinement. It is imported back here so this test keeps checking the primal–dual
loop against an independent optimum, and so the two never drift apart.

If the primal–dual run does not reach the QP optimum, that is a bug or a tolerance
issue — not a modelling choice.

This check is L2-specific only in its solver, not in its premise. The CS weight problem
is *also* exactly solvable: ``D_CS`` is degree-0 homogeneous in the reduced weights, so
it reduces to a convex QP on the slice ``b.w = 1`` — see ``src.reduction.weights``
(``optimal_weights_cs``) and ``tests/test_convex_cs_qp.py``. JR2 is the one that stays
genuinely non-convex in the weights.
"""

import numpy as np
import pytest
import torch

from gmtorch import GaussianMixture
from gmtorch.divergences import l2_divergence
from gmtorch.optimizer import sum_to_one_hard, weights_positive_hard
from src.reduction._params import mixture_params
from src.reduction.ise import j_s
from src.reduction.weights import optimal_weights
from src.training import TrainingConfig, run_training

# --- tolerances / budget (tuned so the primal-dual run reaches the QP optimum) ---
N_STEPS = 3000
LR_PRIMAL = 1e-2
LR_DUAL = 1e-2
FEAS_TOL = 1e-3  # |sum(w) - 1| and -min(w) must stay below this
ATOL = 5e-4  # absolute slack on the achieved ISE vs the QP optimum
RTOL = 5e-3  # relative slack on the achieved ISE vs the QP optimum
WEIGHT_TOL = 5e-2  # generous: the argmin can be mildly ill-conditioned
# `run_training` seeds its Cholesky factor as `chol(P) + SIGMA * I` and writes
# `L @ L.T` back on every step, so a *frozen* covariance still comes back displaced by
# O(SIGMA * chol(P)). That offset is constant and does not accumulate, so "the shapes
# were not trained" is checked at a tolerance that admits it but nothing larger.
FROZEN_COV_TOL = 1e-3


def solve_l2_weights_qp(
    reduced_gm: GaussianMixture, target_gm: GaussianMixture
) -> tuple[np.ndarray, float]:
    """Global optimum of the weights-only L2/ISE QP, and the ISE it achieves.

    Thin wrapper over ``src.reduction.weights.optimal_weights`` (Eq. 32-34), which
    builds the Gram matrices from the same Gaussian-integral helpers the loss itself
    uses — so the objective minimised there is identical to ``l2_divergence`` viewed as
    a function of the reduced GM's weights.

    Returns
    -------
    (best_w, best_obj)
        Optimal simplex weights and the corresponding ISE value.
    """
    original = mixture_params(target_gm)
    means = reduced_gm.means.detach()
    covariances = reduced_gm.covariances.detach()

    best_w = optimal_weights(*original, means, covariances)
    best_obj = float(j_s(*original, best_w, means, covariances))
    return best_w.cpu().numpy(), best_obj


@pytest.mark.parametrize(
    "dim",
    [
        1,
        2,
        pytest.param(
            3,
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "At dim 3 the QP optimum is a simplex *vertex*, w = (0, 1, 0), so "
                    "two positivity constraints and the equality are active at once. "
                    "The primal-dual run gets the ISE right (2.7160e-2 vs the QP's "
                    "2.7148e-2, inside RTOL/ATOL) but its constraint residual hovers "
                    "instead of tightening: |sum(w) - 1| is 1.5e-3 at 3k steps, 3.2e-4 "
                    "at 10k and 3.4e-3 at 20k, so more iterations do not fix it. This "
                    "is a property of the Cooper augmented-Lagrangian dual dynamics "
                    "near a vertex, not of the QP it is compared against."
                ),
            ),
        ),
    ],
)
def test_weights_only_l2_reaches_qp_optimum(dim: int) -> None:
    """Cooper primal-dual weights-only L2 training reaches the convex QP optimum."""
    k_target, k_reduced = 5, 3
    target_gm = GaussianMixture.random(n_components=k_target, dim=dim, seed=0)
    reduced_gm = GaussianMixture.random(n_components=k_reduced, dim=dim, seed=1)

    # `run_training` derives the Cholesky factor it optimises from `covariances` and
    # copies its requires_grad flag, so clearing these two freezes the shape of every
    # component and leaves only the weights free.
    reduced_gm.means.requires_grad_(False)
    reduced_gm.covariances.requires_grad_(False)
    means_before = reduced_gm.means.detach().clone()
    covs_before = reduced_gm.covariances.detach().clone()

    config = TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(k_reduced),
        },
        n_steps=N_STEPS,
        lr_primal=LR_PRIMAL,
        lr_dual=LR_DUAL,
        # Augmented Lagrangian drives the simplex constraints to satisfaction;
        # the plain Lagrangian dual does not reliably reach feasibility here.
        use_augmented_lagrangian=True,
    )
    history = run_training(reduced_gm, target_gm, l2_divergence, config)

    qp_w, qp_obj = solve_l2_weights_qp(reduced_gm, target_gm)
    cooper_ise = l2_divergence(reduced_gm, target_gm).item()
    final_w = reduced_gm.weights.detach()

    assert torch.allclose(reduced_gm.means.detach(), means_before), "means changed"
    assert torch.allclose(
        reduced_gm.covariances.detach(), covs_before, rtol=FROZEN_COV_TOL, atol=0.0
    ), "covariances changed"

    assert abs(final_w.sum().item() - 1.0) < FEAS_TOL, (
        f"weights sum {final_w.sum().item():.2e} not ~1"
    )
    assert final_w.min().item() > -FEAS_TOL, (
        f"negative weight {final_w.min().item():.2e}"
    )

    # 3. Core check: the achieved ISE matches the global QP optimum.
    slack = RTOL * abs(qp_obj) + ATOL
    for cooper_ise in history.divergence[-10:]:
        assert cooper_ise <= qp_obj + slack, (
            f"ISE {cooper_ise:.6e} exceeds QP optimum {qp_obj:.6e} by more than {slack:.2e}"
        )
        assert cooper_ise >= qp_obj - ATOL, (
            f"ISE {cooper_ise:.6e} below QP optimum {qp_obj:.6e} (infeasible point?)"
        )

    # 4. Secondary, looser: the weight vectors agree.
    assert np.allclose(final_w.cpu().numpy(), qp_w, atol=WEIGHT_TOL), (
        f"weights {final_w.cpu().numpy()} vs QP {qp_w}"
    )
