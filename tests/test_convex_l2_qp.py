"""Convex-case gold-standard check for the training loop.

For the L2 / ISE loss with **weights-only** optimisation (means and covariances
frozen), GM reduction is a *convex quadratic program on the probability simplex*
with a provable global optimum. The ISE between prediction ``p`` and target ``q``
is exactly

    ISE(w) = wᵀ H_p w − 2 wᵀ H_pq w_q + w_qᵀ H_q w_q

where ``H_p`` is the self Gram matrix of the (fixed) prediction components and
``H_pq`` the cross Gram matrix to the (fixed) target. With the prediction's means
and covariances frozen, ``H_p`` and ``b = H_pq w_q`` are constant, so minimising
over ``w`` is the convex QP

    min_w  wᵀ H_p w − 2 bᵀ w + const     s.t.  sum(w) = 1, w ≥ 0.

``H_p`` is a Gram matrix of Gaussian inner products, hence PSD ⇒ the problem is
convex and the global optimum is well defined. This test runs the *actual*
``run_training`` (Cooper primal–dual, hard simplex constraints) used by the
experiments declared in ``experiments.yaml`` (run via ``src.run``) and asserts it
reaches that global optimum, which we compute independently with a multi-start
SLSQP solver.

If the primal–dual run does not reach the QP optimum, that is a bug or a tolerance
issue — not a modelling choice. This check is specific to the L2 case: for CS and
JR the weight problem is generally non-convex.
"""

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from gmtorch import GaussianMixture
from gmtorch.divergences import (
    _calc_integral_outer_prod_gm_blocked,
    _calc_integral_self_gm_lower_blocked,
    l2_divergence,
)
from gmtorch.optimizer import sum_to_one_hard, weights_positive_hard
from src.training import TrainingConfig, run_training

# --- tolerances / budget (tuned so the primal-dual run reaches the QP optimum) ---
N_STEPS = 3000
LR_PRIMAL = 1e-2
LR_DUAL = 1e-2
FEAS_TOL = 1e-3  # |sum(w) - 1| and -min(w) must stay below this
ATOL = 5e-4  # absolute slack on the achieved ISE vs the QP optimum
RTOL = 5e-3  # relative slack on the achieved ISE vs the QP optimum
WEIGHT_TOL = 5e-2  # generous: the argmin can be mildly ill-conditioned


def solve_l2_weights_qp(
    prediction_gm: GaussianMixture,
    target_gm: GaussianMixture,
    n_starts: int = 25,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Global optimum of the weights-only L2/ISE QP via multi-start SLSQP.

    Reuses the exact Gaussian-integral Gram builders the loss itself uses, so the
    objective minimised here is identical to ``l2_divergence`` as a function of the
    prediction weights.

    Returns
    -------
    (best_w, best_obj)
        Optimal simplex weights and the corresponding ISE value.
    """
    with torch.no_grad():
        h_p = (
            _calc_integral_self_gm_lower_blocked(prediction_gm).cpu().numpy()
        )  # (k, k)
        h_pq = (
            _calc_integral_outer_prod_gm_blocked(prediction_gm, target_gm).cpu().numpy()
        )  # (k, m)
        h_q = _calc_integral_self_gm_lower_blocked(target_gm).cpu().numpy()  # (m, m)
        w_q = target_gm.weights.cpu().numpy()

    b = h_pq @ w_q
    const = float(w_q @ h_q @ w_q)
    k = h_p.shape[0]

    def f(w: np.ndarray) -> float:
        return float(w @ h_p @ w - 2.0 * b @ w + const)

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * h_p @ w - 2.0 * b

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}]
    bounds = [(0.0, 1.0)] * k

    rng = np.random.default_rng(seed)
    starts = [np.full(k, 1.0 / k)] + [
        rng.dirichlet(np.ones(k)) for _ in range(n_starts)
    ]

    best_w: np.ndarray | None = None
    best_f = np.inf
    for w0 in starts:
        res = minimize(
            f,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if res.success and res.fun < best_f:
            best_w, best_f = res.x, float(res.fun)

    assert best_w is not None, "QP solver failed from every start"
    return best_w, best_f


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_weights_only_l2_reaches_qp_optimum(dim: int) -> None:
    """Cooper primal-dual weights-only L2 training reaches the convex QP optimum."""
    k_target, k_pred = 5, 3
    target_gm = GaussianMixture.random(n_components=k_target, dim=dim, seed=0)
    prediction_gm = GaussianMixture.random(n_components=k_pred, dim=dim, seed=1)

    prediction_gm.means.requires_grad_(False)
    prediction_gm.lower_cholesky_raw.requires_grad_(False)
    means_before = prediction_gm.means.detach().clone()
    covs_before = prediction_gm.covariances.detach().clone()

    config = TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(k_pred),
        },
        n_steps=N_STEPS,
        lr_primal=LR_PRIMAL,
        lr_dual=LR_DUAL,
        # Augmented Lagrangian drives the simplex constraints to satisfaction;
        # the plain Lagrangian dual does not reliably reach feasibility here.
        use_augmented_lagrangian=True,
    )
    history = run_training(prediction_gm, target_gm, l2_divergence, config)

    qp_w, qp_obj = solve_l2_weights_qp(prediction_gm, target_gm)
    cooper_ise = l2_divergence(prediction_gm, target_gm).item()
    final_w = prediction_gm.weights.detach()

    assert torch.allclose(prediction_gm.means.detach(), means_before), "means changed"
    assert torch.allclose(prediction_gm.covariances.detach(), covs_before), (
        "covariances changed"
    )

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
