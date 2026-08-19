r"""Globally optimal reduced weights — the constrained QP of Eq. (32)-(34).

With the reduced means and covariances held fixed, the ISE of Eq. (8) is a quadratic
in the reduced weights alone, so the optimal weights solve

.. math::
    \min_{\tilde w}\ \tfrac12 \tilde w^\top H_1 \tilde w - w^\top H_2 \tilde w
    \quad\text{s.t.}\quad \mathbf 1^\top \tilde w = 1,\ \tilde w \ge 0.

``H_1`` is a Gram matrix of Gaussian inner products, hence PSD, so this is a convex
QP with a well-defined global optimum.

The ``w >= 0`` inequality is the paper's correction to the original COWA derivation.
It is what removes the explicit closed form: a solution constrained only by
``sum(w) = 1`` can and does return negative weights, which is not a mixture. Hence a
genuine QP solver rather than a linear solve.

This single routine is used twice: it *is* the whole of COWA's refinement step
(:mod:`src.reduction.cowa`), and it is the weight sub-solve inside GMRC's stage-3
refinement (:mod:`src.reduction.refine`).

The solver is multi-start SLSQP from ``scipy.optimize``, lifted out of
``tests/test_convex_l2_qp.py`` where it was first written as that test's independent
gold standard. The problem is convex so one start suffices in principle; the extra
Dirichlet restarts are cheap insurance against SLSQP stalling on the simplex
boundary, and keep the solver identical to the one that test still checks against.
"""

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor

from src.reduction.ise import gram

#: Slack allowed on the returned weights before they are considered invalid.
FEASIBILITY_TOL = 1e-6


def solve_weights_qp(
    h_1: Tensor, b: Tensor, *, n_starts: int = 25, seed: int = 0
) -> Tensor:
    """Solve ``min ½ wᵀ H₁ w − bᵀ w`` over the probability simplex.

    Parameters
    ----------
    h_1 : Tensor
        The reduced mixture's self-Gram ``(L, L)``, i.e. ``ise.gram(means_r, covs_r)``.
    b : Tensor
        The linear term ``H_2ᵀ w`` of shape ``(L,)``.
    n_starts : int
        Number of extra Dirichlet-random restarts on top of the uniform start.
    seed : int
        Seed for those restarts.

    Returns
    -------
    Tensor
        Optimal weights, guaranteed non-negative and summing to one.
    """
    with torch.no_grad():
        matrix = h_1.detach().double().cpu().numpy()
        linear = b.detach().double().cpu().numpy()

    n_weights = matrix.shape[0]

    def objective(w: np.ndarray) -> float:
        return float(0.5 * w @ matrix @ w - linear @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return matrix @ w - linear

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones(n_weights),
        }
    ]
    bounds = [(0.0, 1.0)] * n_weights

    rng = np.random.default_rng(seed)
    starts = [np.full(n_weights, 1.0 / n_weights)] + [
        rng.dirichlet(np.ones(n_weights)) for _ in range(n_starts)
    ]

    best_w: np.ndarray | None = None
    best_value = np.inf
    for start in starts:
        result = minimize(
            objective,
            start,
            jac=gradient,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if result.success and result.fun < best_value:
            best_w, best_value = result.x, float(result.fun)

    assert best_w is not None, "weight QP failed from every start"

    # Spec §4: the produced mixture must be valid. SLSQP honours the constraints only
    # to its own tolerance, so check first, then clean up the round-off it leaves.
    assert best_w.min() >= -FEASIBILITY_TOL, (
        f"QP returned a negative weight {best_w.min():.2e}"
    )
    assert abs(best_w.sum() - 1.0) < FEASIBILITY_TOL, (
        f"QP weights sum to {best_w.sum():.12f}, not 1"
    )
    cleaned = np.clip(best_w, 0.0, None)
    cleaned = cleaned / cleaned.sum()

    return torch.as_tensor(cleaned, dtype=h_1.dtype, device=h_1.device)


def optimal_weights(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    *,
    n_starts: int = 25,
) -> Tensor:
    """Optimal reduced weights for fixed reduced means and covariances.

    Builds ``H_1`` and ``b = H_2ᵀ w`` from the two component sets and hands them to
    :func:`solve_weights_qp`.
    """
    h_1 = gram(means_r, covariances_r)
    h_2 = gram(means, covariances, means_r, covariances_r)
    return solve_weights_qp(h_1, h_2.transpose(0, 1) @ weights, n_starts=n_starts)
