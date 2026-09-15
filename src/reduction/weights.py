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

Beyond the paper: the Cauchy-Schwarz case
-----------------------------------------

Eq. (32)-(34) is ISE-only, and it is easy to assume the exact solve is a peculiarity
of the squared error. It is not. Writing ``c = J_NN``, ``b = H_2^T w`` and ``H_1`` as
above, the Cauchy-Schwarz divergence of :func:`gmtorch.divergences.cs_divergence`,
seen as a function of the reduced weights alone, is

.. math::
    D_{CS}(\tilde w)
      = -\log \frac{(b^\top \tilde w)^2}{c \cdot \tilde w^\top H_1 \tilde w}
      = -2\log(b^\top \tilde w) + \log(\tilde w^\top H_1 \tilde w) + \log c,

which is **degree-0 homogeneous**: replacing ``w`` by ``t w`` leaves it unchanged.
Every ray through the positive orthant therefore carries a single objective value, so
minimising over the simplex is the same as minimising over any other transversal
slice of that cone. Choosing the slice ``b^\top \tilde w = 1`` kills the logarithms and
leaves

.. math::
    \min_{\tilde w}\ \tilde w^\top H_1 \tilde w
    \quad\text{s.t.}\quad b^\top \tilde w = 1,\ \tilde w \ge 0,

an ordinary convex QP; rescaling its solution by ``1 / sum(w)`` lands back on the
simplex at the same objective value. The slice is a bounded, non-empty polytope
because ``b > 0`` entrywise — the entries are Gaussian overlap integrals, which are
strictly positive — so the ray correspondence is a bijection and no minimiser is lost.
See :func:`solve_cs_weights_qp`.

JR2 admits no such reduction: its ``-log((c + 2 b^\top w + w^\top H_1 w) / 4)`` term
carries the constant ``c`` inside the logarithm, which breaks the homogeneity, and the
weight problem stays non-convex.

The solver is multi-start SLSQP from ``scipy.optimize``, lifted out of
``tests/test_convex_l2_qp.py`` where it was first written as that test's independent
gold standard. Both problems are convex so one start suffices in principle; the extra
Dirichlet restarts are cheap insurance against SLSQP stalling on the boundary, and
keep the solver identical to the one that test still checks against.
"""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor

from src.reduction.ise import gram

#: Slack allowed on the returned weights before they are considered invalid.
FEASIBILITY_TOL = 1e-6


def _multistart_slsqp(
    objective: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    constraints: list[dict],
    bounds: Sequence[tuple[float, float | None]],
    starts: Sequence[np.ndarray],
) -> tuple[np.ndarray, float]:
    """Run SLSQP from every start and keep the best successful result.

    Shared by :func:`solve_weights_qp` and :func:`solve_cs_weights_qp`, which differ
    only in their objective and in which linear equality slices the feasible cone.
    """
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
    return best_w, best_value


def _clean_simplex(weights: np.ndarray, h_1: Tensor) -> Tensor:
    """Assert simplex feasibility, then clip and renormalise the round-off away.

    Spec §4: the produced mixture must be valid. SLSQP honours the constraints only to
    its own tolerance, so check first, then clean up what it leaves.
    """
    assert weights.min() >= -FEASIBILITY_TOL, (
        f"QP returned a negative weight {weights.min():.2e}"
    )
    assert abs(weights.sum() - 1.0) < FEASIBILITY_TOL, (
        f"QP weights sum to {weights.sum():.12f}, not 1"
    )
    # We clip back after the assert, to put negative weights inside the tolerance back to zero. The sum is then renormalised to exactly 1.
    cleaned = np.clip(weights, 0.0, None)
    cleaned = cleaned / cleaned.sum()
    return torch.as_tensor(cleaned, dtype=h_1.dtype, device=h_1.device)


def _as_numpy(h_1: Tensor, b: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Detach the QP data to float64 NumPy — no autograd flows through the solver."""
    with torch.no_grad():
        return h_1.detach().double().cpu().numpy(), b.detach().double().cpu().numpy()


def solve_weights_qp(
    h_1: Tensor,
    a: Tensor,
    *,
    n_starts: int = 25,
    seed: int = 0,
    starts: Sequence[np.ndarray] | None = None,
) -> Tensor:
    r"""Solve ``min \frac{1}{2} w^T H_1 w - b^T w`` over the probability simplex.

    This is the ISE / L2 case, Eq. (32)-(34).

    Parameters
    ----------
    h_1 : Tensor
        The reduced mixture's self-Gram ``(L, L)``, i.e. ``ise.gram(means_r, covs_r)``.
    a : Tensor
        The linear term ``H_2^T w`` of shape ``(L,)``.
    n_starts : int
        Number of extra Dirichlet-random restarts on top of the uniform start.
        Ignored when ``starts`` is given.
    seed : int
        Seed for those restarts.
    starts : Sequence[np.ndarray] | None
        Explicit starting points, replacing the default uniform-plus-Dirichlet set.
        The problem is convex, so this changes nothing about the optimum; it exists so
        a caller can ask *where a particular start converges to* — a perturbation study
        seeding SLSQP near a known optimum, say.

    Returns
    -------
    Tensor
        Optimal weights, guaranteed non-negative and summing to one.
    """
    matrix, linear = _as_numpy(h_1, a)
    n_weights = matrix.shape[0]

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones(n_weights),
        }
    ]

    if starts is None:
        rng = np.random.default_rng(seed)
        starts = [np.full(n_weights, 1.0 / n_weights)] + [
            rng.dirichlet(np.ones(n_weights)) for _ in range(n_starts)
        ]

    best_w, _ = _multistart_slsqp(
        lambda w: float(0.5 * w @ matrix @ w - linear @ w),
        lambda w: matrix @ w - linear,
        constraints,
        [(0.0, 1.0)] * n_weights,
        starts,
    )
    return _clean_simplex(best_w, h_1)


def solve_cs_weights_qp(
    h_1: Tensor,
    a: Tensor,
    *,
    n_starts: int = 25,
    seed: int = 0,
    starts: Sequence[np.ndarray] | None = None,
) -> Tensor:
    """Solve the Cauchy-Schwarz weight problem exactly, via the homogenised QP.

    Minimises ``w^T H_1 w`` subject to ``a^T w = 1``, ``w >= 0`` and rescales onto the
    simplex. As derived in the module docstring, that is equivalent to minimising
    ``D_CS`` over the simplex directly, because ``D_CS`` is degree-0 homogeneous.

    Note the bounds are ``(0, None)``: the feasible set here is the slice
    ``b^T w = 1``, not the simplex, so weights legitimately exceed one before the final
    rescale.

    Parameters
    ----------
    h_1 : Tensor
        The reduced mixture's self-Gram ``(L, L)``, i.e. ``ise.gram(means_r, covs_r)``.
    a : Tensor
        The linear term ``H_2^T w`` of shape ``(L,)``, strictly positive entrywise.
    n_starts : int
        Number of extra Dirichlet-random restarts on top of the uniform start.
        Ignored when ``starts`` is given.
    seed : int
        Seed for those restarts.
    starts : Sequence[np.ndarray] | None
        Explicit starting points, replacing the default uniform-plus-Dirichlet set.
        They are rescaled onto the slice like any other start, so a caller may pass
        simplex points directly. See :func:`solve_weights_qp`.

    Returns
    -------
    Tensor
        Optimal weights, guaranteed non-negative and summing to one.
    """
    matrix, linear = _as_numpy(h_1, a)
    n_weights = matrix.shape[0]

    assert linear.min() > 0.0, (
        f"CS homogenisation needs a > 0, got {linear.min():.2e}; the slice "
        "a^T w = 1 would be unbounded"
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: linear @ w - 1.0,
            "jac": lambda w: linear,
        }
    ]

    if starts is None:
        rng = np.random.default_rng(seed)
        starts = [np.full(n_weights, 1.0 / n_weights)] + [
            rng.dirichlet(np.ones(n_weights)) for _ in range(n_starts)
        ]
    # Scale every start onto the slice a^T w = 1 so SLSQP starts feasible.
    starts = [start / (linear @ start) for start in starts]

    best_w, _ = _multistart_slsqp(
        lambda w: float(w @ matrix @ w),
        lambda w: 2.0 * matrix @ w,
        constraints,
        [(0.0, None)] * n_weights,
        starts,
    )

    # Back onto the simplex; the objective is scale-invariant so this is free.
    return _clean_simplex(best_w / best_w.sum(), h_1)


def optimal_weights(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    *,
    n_starts: int = 25,
    starts: Sequence[np.ndarray] | None = None,
) -> Tensor:
    """ISE-optimal reduced weights for fixed reduced means and covariances.

    Builds ``H_1`` and ``b = H_2^T w`` from the two component sets and hands them to
    :func:`solve_weights_qp`, which documents ``starts``.
    """
    h_1 = gram(means_r, covariances_r)
    h_2 = gram(means, covariances, means_r, covariances_r)
    return solve_weights_qp(
        h_1, h_2.transpose(0, 1) @ weights, n_starts=n_starts, starts=starts
    )


def optimal_weights_cs(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    *,
    n_starts: int = 25,
    starts: Sequence[np.ndarray] | None = None,
) -> Tensor:
    """Cauchy-Schwarz-optimal reduced weights for fixed reduced means and covariances.

    Same Gram matrices as :func:`optimal_weights`; only the solver differs, because
    ``D_CS`` is a log-ratio rather than a quadratic. See :func:`solve_cs_weights_qp`.
    """
    h_1 = gram(means_r, covariances_r)
    h_2 = gram(means, covariances, means_r, covariances_r)
    return solve_cs_weights_qp(
        h_1, h_2.transpose(0, 1) @ weights, n_starts=n_starts, starts=starts
    )
