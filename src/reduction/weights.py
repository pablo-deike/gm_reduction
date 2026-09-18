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

The solver is SLSQP from ``scipy.optimize``, lifted out of
``tests/test_convex_l2_qp.py`` where it was first written as that test's independent
gold standard. Both problems above are convex, so one start reaches the global optimum
and one start is what the solver takes: uniform weights, unless a caller names another
through ``start``.

A start therefore buys no accuracy. It buys *comparability*. :func:`reweight` starts
SLSQP from the very mixture a gradient run would start from and freeze, so the exact
optimum and the gradient run answer the same question from the same point rather than
producing two numbers that merely share a problem. ``notebooks/convex_perturbation.ipynb``
is the evidence that the answer is start-independent: 40 unrelated starts all reach the
same value, and starts displaced by up to a full simplex diameter re-solve back to it.
"""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from torch import Tensor

from gmtorch import GaussianMixture

from src.reduction.ise import gram
from src.reduction.params import mixture_params, to_mixture

#: Slack allowed on the returned weights before they are considered invalid.
FEASIBILITY_TOL = 1e-6


def _start_vector(
    start: Tensor | np.ndarray | Sequence[float] | None, n_weights: int
) -> np.ndarray:
    r"""The SLSQP starting point, as a ``float64`` probability vector.

    ``None`` is the uniform mixture -- the only start with no argument behind it. A
    given ``start`` may be a torch ``Tensor`` (an init mixture's own weights) or
    anything ``np.asarray`` accepts. It is renormalised, which is a no-op on a weight
    vector and the only sensible reading of any other non-negative vector.

    Both problems are convex, so this chooses where SLSQP begins and nothing else.

    Raises ``ValueError`` rather than asserting: this is caller-supplied public input,
    and ``assert`` vanishes under ``-O``.
    """
    if start is None:
        return np.full(n_weights, 1.0 / n_weights)

    values = start.detach().cpu().numpy() if isinstance(start, Tensor) else start
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n_weights,):
        raise ValueError(f"start has shape {values.shape}, expected ({n_weights},)")
    if values.min() < 0.0 or values.sum() <= 0.0:
        raise ValueError(
            f"start must be non-negative with a positive sum, got {values}"
        )
    return values / values.sum()


def _solve_slsqp(
    objective: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    constraints: list[dict],
    bounds: Sequence[tuple[float, float | None]],
    start: np.ndarray,
) -> np.ndarray:
    """Run SLSQP once, from ``start``, and return the minimiser it reaches.

    Shared by :func:`solve_weights_qp` and :func:`solve_cs_weights_qp`, which differ
    only in their objective and in which linear equality slices the feasible cone. One
    run suffices because both are convex, so a failure here is a real failure: it is
    raised rather than absorbed by a restart, which would silently answer from a point
    the caller never asked about.
    """
    result = minimize(
        objective,
        start,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(
            f"weight QP failed after {result.nit} iterations: SLSQP status "
            f"{result.status}, {result.message!r}; start {np.round(start, 4)}"
        )
    return result.x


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
    start: Tensor | np.ndarray | None = None,
) -> Tensor:
    r"""Solve ``min \frac{1}{2} w^T H_1 w - b^T w`` over the probability simplex.

    This is the ISE / L2 case, Eq. (32)-(34).

    Parameters
    ----------
    h_1 : Tensor
        The reduced mixture's self-Gram ``(L, L)``, i.e. ``ise.gram(means_r, covs_r)``.
    a : Tensor
        The linear term ``H_2^T w`` of shape ``(L,)``.
    start : Tensor | np.ndarray | None
        Where SLSQP begins, as a non-negative vector (renormalised); ``None`` is
        uniform. The problem is convex, so this does not change the optimum -- it
        exists so a caller can pair the exact answer with a gradient run that started
        from the same weights. See :func:`reweight`.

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

    best_w = _solve_slsqp(
        lambda w: float(0.5 * w @ matrix @ w - linear @ w),
        lambda w: matrix @ w - linear,
        constraints,
        [(0.0, 1.0)] * n_weights,
        _start_vector(start, n_weights),
    )
    return _clean_simplex(best_w, h_1)


def solve_cs_weights_qp(
    h_1: Tensor,
    a: Tensor,
    *,
    start: Tensor | np.ndarray | None = None,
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
    start : Tensor | np.ndarray | None
        Where SLSQP begins; ``None`` is uniform. It is rescaled onto the slice like any
        other start, so a caller may pass simplex points directly. As in
        :func:`solve_weights_qp`, convexity means this does not change the optimum.

    Returns
    -------
    Tensor
        Optimal weights, guaranteed non-negative and summing to one.
    """
    matrix, linear = _as_numpy(h_1, a)
    n_weights = matrix.shape[0]

    # Load-bearing twice: it keeps the slice bounded, and it is what makes the rescale
    # below safe for every admissible start (see there).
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

    # Scale the start onto the slice a^T w = 1 so SLSQP starts feasible. `_start_vector`
    # returns a non-negative vector summing to 1 and `linear` is strictly positive
    # (asserted above), so `linear @ start >= linear.min() > 0`: no admissible start can
    # make this divisor vanish, not even a simplex vertex.
    start_on_slice = _start_vector(start, n_weights)
    start_on_slice = start_on_slice / (linear @ start_on_slice)

    best_w = _solve_slsqp(
        lambda w: float(w @ matrix @ w),
        lambda w: 2.0 * matrix @ w,
        constraints,
        [(0.0, None)] * n_weights,
        start_on_slice,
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
    start: Tensor | np.ndarray | None = None,
) -> Tensor:
    """ISE-optimal reduced weights for fixed reduced means and covariances.

    Builds ``H_1`` and ``b = H_2^T w`` from the two component sets and hands them to
    :func:`solve_weights_qp`, which documents ``start``.
    """
    h_1 = gram(means_r, covariances_r)
    h_2 = gram(means, covariances, means_r, covariances_r)
    return solve_weights_qp(h_1, h_2.transpose(0, 1) @ weights, start=start)


def optimal_weights_cs(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    *,
    start: Tensor | np.ndarray | None = None,
) -> Tensor:
    """Cauchy-Schwarz-optimal reduced weights for fixed reduced means and covariances.

    Same Gram matrices as :func:`optimal_weights`; only the solver differs, because
    ``D_CS`` is a log-ratio rather than a quadratic. See :func:`solve_cs_weights_qp`.
    """
    h_1 = gram(means_r, covariances_r)
    h_2 = gram(means, covariances, means_r, covariances_r)
    return solve_cs_weights_qp(h_1, h_2.transpose(0, 1) @ weights, start=start)


#: The exact weight solver behind each divergence name, keyed as ``experiments.LOSS_FNS``
#: is. JR2 is absent on purpose: its weight problem is not convex (module docstring).
WEIGHT_SOLVERS: dict[str, Callable[..., Tensor]] = {
    "l2": optimal_weights,
    "cs": optimal_weights_cs,
}


def reweight(
    target: GaussianMixture,
    init: GaussianMixture,
    *,
    divergence: str = "l2",
) -> GaussianMixture:
    """``init``'s components carrying the weights that minimise ``divergence``.

    The mixture-level entry point, and the only place in this module that builds a
    :class:`~gmtorch.GaussianMixture`. ``init`` plays two roles at once: its means and
    covariances are the fixed components the problem is posed over, and its weights are
    where SLSQP starts. Convexity makes the second role irrelevant to the answer, which
    is exactly the point -- it means the exact optimum and a gradient run launched from
    ``init`` are two answers to one question asked from one place.

    Raises
    ------
    KeyError
        If ``divergence`` has no exact weight solver.
    """
    if divergence not in WEIGHT_SOLVERS:
        raise KeyError(
            f"no exact weight solver for {divergence!r} "
            f"(have {sorted(WEIGHT_SOLVERS)}); JR2 is not convex in the weights"
        )
    means, covariances = init.means.detach(), init.covariances.detach()
    weights = WEIGHT_SOLVERS[divergence](
        *mixture_params(target),
        means,
        covariances,
        start=init.weights.detach(),
    )
    return to_mixture(weights, means, covariances, init.device)
